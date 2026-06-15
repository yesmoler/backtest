"""
金融数据下载与管理模块
======================
基于 AKShare 获取东方财富基金净值与 A 股日 K 线数据，支持本地 CSV 缓存。
"""

import os
import time
import logging
import tempfile
from contextlib import contextmanager
from datetime import datetime
from typing import Optional

import pandas as pd
import akshare as ak

# ---------------------------------------------------------------------------
# 日志配置
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# 常量
# ---------------------------------------------------------------------------
DEFAULT_DATA_DIR = "data"
DATA_DIR = os.getenv("AI_TRADING_DATA_DIR", DEFAULT_DATA_DIR)
_RUNTIME_DATA_DIR: Optional[str] = None

# 代理相关的环境变量名（大小写均覆盖）
_PROXY_ENV_VARS = (
    "HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy",
    "ALL_PROXY", "all_proxy", "NO_PROXY", "no_proxy",
)

# 重试配置
_MAX_RETRIES = 3
_RETRY_BACKOFF = 2.0  # 秒，每次翻倍


# ============================================================================
# 网络辅助（代理绕过 + 重试）
# ============================================================================

@contextmanager
def _bypass_proxy():
    """
    临时清除系统代理环境变量，避免公司/VPN 代理阻断东方财富 API。

    退出上下文时自动恢复原始值。
    """
    saved = {}
    for var in _PROXY_ENV_VARS:
        val = os.environ.pop(var, None)
        if val is not None:
            saved[var] = val

    try:
        yield
    finally:
        os.environ.update(saved)


def _retry_call(fn, name: str, max_retries: int = _MAX_RETRIES):
    """
    带指数退避的重试包装器。

    Parameters
    ----------
    fn : callable
        无参数的可调用对象。
    name : str
        用于日志描述的名称。
    max_retries : int
        最大尝试次数。

    Returns
    -------
    fn 的返回值

    Raises
    ------
    RuntimeError
        全部重试耗尽后抛出。
    """
    last_error = None
    for attempt in range(1, max_retries + 1):
        try:
            return fn()
        except Exception as e:
            last_error = e
            if attempt < max_retries:
                wait = _RETRY_BACKOFF ** attempt
                logger.warning(
                    f"第 {attempt}/{max_retries} 次尝试 {name} 失败: {e}，"
                    f"{wait:.1f}s 后重试..."
                )
                time.sleep(wait)
            else:
                logger.error(f"{name} 全部 {max_retries} 次尝试均失败")

    raise RuntimeError(f"{name} 失败（已重试 {max_retries} 次）: {last_error}") from last_error


# ============================================================================
# 工具函数
# ============================================================================

def _ensure_data_dir() -> str:
    """
    确保缓存目录存在并可写，返回其绝对路径。

    优先使用 AI_TRADING_DATA_DIR（默认 data/）。
    若不可写，则自动降级到系统临时目录。
    """
    global _RUNTIME_DATA_DIR
    if _RUNTIME_DATA_DIR:
        return _RUNTIME_DATA_DIR

    preferred_dir = DATA_DIR
    fallback_dir = os.path.join(tempfile.gettempdir(), "ai_trading_data")

    for candidate in (preferred_dir, fallback_dir):
        try:
            os.makedirs(candidate, exist_ok=True)
            probe = os.path.join(candidate, ".write_probe")
            with open(probe, "w", encoding="utf-8") as f:
                f.write("ok")
            os.remove(probe)
            _RUNTIME_DATA_DIR = os.path.abspath(candidate)
            if os.path.abspath(candidate) != os.path.abspath(preferred_dir):
                logger.warning(
                    "缓存目录 %s 不可写，已切换到临时目录 %s",
                    preferred_dir,
                    _RUNTIME_DATA_DIR,
                )
            return _RUNTIME_DATA_DIR
        except Exception:
            continue

    raise RuntimeError("无法创建可写缓存目录，请检查文件系统权限")


def _get_cache_path(code: str) -> str:
    """根据代码返回缓存文件路径。"""
    data_dir = _ensure_data_dir()
    return os.path.join(data_dir, f"{code}.csv")


def _normalize_date(date_str: str) -> str:
    """
    将常见日期字符串统一为 AKShare 所需的 YYYYMMDD 格式。

    >>> _normalize_date("2020-01-15")
    '20200115'
    >>> _normalize_date("20200115")
    '20200115'
    """
    if not date_str:
        return date_str
    # 去除可能的空白和分隔符
    cleaned = date_str.strip().replace("-", "").replace("/", "").replace(".", "")
    if len(cleaned) != 8:
        raise ValueError(f"日期格式无法识别: {date_str!r}，期望 YYYYMMDD 或 YYYY-MM-DD")
    return cleaned


def _clean_data(
    df: pd.DataFrame,
    date_col: str,
    price_col: str,
) -> pd.DataFrame:
    """
    通用数据清洗流水线：

    1. 复制 DataFrame（避免 SettingWithCopyWarning）
    2. 日期列 → datetime64
    3. 仅保留 [日期, 价格] 两列
    4. 价格列 → 数值（处理 AKShare 返回的可能为字符串的情况）
    5. 删除含 NaN 的行
    6. 日期列设为索引
    7. 按日期升序排列

    Parameters
    ----------
    df : pd.DataFrame
        原始 DataFrame
    date_col : str
        日期列名
    price_col : str
        收盘价 / 净值列名

    Returns
    -------
    pd.DataFrame
        清洗后的单列 DataFrame，索引为日期
    """
    df = df.copy()
    # 日期列 → datetime
    df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
    # 只保留日期 + 价格两列
    df = df[[date_col, price_col]].copy()
    # 价格列 → 数值
    df[price_col] = pd.to_numeric(df[price_col], errors="coerce")
    # 删除缺失值
    df = df.dropna(subset=[date_col, price_col])
    # 日期设为索引并排序
    df = df.set_index(date_col)
    df = df.sort_index()
    return df


def _read_cache_or_none(cache_path: str) -> Optional[pd.DataFrame]:
    """
    尝试读取本地缓存。成功返回 DataFrame，否则返回 None。
    """
    if not os.path.exists(cache_path):
        return None
    try:
        df = pd.read_csv(cache_path, index_col=0, parse_dates=True)
        if df.empty:
            logger.warning(f"缓存为空: {cache_path}，将重新下载")
            return None
        return df
    except Exception:
        logger.warning(f"缓存读取失败，将重新下载: {cache_path}")
        return None


# ============================================================================
# 代码类型检测
# ============================================================================

def _detect_code_type(code: str) -> str:
    """
    根据代码前缀推断证券类型。

    规则（按优先级）:
        - 51xxxx / 159xxx / 56xxxx / 58xxxx → 'etf'   (沪市/深市 ETF)
        - 6xxxxx → 'stock'                            (沪市 A 股)
        - 0xxxxx / 3xxxxx → 'stock'                   (深市 A 股)
        - 其他纯数字 → 'fund'                          (场外公募基金)

    Parameters
    ----------
    code : str
        6 位数字代码。

    Returns
    -------
    str
        'stock' | 'etf' | 'fund'
    """
    code = code.strip()
    prefix2 = code[:2]
    prefix3 = code[:3]

    # ETF: 沪市 51/56/58, 深市 159
    if prefix2 in ("51", "56", "58") or prefix3 == "159":
        return "etf"

    # 沪市 A 股
    if code.startswith("6"):
        return "stock"

    # 深市 A 股 (主板 000-003, 创业板 300-301)
    if prefix3 in ("000", "001", "002", "003") or prefix2 == "30":
        return "stock"

    # 其余（如 004xxx, 01xxxx, 11xxxx, 16xxxx 等场外基金）
    return "fund"


# ============================================================================
# 核心接口
# ============================================================================

def fetch_fund_data(
    fund_code: str,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    force_refresh: bool = False,
) -> pd.DataFrame:
    """
    获取东方财富公募基金的历史单位净值。

    内部使用 ``akshare.fund_open_fund_info_em()``，并自动缓存到 ``data/{fund_code}.csv``。

    Parameters
    ----------
    fund_code : str
        基金代码，例如 "000001"（华夏成长混合）。
    start_date : str, optional
        起始日期，支持 "YYYYMMDD" 或 "YYYY-MM-DD"。
    end_date : str, optional
        结束日期，支持 "YYYYMMDD" 或 "YYYY-MM-DD"。
    force_refresh : bool
        强制忽略本地缓存，重新下载。

    Returns
    -------
    pd.DataFrame
        单列 DataFrame，索引为日期，列名为 "单位净值"。

    Raises
    ------
    ValueError
        代码无效或 AKShare 返回空数据。
    requests.RequestException
        网络请求失败。
    """
    cache_path = _get_cache_path(fund_code)

    # ---- 1. 决定是否使用缓存 ----
    df = None if force_refresh else _read_cache_or_none(cache_path)

    if df is not None:
        logger.info(f"✓ 从缓存加载基金 {fund_code}: {cache_path}")
    else:
        # ---- 2. 调用 AKShare 下载 ----
        logger.info(f"↓ 下载基金 {fund_code} 的历史净值 ...")
        try:
            with _bypass_proxy():
                raw = _retry_call(
                    lambda: ak.fund_open_fund_info_em(
                        symbol=fund_code,
                        indicator="单位净值走势",
                    ),
                    name=f"基金 {fund_code}",
                )
        except Exception as e:
            raise RuntimeError(f"AKShare 下载基金 {fund_code} 失败: {e}") from e

        if raw is None or raw.empty:
            raise ValueError(f"基金 {fund_code} 未返回任何数据，请检查代码是否正确")

        logger.info(f"   原始数据 {len(raw)} 行，列名: {list(raw.columns)}")

        # ---- 3. 数据清洗 ----
        # AKShare 该接口固定返回: 净值日期, 单位净值, 累计净值, 日增长率
        df = _clean_data(raw, date_col="净值日期", price_col="单位净值")
        df.columns = ["单位净值"]

        # ---- 4. 保存缓存 ----
        df.to_csv(cache_path)
        logger.info(f"✓ 已缓存至 {cache_path} ({len(df)} 行)")

    # ---- 5. 按日期切片 ----
    if start_date:
        df = df[df.index >= pd.Timestamp(_normalize_date(start_date))]
    if end_date:
        df = df[df.index <= pd.Timestamp(_normalize_date(end_date))]

    if df.empty:
        logger.warning(f"基金 {fund_code} 在指定区间内无数据")

    logger.info(f"   返回 {len(df)} 行，日期范围: {df.index.min()} ~ {df.index.max()}")
    return df


def fetch_stock_data(
    stock_code: str,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    adjust: str = "qfq",
    force_refresh: bool = False,
) -> pd.DataFrame:
    """
    获取 A 股股票的历史日 K 线数据（仅股票，不含 ETF）。

    内部使用 ``akshare.stock_zh_a_hist()``，并自动缓存到 ``data/{stock_code}.csv``。

    Parameters
    ----------
    stock_code : str
        股票代码，例如 "000001"（平安银行）。ETF 代码请使用 ``fetch_etf_data()``。
    start_date : str, optional
        起始日期，支持 "YYYYMMDD" 或 "YYYY-MM-DD"。
    end_date : str, optional
        结束日期，支持 "YYYYMMDD" 或 "YYYY-MM-DD"。
    adjust : str
        复权方式，默认 "qfq"（前复权）。可选: "" (不复权), "qfq", "hfq"。
    force_refresh : bool
        强制忽略本地缓存，重新下载。

    Returns
    -------
    pd.DataFrame
        单列 DataFrame，索引为日期，列名为 "收盘价"。
    """
    cache_path = _get_cache_path(stock_code)

    df = None if force_refresh else _read_cache_or_none(cache_path)

    if df is not None:
        logger.info(f"✓ 从缓存加载股票 {stock_code}: {cache_path}")
    else:
        download_start = "19900101"
        download_end = datetime.now().strftime("%Y%m%d")

        logger.info(f"↓ 下载股票 {stock_code} 的日K线 (复权={adjust or '不复权'}) ...")
        with _bypass_proxy():
            raw = _retry_call(
                lambda: ak.stock_zh_a_hist(
                    symbol=stock_code,
                    period="daily",
                    start_date=download_start,
                    end_date=download_end,
                    adjust=adjust,
                ),
                name=f"股票 {stock_code}",
            )

        if raw is None or raw.empty:
            raise ValueError(f"股票 {stock_code} 未返回任何数据，请检查代码是否正确")

        logger.info(f"   原始数据 {len(raw)} 行，列名: {list(raw.columns)}")

        df = _clean_data(raw, date_col="日期", price_col="收盘")
        df.columns = ["收盘价"]

        df.to_csv(cache_path)
        logger.info(f"✓ 已缓存至 {cache_path} ({len(df)} 行)")

    if start_date:
        df = df[df.index >= pd.Timestamp(_normalize_date(start_date))]
    if end_date:
        df = df[df.index <= pd.Timestamp(_normalize_date(end_date))]

    if df.empty:
        logger.warning(f"股票 {stock_code} 在指定区间内无数据")

    logger.info(f"   返回 {len(df)} 行，日期范围: {df.index.min()} ~ {df.index.max()}")
    return df


def fetch_etf_data(
    etf_code: str,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    force_refresh: bool = False,
) -> pd.DataFrame:
    """
    获取 ETF（交易型开放式指数基金）的历史净值数据。

    使用 ``akshare.fund_etf_fund_info_em()`` 走基金 API，
    避免 ``push2his.eastmoney.com`` 的代理阻断问题。

    Parameters
    ----------
    etf_code : str
        ETF 代码，例如 "510880"（红利 ETF）、"511260"（十年国债 ETF）。
    start_date : str, optional
        起始日期。
    end_date : str, optional
        结束日期。
    force_refresh : bool
        强制忽略本地缓存，重新下载。

    Returns
    -------
    pd.DataFrame
        单列 DataFrame，索引为日期，列名为 "收盘价"（实为单位净值）。
    """
    cache_path = _get_cache_path(etf_code)

    df = None if force_refresh else _read_cache_or_none(cache_path)

    if df is not None:
        logger.info(f"✓ 从缓存加载 ETF {etf_code}: {cache_path}")
    else:
        download_start = "19900101"
        download_end = datetime.now().strftime("%Y%m%d")

        logger.info(f"↓ 下载 ETF {etf_code} 的历史净值 ...")
        with _bypass_proxy():
            raw = _retry_call(
                lambda: ak.fund_etf_fund_info_em(
                    fund=etf_code,
                    start_date=download_start,
                    end_date=download_end,
                ),
                name=f"ETF {etf_code}",
            )

        if raw is None or raw.empty:
            raise ValueError(f"ETF {etf_code} 未返回任何数据，请检查代码是否正确")

        logger.info(f"   原始数据 {len(raw)} 行，列名: {list(raw.columns)}")

        # 基金 ETF API 返回: 净值日期, 单位净值, 累计净值, ...
        df = _clean_data(raw, date_col="净值日期", price_col="单位净值")
        df.columns = ["收盘价"]

        df.to_csv(cache_path)
        logger.info(f"✓ 已缓存至 {cache_path} ({len(df)} 行)")

    if start_date:
        df = df[df.index >= pd.Timestamp(_normalize_date(start_date))]
    if end_date:
        df = df[df.index <= pd.Timestamp(_normalize_date(end_date))]

    if df.empty:
        logger.warning(f"ETF {etf_code} 在指定区间内无数据")

    logger.info(f"   返回 {len(df)} 行，日期范围: {df.index.min()} ~ {df.index.max()}")
    return df


def fetch_asset_data(
    code: str,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    adjust: str = "qfq",
    force_refresh: bool = False,
) -> pd.DataFrame:
    """
    统一资产数据获取入口：自动检测代码类型并路由到对应的下载函数。

    路由规则::

        _detect_code_type(code)
          ├── 'etf'   → fetch_etf_data(code, start_date, end_date)
          ├── 'stock' → fetch_stock_data(code, start_date, end_date, adjust)
          └── 'fund'  → fetch_fund_data(code, start_date, end_date)

    Parameters
    ----------
    code : str
        6 位数字代码，类型由 ``_detect_code_type`` 自动判断。
    start_date : str, optional
        起始日期。
    end_date : str, optional
        结束日期。
    adjust : str
        复权方式（仅对股票生效）。
    force_refresh : bool
        强制忽略本地缓存，重新下载。

    Returns
    -------
    pd.DataFrame
        单列 DataFrame，索引为日期。
    """
    code_type = _detect_code_type(code)
    logger.info(f"检测到 {code} 类型为 '{code_type}'")

    if code_type == "etf":
        return fetch_etf_data(code, start_date=start_date, end_date=end_date,
                              force_refresh=force_refresh)
    elif code_type == "stock":
        return fetch_stock_data(code, start_date=start_date, end_date=end_date,
                                adjust=adjust, force_refresh=force_refresh)
    else:  # fund
        return fetch_fund_data(code, start_date=start_date, end_date=end_date,
                               force_refresh=force_refresh)


# ============================================================================
# 代码 → 名称查询（轻量级，用于 UI 自动填充）
# ============================================================================

def fetch_asset_name(code: str) -> str:
    """
    根据代码查询资产名称（ETF/基金/股票）。

    优先使用东方财富基金 API（快速），股票用 AKShare 个股信息接口。

    Parameters
    ----------
    code : str
        6 位数字代码。

    Returns
    -------
    str
        资产名称，查询失败返回空字符串。
    """
    import json
    import requests as _requests

    code_type = _detect_code_type(code)

    # ---- ETF / 基金：东方财富 fundgz API（快速、稳定）----
    if code_type in ("etf", "fund"):
        try:
            with _bypass_proxy():
                resp = _requests.get(
                    f"http://fundgz.1234567.com.cn/js/{code}.js",
                    timeout=5,
                )
            if resp.status_code == 200:
                text = resp.text
                # 去掉 JSONP 包装: jsonpgz({...});
                json_str = text[text.index("{") : text.rindex("}") + 1]
                data = json.loads(json_str)
                name = data.get("name", "")
                if name:
                    return str(name)
        except Exception:
            pass  # 静默失败，返回空字符串

    # ---- 股票：尝试 AKShare 个股信息 ----
    if code_type == "stock":
        try:
            with _bypass_proxy():
                info = ak.stock_individual_info_em(symbol=code)
            row = info[info["item"] == "股票简称"]
            if not row.empty:
                return str(row.iloc[0]["value"])
        except Exception:
            pass

    return ""


# ============================================================================
# 永久投资组合数据
# ============================================================================

# 默认资产池：名称 → ETF 代码
DEFAULT_PORTFOLIO_ASSETS: dict[str, str] = {
    "Stock": "510880",   # 红利 ETF（备选：510300 沪深300 ETF）
    "Bond":  "511260",   # 十年国债 ETF
    "Gold":  "518880",   # 黄金 ETF
    "Cash":  "511880",   # 银华日利货币 ETF（备选：511010 短债 ETF）
}


def fetch_permanent_portfolio_data(
    start_date: str = "2018-01-01",
    end_date: Optional[str] = None,
    assets: Optional[dict[str, str]] = None,
    force_refresh: bool = False,
) -> pd.DataFrame:
    """
    获取永久投资组合（All-Weather Portfolio）各类资产的历史日线数据。

    默认四类资产：
        - Stock (股票) : 红利 ETF (510880)
        - Bond  (债券) : 十年国债 ETF (511260)
        - Gold  (黄金) : 黄金 ETF (518880)
        - Cash  (现金) : 银华日利货币 ETF (511880)

    Parameters
    ----------
    start_date : str
        起始日期，默认 "2018-01-01"。
    end_date : str, optional
        结束日期，默认今天。
    assets : dict[str, str], optional
        资产名称 → ETF 代码 的映射，例如 ``{"Bond": "511260", "Cash": "511880"}``。
        不传则使用默认四类资产 ``DEFAULT_PORTFOLIO_ASSETS``。
    force_refresh : bool
        强制重新下载，忽略本地缓存。

    Returns
    -------
    pd.DataFrame
        列名为 assets 的 key，日期索引，缺失值已前向填充。

    Raises
    ------
    RuntimeError
        全部资产均获取失败时抛出。
    """
    if end_date is None:
        end_date = datetime.now().strftime("%Y-%m-%d")

    if assets is None:
        assets = DEFAULT_PORTFOLIO_ASSETS.copy()

    if not assets:
        raise ValueError("assets 字典不能为空，至少需要一种资产")

    pieces = {}
    failed = []

    for col_name, code in assets.items():
        logger.info(f"↓ 下载 {col_name} ({code}) ...")
        try:
            df = fetch_etf_data(
                code,
                start_date=start_date,
                end_date=end_date,
                force_refresh=force_refresh,
            )
            if df is None or df.empty:
                raise ValueError("返回空数据")

            # 取第一列（收盘价）并重命名
            series = df.iloc[:, 0].copy()
            series.name = col_name
            pieces[col_name] = series
            logger.info(f"   {col_name}: {len(series)} 行, "
                        f"{series.index.min().date()} ~ {series.index.max().date()}")

        except Exception as e:
            logger.warning(f"   {col_name} ({code}) 获取失败: {e}")
            failed.append(col_name)

    if not pieces:
        raise RuntimeError(
            f"永久投资组合数据全部获取失败。失败的资产: {failed}"
        )

    if failed:
        logger.warning(f"以下资产获取失败，将从组合中排除: {failed}")

    # ---- 合并为统一 DataFrame ----
    portfolio = pd.DataFrame(pieces)

    # 前向填充：处理各 ETF 上市日期不同导致的缺失值
    portfolio = portfolio.ffill()

    # 删除任一资产为 NaN 的行（确保回测时 bt 不会遇到 NaN 价格）
    # 注意：这意味着回测起始日 = 四只 ETF 中最晚上市的日期（如 511260 约 2017 年）
    portfolio = portfolio.dropna()

    logger.info(
        f"✓ 永久投资组合构建完成: {portfolio.shape[1]} 类资产, "
        f"{portfolio.shape[0]} 行, "
        f"{portfolio.index.min().date()} ~ {portfolio.index.max().date()}"
    )

    return portfolio


# ============================================================================
# 便捷工具
# ============================================================================

def clear_cache(code: Optional[str] = None) -> int:
    """
    清理本地缓存。

    Parameters
    ----------
    code : str, optional
        指定代码则只删除对应文件；不传则清空整个 data 目录。

    Returns
    -------
    int
        删除的文件数。
    """
    data_dir = _ensure_data_dir()
    count = 0

    if code:
        path = _get_cache_path(code)
        if os.path.exists(path):
            os.remove(path)
            logger.info(f"已删除缓存: {path}")
            count = 1
        else:
            logger.info(f"缓存不存在: {path}")
    else:
        for fname in os.listdir(data_dir):
            if fname.endswith(".csv"):
                os.remove(os.path.join(data_dir, fname))
                count += 1
        logger.info(f"已清空缓存目录 {data_dir}，共删除 {count} 个文件")

    return count


def list_cache() -> pd.DataFrame:
    """
    列出本地所有缓存文件及其信息。

    Returns
    -------
    pd.DataFrame
        列: code, rows, start_date, end_date, file_size_kb
    """
    data_dir = _ensure_data_dir()
    records = []

    for fname in sorted(os.listdir(data_dir)):
        if not fname.endswith(".csv"):
            continue
        path = os.path.join(data_dir, fname)
        code = fname[:-4]
        size_kb = os.path.getsize(path) / 1024

        try:
            df = pd.read_csv(path, index_col=0, parse_dates=True)
            records.append({
                "code": code,
                "rows": len(df),
                "start_date": df.index.min().strftime("%Y-%m-%d"),
                "end_date": df.index.max().strftime("%Y-%m-%d"),
                "file_size_kb": round(size_kb, 1),
            })
        except Exception:
            records.append({
                "code": code,
                "rows": -1,
                "start_date": "N/A",
                "end_date": "N/A",
                "file_size_kb": round(size_kb, 1),
            })

    return pd.DataFrame(records)


# ============================================================================
# 自检入口
# ============================================================================

if __name__ == "__main__":
    # ---- 基金示例 ----
    print("=" * 60)
    print("基金测试: 000001 (华夏成长混合)")
    try:
        fund_df = fetch_fund_data("000001", start_date="2024-01-01", end_date="2024-12-31")
        print(fund_df.head())
        print(f"...\n{fund_df.tail()}")
    except Exception as e:
        logger.error(f"基金测试失败: {e}")

    # ---- 股票示例 ----
    print("=" * 60)
    print("股票测试: 000001 (平安银行)")
    try:
        stock_df = fetch_stock_data("000001", start_date="2024-06-01", end_date="2024-12-31")
        print(stock_df.head())
        print(f"...\n{stock_df.tail()}")
    except Exception as e:
        logger.error(f"股票测试失败: {e}")

    # ---- 永久投资组合示例 ----
    print("=" * 60)
    print("永久投资组合测试: Stock(510880) + Bond(511260) + Gold(518880) + Cash(511880)")
    try:
        portfolio = fetch_permanent_portfolio_data(
            start_date="2024-01-01",
            end_date="2024-12-31",
        )
        print(f"形状: {portfolio.shape}")
        print(f"列名: {list(portfolio.columns)}")
        print(portfolio.head())
        print("...")
        print(portfolio.tail())
    except Exception as e:
        logger.error(f"永久投资组合测试失败: {e}")

    # ---- 缓存列表 ----
    print("=" * 60)
    print("本地缓存:")
    print(list_cache())
