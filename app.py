"""
股票/基金量化回测平台
====================
基于 Streamlit 的 Web 界面，集成 data_fetcher 数据模块与 backtest_engine 回测引擎。

启动方式:  streamlit run app.py
"""

import logging
from datetime import datetime, timedelta

import pandas as pd
import numpy as np
import streamlit as st
import akshare as ak

from data_fetcher import (
    fetch_fund_data,
    fetch_asset_data,
    fetch_permanent_portfolio_data,
    list_cache,
)
from backtest_engine import (
    run_portfolio_backtest,
    compare_strategies,
    calculate_dynamic_weights,
    run_dynamic_permanent_portfolio,
)

# ═════════════════════════════════════════════════════════════════════════════
# 页面配置
# ═════════════════════════════════════════════════════════════════════════════

st.set_page_config(
    page_title="量化回测平台",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# 隐藏 logging 输出到 Streamlit
logging.getLogger().setLevel(logging.WARNING)

# ═════════════════════════════════════════════════════════════════════════════
# 缓存数据加载（避免重复请求 AKShare）
# ═════════════════════════════════════════════════════════════════════════════

@st.cache_data(ttl=3600, show_spinner=False)
def _load_asset_data(
    codes: tuple[str, ...],
    start_date: str,
    end_date: str,
    asset_type: str,
    force_refresh: bool = False,
) -> dict[str, pd.DataFrame]:
    """批量加载资产数据，失败时跳过并记录错误。"""
    # 基金 → 专用函数；股票/ETF → 自动检测路由
    if asset_type == "基金":
        fetch_fn = fetch_fund_data
    else:
        fetch_fn = fetch_asset_data
    results = {}
    for code in codes:
        code = code.strip()
        if not code:
            continue
        try:
            if asset_type == "基金":
                df = fetch_fn(code, start_date=start_date, end_date=end_date,
                              force_refresh=force_refresh)
            else:
                df = fetch_fn(code, start_date=start_date, end_date=end_date,
                              adjust="qfq", force_refresh=force_refresh)
            if df is not None and not df.empty:
                results[code] = df
            else:
                st.warning(f"代码 {code} 返回空数据")
        except Exception as e:
            st.error(f"获取 {code} 失败: {e}")
    return results


@st.cache_data(ttl=3600, show_spinner=False)
def _load_benchmark(start_date: str, end_date: str) -> pd.Series | None:
    """
    加载沪深 300 指数日线作为基准。
    返回归一化后的序列（起点 = 1.0），失败时返回 None。
    """
    try:
        raw = ak.stock_zh_index_daily(symbol="sh000300")
    except Exception:
        return None

    if raw is None or raw.empty:
        return None

    # 清洗
    raw["date"] = pd.to_datetime(raw["date"], errors="coerce")
    raw["close"] = pd.to_numeric(raw["close"], errors="coerce")
    raw = raw.dropna(subset=["date", "close"])
    raw = raw.set_index("date").sort_index()

    # 切片到请求区间
    start_ts = pd.Timestamp(start_date.replace("-", ""))
    end_ts = pd.Timestamp(end_date.replace("-", ""))
    raw = raw[(raw.index >= start_ts) & (raw.index <= end_ts)]

    if raw.empty:
        return None

    # 归一化
    return raw["close"] / raw["close"].iloc[0]


@st.cache_data(ttl=3600, show_spinner=False)
def _load_permanent_portfolio(
    start_date: str,
    end_date: str,
    asset_keys: tuple[str, ...],
    asset_codes: tuple[str, ...],
    force_refresh: bool = False,
) -> pd.DataFrame | None:
    """
    加载永久投资组合数据（支持自定义资产选择）。
    失败时返回 None。

    使用 tuple 参数确保 Streamlit 缓存 key 可哈希。
    """
    assets = dict(zip(asset_keys, asset_codes))
    try:
        return fetch_permanent_portfolio_data(
            start_date=start_date,
            end_date=end_date,
            assets=assets,
            force_refresh=force_refresh,
        )
    except Exception as e:
        st.error(f"永久投资组合数据加载失败: {e}")
        return None


# ═════════════════════════════════════════════════════════════════════════════
# 格式化工具
# ═════════════════════════════════════════════════════════════════════════════

def _fmt_pct(value: float) -> str:
    """百分比格式化，带正负号。"""
    return f"{value:+.2%}"


def _color_pct(value: float) -> str:
    """根据正负返回 CSS 颜色。"""
    if value > 0:
        return "normal"  # green in default metric
    elif value < 0:
        return "inverse"
    return "off"


# ═════════════════════════════════════════════════════════════════════════════
# 侧边栏
# ═════════════════════════════════════════════════════════════════════════════

with st.sidebar:
    st.header("⚙️ 参数设置")
    st.markdown("---")

    # ── 回测模式选择 ──
    mode = st.radio(
        "回测模式",
        options=["基金/股票", "永久投资组合"],
        horizontal=True,
        help="选择回测场景：\n\n"
             "• **基金/股票** — 自选标的，等权再平衡 / 定投\n"
             "• **永久投资组合** — 四类资产动态动量 vs 静态均分对比",
    )

    st.markdown("---")

    # ═══════════════════════════════════════════════════════════════
    # 模式 A：基金/股票
    # ═══════════════════════════════════════════════════════════════
    if mode == "基金/股票":
        # 资产类型
        asset_type = st.radio(
            "资产类型",
            options=["基金", "股票"],
            horizontal=True,
            help="选择「基金」获取净值数据，选择「股票」获取前复权日K线",
        )

        # 代码输入
        default_codes = "000001, 002001" if asset_type == "基金" else "000001, 000002"
        codes_input = st.text_input(
            "代码",
            value=default_codes,
            placeholder="输入代码，逗号分隔多个",
            help=f"例如：{default_codes}",
        )
        codes = [c.strip() for c in codes_input.replace("，", ",").split(",") if c.strip()]

        # 日期范围
        col1, col2 = st.columns(2)
        with col1:
            start_date = st.date_input(
                "起始日期",
                value=datetime.now() - timedelta(days=365 * 3),
                max_value=datetime.now(),
                key="fs_start",
            )
        with col2:
            end_date = st.date_input(
                "结束日期",
                value=datetime.now(),
                max_value=datetime.now(),
                key="fs_end",
            )

        # 初始资金
        initial_capital = st.number_input(
            "初始资金 (元)",
            min_value=10_000,
            max_value=10_000_000,
            value=100_000,
            step=10_000,
            format="%d",
            key="fs_capital",
        )

        st.markdown("---")

        # 高级选项
        with st.expander("⚡ 高级选项"):
            force_refresh = st.checkbox("强制刷新数据（忽略缓存）", value=False)

        # 开始按钮
        st.markdown("---")
        run_btn = st.button(
            "🚀 开始回测",
            type="primary",
            use_container_width=True,
            key="fs_run",
        )

        # 策略说明
        st.markdown("---")
        n_codes = len(codes)
        if n_codes > 1:
            st.caption(f"📌 策略：每月初**等权再平衡** ({n_codes} 只标的)")
        else:
            st.caption(f"📌 策略：每月初**固定金额定投** (DCA)")

    # ═══════════════════════════════════════════════════════════════
    # 模式 B：永久投资组合
    # ═══════════════════════════════════════════════════════════════
    else:
        # ── 初始化 session_state ──
        if "pp_rows" not in st.session_state:
            st.session_state.pp_rows = [
                {"id": "s1", "name": "股票", "code": "510880", "weight": 25.0},
                {"id": "b1", "name": "债券", "code": "511260", "weight": 25.0},
                {"id": "g1", "name": "黄金", "code": "518880", "weight": 25.0},
                {"id": "c1", "name": "现金", "code": "511880", "weight": 25.0},
            ]
            st.session_state._pp_next_id = 5

        # ── 资产列表（可增删）──
        st.caption("**组合资产配置**")

        # 表头
        h1, h2, h3, h4 = st.columns([3, 2, 1.5, 0.8])
        with h1:
            st.caption("名称")
        with h2:
            st.caption("代码")
        with h3:
            st.caption("静态比例")
        with h4:
            st.caption("")

        rows_to_delete = []
        for row in st.session_state.pp_rows:
            rid = row["id"]
            c1, c2, c3, c4 = st.columns([3, 2, 1.5, 0.8])
            with c1:
                row["name"] = st.text_input(
                    "名称", value=row["name"],
                    key=f"ppn_{rid}",
                    placeholder="如：沪深300",
                    label_visibility="collapsed",
                )
            with c2:
                row["code"] = st.text_input(
                    "代码", value=row["code"],
                    key=f"ppc_{rid}",
                    placeholder="如：510300",
                    label_visibility="collapsed",
                )
            with c3:
                row["weight"] = st.number_input(
                    "比例%", min_value=0.0, max_value=100.0,
                    value=float(row["weight"]), step=5.0,
                    key=f"ppw_{rid}",
                    label_visibility="collapsed",
                )
            with c4:
                if len(st.session_state.pp_rows) > 1:
                    if st.button("✕", key=f"ppd_{rid}", help="删除此行"):
                        rows_to_delete.append(rid)

        # 处理删除
        if rows_to_delete:
            st.session_state.pp_rows = [
                r for r in st.session_state.pp_rows if r["id"] not in rows_to_delete
            ]
            st.rerun()

        # 添加按钮
        if st.button("＋ 添加资产", use_container_width=True):
            new_id = f"a{st.session_state._pp_next_id}"
            st.session_state._pp_next_id += 1
            st.session_state.pp_rows.append({
                "id": new_id, "name": "", "code": "", "weight": 0.0,
            })
            st.rerun()

        # 合计验证
        total_weight = sum(r["weight"] for r in st.session_state.pp_rows)
        if abs(total_weight - 100.0) < 0.01:
            st.success(f"合计: {total_weight:.0f}% ✅")
        else:
            st.warning(f"合计: {total_weight:.0f}% {'⚠️ 超过100%' if total_weight > 100 else '⚠️ 不足100%'}")

        st.markdown("---")

        # 动量窗口参数
        lookback = st.selectbox(
            "动量窗口（交易日）",
            options=[60, 120, 240],
            index=1,
            help="过去 N 个交易日的收益率作为动量信号。\n\n"
                 "• **60 日** — 约 3 个月，对趋势变化反应更灵敏\n"
                 "• **120 日** — 约 6 个月，平衡灵敏度和稳定性\n"
                 "• **240 日** — 约 12 个月，更关注中长期趋势",
        )

        st.markdown("---")

        # 日期范围
        col1, col2 = st.columns(2)
        with col1:
            start_date = st.date_input(
                "起始日期",
                value=datetime(2019, 1, 1),
                max_value=datetime.now(),
                key="pp_start",
                help="建议从 2019-01-01 开始，确保有足够的历史数据计算动量",
            )
        with col2:
            end_date = st.date_input(
                "结束日期",
                value=datetime.now(),
                max_value=datetime.now(),
                key="pp_end",
            )

        # 初始资金
        initial_capital = st.number_input(
            "初始资金 (元)",
            min_value=10_000,
            max_value=10_000_000,
            value=100_000,
            step=10_000,
            format="%d",
            key="pp_capital",
        )

        st.markdown("---")

        # 高级选项
        with st.expander("⚡ 高级选项"):
            force_refresh = st.checkbox("强制刷新数据（忽略缓存）", value=False, key="pp_refresh")

        # 开始按钮
        st.markdown("---")
        run_btn = st.button(
            "🚀 开始回测",
            type="primary",
            use_container_width=True,
            key="pp_run",
        )

        # 策略说明
        st.markdown("---")
        st.caption(
            f"📌 **动态动量 ({lookback}日)：** 每月末计算各资产过去 "
            f"{lookback} 日收益率，正值等权、负值归零、全负则全仓现金"
        )
        st.caption(
            "📌 **静态固定比例：** 按左侧设定的比例每月初再平衡（对照组）"
        )

    # ── 缓存信息（两种模式共用）──
    st.markdown("---")
    if st.button("📋 查看本地缓存", use_container_width=True):
        cache_df = list_cache()
        if cache_df.empty:
            st.info("暂无缓存文件")
        else:
            st.dataframe(cache_df, use_container_width=True, hide_index=True)


# ═════════════════════════════════════════════════════════════════════════════
# 标题
# ═════════════════════════════════════════════════════════════════════════════

if mode == "基金/股票":
    st.title("📊 股票 / 基金量化回测平台")
    st.caption("数据源：东方财富 · 回测引擎：bt · 基准：沪深300")
else:
    st.title("🏛️ 永久投资组合 — 动态动量策略")
    st.caption("中国版 All-Weather Portfolio · 动量择时 vs 静态持有")

# ═════════════════════════════════════════════════════════════════════════════
# 主面板逻辑
# ═════════════════════════════════════════════════════════════════════════════

if run_btn:
    start_str = start_date.strftime("%Y-%m-%d")
    end_str = end_date.strftime("%Y-%m-%d")

    # ========================================================================
    # 模式 A：基金/股票回测（原有逻辑）
    # ========================================================================
    if mode == "基金/股票":
        # ── 校验 ────────────────────────────────────────────────────────
        if not codes:
            st.error("请至少输入一个代码")
            st.stop()

        if start_date >= end_date:
            st.error("起始日期必须早于结束日期")
            st.stop()

        # ── 1. 加载数据 ────────────────────────────────────────────────
        with st.spinner("正在加载资产数据..."):
            if force_refresh:
                _load_asset_data.clear()
                _load_benchmark.clear()
            data_dict = _load_asset_data(
                tuple(codes), start_str, end_str, asset_type, force_refresh=force_refresh
            )

        if not data_dict:
            st.error("没有成功获取任何资产数据，请检查代码或网络")
            st.stop()

        valid_codes = list(data_dict.keys())
        st.success(f"成功加载 {len(valid_codes)} 只标的: {', '.join(valid_codes)}")

        # ── 2. 运行回测 ────────────────────────────────────────────────
        with st.spinner("正在运行回测..."):
            try:
                result = run_portfolio_backtest(
                    data_dict,
                    initial_capital=float(initial_capital),
                )
            except Exception as e:
                st.error(f"回测执行失败: {e}")
                st.stop()

        # ── 3. 加载基准 ────────────────────────────────────────────────
        with st.spinner("正在加载基准 (沪深300)..."):
            benchmark_norm = _load_benchmark(start_str, end_str)

        # ── 4. 显示结果 ────────────────────────────────────────────────

        st.markdown("---")

        # ---- 4a. 策略信息 ----
        st.subheader(f"📌 策略: {result['strategy_name']}")
        st.caption(f"标的: {', '.join(result['fund_codes'])} | "
                   f"区间: {start_str} → {end_str} | "
                   f"初始资金: ¥{initial_capital:,.0f}")

        st.markdown("---")

        # ---- 4b. 核心指标卡片 ----
        metric_cols = st.columns(4)

        metrics_def = [
            ("💰 总收益率", result["total_return"], _fmt_pct),
            ("📈 年化收益率", result["annual_return"], _fmt_pct),
            ("📉 最大回撤", result["max_drawdown"], _fmt_pct),
            ("⚡ 夏普比率", result["sharpe_ratio"], lambda v: f"{v:.2f}"),
        ]

        for col, (label, value, fmt_fn) in zip(metric_cols, metrics_def):
            with col:
                st.metric(
                    label=label,
                    value=fmt_fn(value),
                    delta=None,
                )

        # 补充一行：波动率 + 终值
        metric_cols2 = st.columns(4)
        final_value = initial_capital * (1 + result["total_return"])
        with metric_cols2[0]:
            st.metric("📊 年化波动率", _fmt_pct(result["volatility"]))
        with metric_cols2[1]:
            st.metric("🏁 最终资产", f"¥{final_value:,.0f}")
        with metric_cols2[2]:
            n_days = len(result["equity_curve"])
            st.metric("📅 交易日数", f"{n_days}")
        with metric_cols2[3]:
            profit = final_value - initial_capital
            st.metric("💵 盈亏金额", f"¥{profit:+,.0f}")

        st.markdown("---")

        # ---- 4c. 净值走势图 ----
        st.subheader("📈 净值走势对比")

        equity = result["equity_curve"]
        equity_norm = equity / equity.iloc[0]
        chart_data = pd.DataFrame({"策略净值": equity_norm})

        if benchmark_norm is not None:
            aligned_benchmark = benchmark_norm.reindex(equity_norm.index, method="ffill")
            chart_data["沪深300"] = aligned_benchmark

        st.line_chart(
            chart_data,
            use_container_width=True,
            height=400,
        )

        col_legend1, col_legend2 = st.columns(2)
        with col_legend1:
            st.caption("🔵 策略净值 — 归一化起点 = 1.0")
        if benchmark_norm is not None:
            with col_legend2:
                st.caption("🟠 沪深300 — 同期归一化")

        st.markdown("---")

        # ---- 4d. 单基金：策略对比表 ----
        if len(valid_codes) == 1:
            st.subheader("🔍 一次性买入 vs 定投 对比")
            try:
                cmp_df = compare_strategies(data_dict, initial_capital=float(initial_capital))
                display_cols = ["策略", "年化收益率", "最大回撤", "夏普比率", "年化波动率", "总收益率"]
                st.dataframe(
                    cmp_df[display_cols],
                    use_container_width=True,
                    hide_index=True,
                )
            except Exception as e:
                st.warning(f"策略对比计算失败: {e}")

            st.markdown("---")

        # ---- 4e. 详细数据展开区 ----
        with st.expander("📋 查看详细数据", expanded=False):
            tab1, tab2, tab3 = st.tabs(["净值序列", "资产原始数据", "策略统计"])

            with tab1:
                st.caption("策略每日净值 (前 100 行)")
                st.dataframe(
                    equity.tail(100).to_frame("净值").style.format("{:.4f}"),
                    use_container_width=True,
                )

            with tab2:
                st.caption("各资产原始行情")
                for code, df in data_dict.items():
                    st.text(f"━━━ {code} ━━━")
                    st.dataframe(df.head(50), use_container_width=True)

            with tab3:
                st.caption("收益分布统计")
                daily_ret = equity.pct_change().dropna()
                stats = {
                    "统计量": ["均值", "标准差", "偏度", "峰度", "最小值", "25%分位", "中位数", "75%分位", "最大值"],
                    "日收益率": [
                        f"{daily_ret.mean():.6f}",
                        f"{daily_ret.std():.6f}",
                        f"{daily_ret.skew():.4f}",
                        f"{daily_ret.kurtosis():.4f}",
                        f"{daily_ret.min():.6f}",
                        f"{daily_ret.quantile(0.25):.6f}",
                        f"{daily_ret.median():.6f}",
                        f"{daily_ret.quantile(0.75):.6f}",
                        f"{daily_ret.max():.6f}",
                    ],
                }
                st.dataframe(pd.DataFrame(stats), use_container_width=True, hide_index=True)

    # ========================================================================
    # 模式 B：永久投资组合回测
    # ========================================================================
    else:
        # ── 校验 ────────────────────────────────────────────────────────
        if start_date >= end_date:
            st.error("起始日期必须早于结束日期")
            st.stop()

        # ── 从 session_state 提取资产配置 ──────────────────────────────
        pp_assets: dict[str, str] = {}
        pp_static_weights: dict[str, float] = {}
        for row in st.session_state.pp_rows:
            name = row["name"].strip()
            code = row["code"].strip()
            if name and code:  # 跳过空行
                pp_assets[name] = code
                pp_static_weights[name] = row["weight"] / 100.0

        if not pp_assets:
            st.error("请至少配置一项有效资产（名称和代码均不能为空）")
            st.stop()

        # ── 1. 加载永久投资组合数据 ────────────────────────────────────
        with st.spinner(f"正在加载 {len(pp_assets)} 项资产数据..."):
            if force_refresh:
                _load_permanent_portfolio.clear()
            asset_keys_tuple = tuple(pp_assets.keys())
            asset_codes_tuple = tuple(pp_assets.values())
            portfolio = _load_permanent_portfolio(
                start_str, end_str,
                asset_keys=asset_keys_tuple,
                asset_codes=asset_codes_tuple,
                force_refresh=force_refresh,
            )

        if portfolio is None or portfolio.empty:
            st.error("永久投资组合数据加载失败，请检查网络或稍后重试")
            st.stop()

        asset_names = list(portfolio.columns)
        n_assets = len(asset_names)
        static_label = "静态固定比例"
        st.success(
            f"成功加载 {len(asset_names)} 类资产 ({', '.join(asset_names)}) | "
            f"{portfolio.shape[0]} 个交易日 | "
            f"{portfolio.index.min().strftime('%Y-%m-%d')} → {portfolio.index.max().strftime('%Y-%m-%d')}"
        )

        # ── 2. 计算动态权重 ────────────────────────────────────────────
        with st.spinner(f"正在计算动态动量权重 (窗口={lookback}日)..."):
            weights_df = calculate_dynamic_weights(portfolio, lookback=lookback)

        # ── 3. 运行双策略回测 ──────────────────────────────────────────
        with st.spinner("正在运行双策略回测..."):
            try:
                result = run_dynamic_permanent_portfolio(
                    portfolio,
                    weights_df,
                    initial_capital=float(initial_capital),
                    static_weights=pp_static_weights,
                )
            except Exception as e:
                st.error(f"回测执行失败: {e}")
                st.stop()

        dyn_metrics = result["dynamic_metrics"]
        static_metrics = result["static_metrics"]
        dyn_equity = result["dynamic_equity"]
        static_equity = result["static_equity"]

        # ═══════════════════════════════════════════════════════════════
        # 4a. 核心指标对比卡片
        # ═══════════════════════════════════════════════════════════════
        st.markdown("---")
        st.subheader("📊 策略指标对比")

        # --- 第一行：年化收益率 + 最大回撤 ---
        st.markdown("##### 收益与风险核心指标")
        col_dyn, col_static, col_diff = st.columns(3)

        # 计算差值
        ret_diff = dyn_metrics["annual_return"] - static_metrics["annual_return"]
        dd_diff = dyn_metrics["max_drawdown"] - static_metrics["max_drawdown"]
        sharpe_diff = dyn_metrics["sharpe_ratio"] - static_metrics["sharpe_ratio"]

        with col_dyn:
            st.markdown("#### 🔴 动态动量")
            metric_cols_inner = st.columns(2)
            with metric_cols_inner[0]:
                st.metric("年化收益率", _fmt_pct(dyn_metrics["annual_return"]))
            with metric_cols_inner[1]:
                st.metric("最大回撤", _fmt_pct(dyn_metrics["max_drawdown"]))
            metric_cols_inner2 = st.columns(2)
            with metric_cols_inner2[0]:
                st.metric("夏普比率", f"{dyn_metrics['sharpe_ratio']:.2f}")
            with metric_cols_inner2[1]:
                st.metric("总收益率", _fmt_pct(dyn_metrics["total_return"]))

        with col_static:
            st.markdown(f"#### 🔵 {static_label}")
            metric_cols_inner = st.columns(2)
            with metric_cols_inner[0]:
                st.metric("年化收益率", _fmt_pct(static_metrics["annual_return"]))
            with metric_cols_inner[1]:
                st.metric("最大回撤", _fmt_pct(static_metrics["max_drawdown"]))
            metric_cols_inner2 = st.columns(2)
            with metric_cols_inner2[0]:
                st.metric("夏普比率", f"{static_metrics['sharpe_ratio']:.2f}")
            with metric_cols_inner2[1]:
                st.metric("总收益率", _fmt_pct(static_metrics["total_return"]))

        with col_diff:
            st.markdown("#### ⚡ 动态 − 静态")
            st.metric(
                "年化收益差",
                _fmt_pct(ret_diff),
                delta=_fmt_pct(ret_diff) if ret_diff != 0 else None,
                delta_color="normal" if ret_diff > 0 else "inverse",
            )
            st.metric(
                "回撤改善",
                _fmt_pct(-dd_diff),  # 正值 = 回撤更小
                delta=_fmt_pct(-dd_diff) if dd_diff != 0 else None,
                delta_color="normal" if dd_diff < 0 else "inverse",
            )
            st.metric(
                "夏普差",
                f"{sharpe_diff:+.2f}",
                delta=f"{sharpe_diff:+.2f}" if sharpe_diff != 0 else None,
                delta_color="normal" if sharpe_diff > 0 else "inverse",
            )

        # 第二行：波动率 + 最终资产
        metric_cols_bot = st.columns(4)
        dyn_final = initial_capital * (1 + dyn_metrics["total_return"])
        static_final = initial_capital * (1 + static_metrics["total_return"])

        with metric_cols_bot[0]:
            st.metric(
                "📊 动态波动率",
                _fmt_pct(dyn_metrics["volatility"]),
            )
        with metric_cols_bot[1]:
            st.metric(
                "📊 静态波动率",
                _fmt_pct(static_metrics["volatility"]),
            )
        with metric_cols_bot[2]:
            st.metric("🏁 动态终值", f"¥{dyn_final:,.0f}")
        with metric_cols_bot[3]:
            st.metric("🏁 静态终值", f"¥{static_final:,.0f}")

        # ═══════════════════════════════════════════════════════════════
        # 4b. 净值走势对比图
        # ═══════════════════════════════════════════════════════════════
        st.markdown("---")
        st.subheader("📈 净值走势对比")

        # 归一化
        equity_chart = pd.DataFrame({
            "动态动量": dyn_equity / dyn_equity.iloc[0],
            static_label: static_equity / static_equity.iloc[0],
        })

        st.line_chart(
            equity_chart,
            use_container_width=True,
            height=400,
        )

        col_l1, col_l2 = st.columns(2)
        with col_l1:
            st.caption(f"🔴 动态动量 ({lookback}日) — 根据动量信号每月调仓")
        with col_l2:
            st.caption(f"🔵 {static_label} — 每月初等权再平衡（对照组）")

        # ═══════════════════════════════════════════════════════════════
        # 4c. 动态权重堆叠面积图
        # ═══════════════════════════════════════════════════════════════
        st.markdown("---")
        st.subheader("🎨 动态权重变化（堆叠面积图）")
        st.caption("展示每个月各类资产的仓位占比如何随动量信号变化。")

        # 重采样到月度以让图表更清晰
        monthly_weights = weights_df.resample("MS").first().dropna()

        st.area_chart(
            monthly_weights,
            use_container_width=True,
            height=400,
        )

        # 权重统计摘要
        st.markdown("##### 📋 各资产持仓时间占比")
        # 计算每列非零的时间占比
        nonzero_pct = {}
        for col in asset_names:
            pct = (weights_df[col] > 0).mean()
            nonzero_pct[col] = pct

        stat_cols = st.columns(len(asset_names))
        for i, (asset, pct) in enumerate(nonzero_pct.items()):
            with stat_cols[i]:
                st.metric(
                    f"• {asset}",
                    f"{pct:.1%}",
                    delta="持仓时间",
                    delta_color="off",
                )

        # 补充：各资产平均权重
        st.caption("各资产平均权重（全时段）：" + " | ".join(
            f"**{asset}**: {weights_df[asset].mean():.1%}"
            for asset in asset_names
        ))

        # ═══════════════════════════════════════════════════════════════
        # 4d. 详细数据展开区
        # ═══════════════════════════════════════════════════════════════
        st.markdown("---")
        with st.expander("📋 查看详细数据", expanded=False):
            tab1, tab2, tab3 = st.tabs(["指标对比表", "动态权重表", "原始资产数据"])

            with tab1:
                st.caption("动态动量 vs 静态均分 — 完整指标对比")
                st.dataframe(
                    result["comparison"],
                    use_container_width=True,
                    hide_index=True,
                )

            with tab2:
                st.caption(f"动态权重表 ({lookback}日动量) — 每月首个交易日")
                st.dataframe(
                    monthly_weights.style.format("{:.2%}"),
                    use_container_width=True,
                )

            with tab3:
                st.caption("各资产原始收盘价")
                st.dataframe(
                    portfolio.head(100),
                    use_container_width=True,
                )

else:
    # ── 未点击时的欢迎页 ─────────────────────────────────────────────────
    st.markdown("---")

    if mode == "基金/股票":
        col_welcome, col_preview = st.columns([1, 1])

        with col_welcome:
            st.markdown("""
            ### 👋 欢迎使用量化回测平台

            本平台集成 **AKShare 东方财富数据源** 与 **bt 回测引擎**，
            支持基金净值与 A 股日 K 线的策略回测。

            ---

            #### 🚀 快速开始
            1. 在左侧选择 **资产类型**（基金 / 股票）
            2. 输入 **代码**（支持逗号分隔多只标的）
            3. 设定 **日期范围** 与 **初始资金**
            4. 点击 **「开始回测」** 按钮

            ---

            #### 📌 策略说明
            | 场景 | 策略 |
            |------|------|
            | 多只标的 | 每月初 **等权再平衡** |
            | 单只标的 | 每月初 **固定金额定投** (DCA) |

            ---

            #### 📊 你将看到
            - 四大核心指标（总收益 / 年化收益 / 最大回撤 / 夏普比率）
            - 策略 vs 沪深300 净值对比曲线
            - 一次性买入 vs 定投 对照（单基金）
            - 完整数据与收益分布统计
            """)

        with col_preview:
            st.info("""
            #### 💡 试试这些代码

            **基金:**
            - `000001` — 华夏成长混合
            - `002001` — 华夏回报混合
            - `110011` — 易方达中小盘

            **股票:**
            - `000001` — 平安银行
            - `600519` — 贵州茅台
            - `000858` — 五粮液
            """)

    else:
        # 永久投资组合欢迎页
        col_welcome, col_preview = st.columns([1, 1])

        with col_welcome:
            st.markdown("""
            ### 👋 永久投资组合 — 动态动量策略

            自由定义资产组合（名称、代码、比例），使用 **动量信号** 动态调仓，
            与 **静态固定比例** 对照。

            ---

            #### 🏗️ 策略逻辑

            **动态动量 (Dynamic Momentum):**
            1. 每月末，计算各资产过去 N 个交易日收益率
            2. 正收益资产 → 下月等权分配
            3. 负收益资产 → 下月空仓（权重 = 0%）
            4. 全部负收益 → 全仓现金（无现金时等权持有）

            **静态固定比例:**
            - 按你设定的比例每月初再平衡（对照组）

            ---

            #### 🔧 自由配置
            - 点击 **＋ 添加资产** 增加行
            - 点击 **✕** 删除行
            - 自定义 **名称**（任意中文/英文）
            - 填入 **代码**（ETF/股票/基金均可，自动检测类型）
            - 设定 **静态比例**（合计应为 100%）

            ---

            #### 📊 你将看到
            - 动态 vs 静态 **指标卡对比**（年化收益 / 最大回撤 / 夏普比率）
            - 两条 **净值走势曲线** 叠加对比
            - 🎨 **动态权重堆叠面积图** — 直观展示仓位变化
            - 各资产持仓时间占比与平均权重
            """)

        with col_preview:
            st.info(f"""
            #### 💡 参数建议

            **动量窗口选择：**
            - **60 日** (~3个月) — 对趋势变化更灵敏，适合震荡市
            - **120 日** (~6个月) — 平衡灵敏度和稳定性（推荐）
            - **240 日** (~12个月) — 更关注中长期趋势，减少换手

            ---

            #### 🔍 观察要点

            1. **回撤改善** — 动量策略是否有效降低了最大回撤？
            2. **权重变化** — 在哪些时段重仓了黄金/债券？
            3. **空仓时段** — 何时全仓现金？是否正确规避了大跌？
            4. **夏普比率** — 风险调整后收益是否优于静态持有？

            ---

            > 提示：可以尝试切换不同的动量窗口，
            > 观察参数变化对策略表现的影响。
            """)
