"""
基金投资组合回测引擎
===================
基于 bt 框架，支持多基金均分仓位再平衡与单基金定投策略。
"""

from typing import Dict, Optional

import numpy as np
import pandas as pd
import bt

import builtins


def view(df):
    """调试专用的偷懒神器：一键看 DataFrame"""
    import dtale

    dtale.show(df).open_browser()


# 核心魔法：把它注入到 Python 的全局内置变量里
builtins.view = view

# ============================================================================
# 数据预处理
# ============================================================================

def _align_data(data_dict: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    """
    将多只基金的净值数据对齐到统一的日期索引。

    - 取每只基金的第一列作为净值序列
    - 沿时间轴做前向填充（处理个别日期缺失）
    - 删除仍有 NaN 的行（对齐初期）

    Parameters
    ----------
    data_dict : dict
        {基金代码: DataFrame(日期索引, 净值列)}

    Returns
    -------
    pd.DataFrame
        列 = 基金代码，行 = 统一日期索引
    """
    combined = pd.DataFrame({
        str(code): df.iloc[:, 0]
        for code, df in data_dict.items()
    })

    # 确保索引为 datetime
    if not isinstance(combined.index, pd.DatetimeIndex):
        combined.index = pd.to_datetime(combined.index)

    # 前向填充 + 删除初期无数据的行
    combined = combined.ffill().dropna()
    combined = combined.sort_index()

    if combined.empty:
        raise ValueError("数据对齐后为空：请检查各基金的日期范围是否有重叠")

    return combined


# ============================================================================
# 指标计算
# ============================================================================

def _compute_metrics(equity: pd.Series, annual_factor: float = 252.0) -> dict:
    """
    从资产净值序列计算三个核心风险/收益指标。

    Parameters
    ----------
    equity : pd.Series
        资产净值时间序列（日频）
    annual_factor : float
        年化因子，净值类资产一般用 252

    Returns
    -------
    dict
        {
            "annual_return": 年化收益率,
            "max_drawdown":  最大回撤,
            "sharpe_ratio":  年化夏普比率,
            "total_return":  总收益率,
            "volatility":    年化波动率,
        }
    """
    # 日收益率
    daily_ret = equity.pct_change().dropna()

    if len(daily_ret) < 2:
        return {
            "annual_return": 0.0,
            "max_drawdown": 0.0,
            "sharpe_ratio": 0.0,
            "total_return": 0.0,
            "volatility": 0.0,
        }

    # 总收益率
    total_return = (equity.iloc[-1] / equity.iloc[0]) - 1.0

    # 年化收益率： (1 + R_total) ^ (annual_factor / n_days) - 1
    n_days = len(daily_ret)
    annual_return = (1.0 + total_return) ** (annual_factor / n_days) - 1.0

    # 最大回撤
    peak = equity.cummax()
    drawdown = (equity - peak) / peak
    max_drawdown = drawdown.min()

    # 年化夏普比率（假设无风险利率为 0）
    daily_mean = daily_ret.mean()
    daily_std = daily_ret.std()
    if daily_std > 0:
        sharpe_ratio = (daily_mean / daily_std) * np.sqrt(annual_factor)
    else:
        sharpe_ratio = 0.0

    # 年化波动率
    volatility = daily_std * np.sqrt(annual_factor)

    return {
        "annual_return": round(annual_return, 4),
        "max_drawdown": round(max_drawdown, 4),
        "sharpe_ratio": round(sharpe_ratio, 4),
        "total_return": round(total_return, 4),
        "volatility": round(volatility, 4),
    }


# ============================================================================
# 核心回测函数
# ============================================================================

def run_portfolio_backtest(
    data_dict: Dict[str, pd.DataFrame],
    initial_capital: float = 100_000.0,
    strategy_name: Optional[str] = None,
) -> dict:
    """
    运行基金投资组合回测。

    策略逻辑：
        - **多只基金** → 每月初自动均分仓位并再平衡（Equal-Weight Monthly Rebalance）
        - **单只基金** → 每月初固定金额定投（DCA），将总资金均匀部署到全部月份

    Parameters
    ----------
    data_dict : dict
        基金代码 → pd.DataFrame 的映射。
        DataFrame 应为日期索引、净值/收盘价为第一列（由 ``fetch_fund_data`` 或
        ``fetch_stock_data`` 产出）。
    initial_capital : float
        初始资金，默认 100,000 元。

    Returns
    -------
    dict
        {
            "strategy_name":   策略名称,
            "fund_codes":      基金代码列表,
            "initial_capital": 初始资金,
            "equity_curve":    净值曲线 (pd.Series),
            "annual_return":   年化收益率,
            "max_drawdown":    最大回撤,
            "sharpe_ratio":    年化夏普比率,
            "total_return":    总收益率,
            "volatility":      年化波动率,
        }
    """

    # ---- 1. 数据对齐 ----
    df = data_dict['000001']
    prices = _align_data(data_dict)
    fund_codes = list(prices.columns)
    n_funds = len(fund_codes)

    # ---- 2. 构建 bt 策略 ----
    if n_funds > 1:
        # === 多基金：每月初等权再平衡 ===
        name = strategy_name or "EqualWeight-Monthly"
        strategy = bt.Strategy(
            name=name,
            algos=[
                bt.algos.RunMonthly(run_on_first_date=True),
                bt.algos.SelectAll(),
                bt.algos.WeighEqually(),
                bt.algos.Rebalance(),
            ],
        )
        backtest_data = prices

    else:
        # === 单基金：每月初固定金额定投 (DCA) ===
        name = strategy_name or "DCA-Monthly"
        fund_code = fund_codes[0]

        # 构造"现金"资产（净值恒为 1），模拟资金分批入场
        backtest_data = prices.copy()
        backtest_data["__cash__"] = 1.0

        # ---- 预计算 DCA 权重表：每个月的首个交易日增加投入比例 ----
        dates = backtest_data.index
        monthly_first_dates = []
        seen_months = set()
        for d in dates:
            mk = (d.year, d.month)
            if mk not in seen_months:
                seen_months.add(mk)
                monthly_first_dates.append(d)

        total_months = len(monthly_first_dates)
        if total_months == 0:
            raise ValueError("数据中没有完整的月度交易日")

        weight_records = []
        for i, d in enumerate(monthly_first_dates):
            pct = (i + 1) / total_months  # 每月递增
            weight_records.append({
                fund_code: min(pct, 1.0),
                "__cash__": max(1.0 - pct, 0.0),
            })
        dca_weights_df = pd.DataFrame(weight_records, index=monthly_first_dates)

        strategy = bt.Strategy(
            name=name,
            algos=[
                bt.algos.RunMonthly(run_on_first_date=True),
                bt.algos.SelectAll(),
                bt.algos.WeighTarget(weights=dca_weights_df),
                bt.algos.Rebalance(),
            ],
        )

    # ---- 3. 执行回测 ----
    bt_backtest = bt.Backtest(
        strategy=strategy,
        data=backtest_data,
        initial_capital=initial_capital,
        commissions=lambda q, p: 0.0,  # 基金无交易佣金
    )
    result = bt.run(bt_backtest)

    # ---- 4. 提取净值曲线 ----
    # result.prices 列名为策略名，取该列作为净值序列
    equity_curve = result.prices[name].dropna()

    # ---- 5. 计算指标 ----
    metrics = _compute_metrics(equity_curve)

    return {
        "strategy_name": name,
        "fund_codes": fund_codes,
        "initial_capital": initial_capital,
        "equity_curve": equity_curve,
        **metrics,
    }


# ============================================================================
# 辅助函数
# ============================================================================

def _count_months(date_index: pd.DatetimeIndex) -> int:
    """计算 DatetimeIndex 跨越的月份数量。"""
    start = date_index.min()
    end = date_index.max()
    return (end.year - start.year) * 12 + (end.month - start.month) + 1


def compare_strategies(
    data_dict: Dict[str, pd.DataFrame],
    initial_capital: float = 100_000.0,
) -> pd.DataFrame:
    """
    同时运行「等权再平衡」和「定投」两种策略，对比核心指标。

    注意：仅当 data_dict 只有 1 只基金时，两者才有对比意义；
    多基金场景下仅运行等权策略。

    Parameters
    ----------
    data_dict : dict
        基金数据字典
    initial_capital : float
        初始资金

    Returns
    -------
    pd.DataFrame
        指标对比表
    """
    results = []

    # 等权再平衡（多基金）或 一次性满仓（单基金时作为对照）
    if len(data_dict) > 1:
        res = run_portfolio_backtest(data_dict, initial_capital, strategy_name="EqualWeight")
        results.append(res)
    else:
        # 单基金：对比「一次性买入持有」vs「定投」
        res_lump = run_portfolio_backtest(
            data_dict, initial_capital, strategy_name="LumpSum"
        )
        # 修正：上述调用对单基金会走 DCA 分支，不走 LumpSum
        # 我们手动做一个全仓买入策略
        prices = _align_data(data_dict)
        code = list(prices.columns)[0]
        name = "LumpSum"
        s = bt.Strategy(
            name=name,
            algos=[
                bt.algos.RunOnce(),
                bt.algos.SelectAll(),
                bt.algos.WeighEqually(),
                bt.algos.Rebalance(),
            ],
        )
        bt_result = bt.run(bt.Backtest(s, prices, initial_capital=initial_capital,
                                       commissions=lambda q, p: 0.0))
        eq = bt_result.prices[name].dropna()
        metrics = _compute_metrics(eq)
        results.append({
            "strategy_name": name,
            "fund_codes": [code],
            "initial_capital": initial_capital,
            "equity_curve": eq,
            **metrics,
        })

        res_dca = run_portfolio_backtest(data_dict, initial_capital, strategy_name="DCA")
        results.append(res_dca)

    # 构建对比表
    rows = []
    for r in results:
        rows.append({
            "策略": r["strategy_name"],
            "标的": ", ".join(r["fund_codes"]),
            "年化收益率": r["annual_return"],
            "最大回撤": r["max_drawdown"],
            "夏普比率": r["sharpe_ratio"],
            "年化波动率": r["volatility"],
            "总收益率": r["total_return"],
        })
    return pd.DataFrame(rows)


# ============================================================================
# 永久投资组合 — 动态动量策略
# ============================================================================

def calculate_dynamic_weights(
    price_df: pd.DataFrame,
    lookback: int = 120,
) -> pd.DataFrame:
    """
    基于动量（过去 N 日收益率）计算每月动态调仓权重。

    逻辑：
        1. 每月末，计算各资产过去 ``lookback`` 个交易日的收益率
        2. 收益率为正的资产 → 下个月等权分配
        3. 收益率为负的资产 → 下个月权重 = 0%
        4. 若全部资产收益率为负 → 下个月 100% 持有 Cash

    Parameters
    ----------
    price_df : pd.DataFrame
        资产价格 DataFrame，日期索引，列如 ['Stock', 'Bond', 'Gold', 'Cash']。
    lookback : int
        动量回看窗口（交易日数），默认 120。

    Returns
    -------
    pd.DataFrame
        与 price_df 索引相同的权重表，列与 price_df 一致。
    """
    df = price_df.copy()
    assets = list(df.columns)
    months = df.index.to_period("M").unique()

    weights_df = pd.DataFrame(index=df.index, columns=assets, dtype=float)

    for i, month in enumerate(months):
        month_mask = df.index.to_period("M") == month
        month_dates = df.index[month_mask]

        if len(month_dates) == 0:
            continue

        if i == 0:
            # 第一个月：没有前月数据，等权分配
            w = 1.0 / len(assets)
            weights = {a: w for a in assets}
        else:
            # 取前一个月的最后一个交易日
            prev_month = months[i - 1]
            prev_dates = df.index[df.index.to_period("M") == prev_month]
            last_day_prev = prev_dates[-1]

            # 计算过去 lookback 日的收益率（含该日）
            end_loc = df.index.get_loc(last_day_prev)
            start_loc = max(0, end_loc - lookback)
            past_slice = df.iloc[start_loc : end_loc + 1]

            returns = past_slice.iloc[-1] / past_slice.iloc[0] - 1.0

            # 筛选正收益资产
            positive = [a for a in assets if returns[a] > 0]

            if positive:
                w = 1.0 / len(positive)
                weights = {a: (w if a in positive else 0.0) for a in assets}
            elif "Cash" in assets:
                # 全部负收益 & 有现金 → 100% 现金避险
                weights = {a: 1.0 if a == "Cash" else 0.0 for a in assets}
            else:
                # 全部负收益 & 无现金 → 等权持有（无法规避风险）
                w = 1.0 / len(assets)
                weights = {a: w for a in assets}

        # 填充当月所有交易日
        for d in month_dates:
            weights_df.loc[d] = weights

    # 前向填充（防御性：处理任何遗漏日期）
    weights_df = weights_df.ffill().fillna(1.0 / len(assets))

    return weights_df


def run_dynamic_permanent_portfolio(
    price_df: pd.DataFrame,
    weights_df: pd.DataFrame,
    initial_capital: float = 100_000.0,
    static_weights: Optional[dict[str, float]] = None,
) -> dict:
    """
    运行动态动量永久投资组合回测，与静态固定比例基准对比。

    Parameters
    ----------
    price_df : pd.DataFrame
        资产价格 DataFrame，日期索引，列名为资产名称。
    weights_df : pd.DataFrame
        由 ``calculate_dynamic_weights()`` 产出的动态权重表。
    initial_capital : float
        初始资金，默认 100,000 元。
    static_weights : dict[str, float], optional
        静态基准的各资产目标权重，如 ``{"沪深300": 0.3, "国债": 0.4, ...}``。
        不传则默认等权分配（1/N）。

    Returns
    -------
    dict
        {
            "dynamic_equity":   动态策略净值曲线 (pd.Series),
            "static_equity":    静态基准净值曲线 (pd.Series),
            "dynamic_metrics":  动态策略指标 (dict),
            "static_metrics":   静态策略指标 (dict),
            "comparison":       对比表 (pd.DataFrame),
        }
    """
    assets = list(price_df.columns)

    # ---- 动态动量策略 ----
    dyn_strategy = bt.Strategy(
        name="Dynamic-Momentum",
        algos=[
            bt.algos.RunMonthly(run_on_first_date=True),
            bt.algos.SelectAll(),
            bt.algos.WeighTarget(weights=weights_df),
            bt.algos.Rebalance(),
        ],
    )

    # ---- 静态固定比例基准 ----
    if static_weights is not None:
        # 标准化到总和 1.0，只保留 price_df 中存在的列
        sw = {a: static_weights.get(a, 0.0) for a in assets}
        total = sum(sw.values())
        if total > 0:
            sw = {a: v / total for a, v in sw.items()}

        static_name = "Static-Custom"
        # 获取每月首个交易日作为调仓日
        dates = price_df.index
        monthly_first = []
        seen = set()
        for d in dates:
            mk = (d.year, d.month)
            if mk not in seen:
                seen.add(mk)
                monthly_first.append(d)
        static_w_df = pd.DataFrame([sw] * len(monthly_first), index=monthly_first)

        static_strategy = bt.Strategy(
            name=static_name,
            algos=[
                bt.algos.RunMonthly(run_on_first_date=True),
                bt.algos.SelectAll(),
                bt.algos.WeighTarget(weights=static_w_df),
                bt.algos.Rebalance(),
            ],
        )

        static_label = "静态固定比例"
    else:
        # 默认等权
        n = len(assets)
        static_name = f"Static-1/{n}"
        static_strategy = bt.Strategy(
            name=static_name,
            algos=[
                bt.algos.RunMonthly(run_on_first_date=True),
                bt.algos.SelectAll(),
                bt.algos.WeighEqually(),
                bt.algos.Rebalance(),
            ],
        )
        static_label = f"静态均分 (1/{n})"

    # ---- 执行回测 ----
    bt_dyn = bt.Backtest(
        strategy=dyn_strategy,
        data=price_df,
        initial_capital=initial_capital,
        commissions=lambda q, p: 0.0,
    )
    bt_static = bt.Backtest(
        strategy=static_strategy,
        data=price_df,
        initial_capital=initial_capital,
        commissions=lambda q, p: 0.0,
    )

    result = bt.run(bt_dyn, bt_static)

    # ---- 提取净值曲线 ----
    dyn_equity = result.prices["Dynamic-Momentum"].dropna()
    static_equity = result.prices[static_name].dropna()

    # ---- 计算指标 ----
    dyn_metrics = _compute_metrics(dyn_equity)
    static_metrics = _compute_metrics(static_equity)

    # ---- 构建对比表 ----
    comparison = pd.DataFrame({
        "策略": ["动态动量", static_label],
        "年化收益率": [dyn_metrics["annual_return"], static_metrics["annual_return"]],
        "最大回撤": [dyn_metrics["max_drawdown"], static_metrics["max_drawdown"]],
        "夏普比率": [dyn_metrics["sharpe_ratio"], static_metrics["sharpe_ratio"]],
        "年化波动率": [dyn_metrics["volatility"], static_metrics["volatility"]],
        "总收益率": [dyn_metrics["total_return"], static_metrics["total_return"]],
    })

    return {
        "dynamic_equity": dyn_equity,
        "static_equity": static_equity,
        "dynamic_metrics": dyn_metrics,
        "static_metrics": static_metrics,
        "comparison": comparison,
    }


# ============================================================================
# 自检入口
# ============================================================================

if __name__ == "__main__":
    import sys
    sys.path.insert(0, ".")
    from data_fetcher import fetch_fund_data, fetch_stock_data, fetch_permanent_portfolio_data

    # ======== 示例 1: 多基金等权组合 ========
    print("=" * 60)
    print("示例 1: 双基金等权组合回测 (2023-01 ~ 2024-12)")
    print("=" * 60)

    funds = {
        "000001": fetch_fund_data("000001", "2023-01-01", "2024-12-31"),  # 华夏成长
        "002001": fetch_fund_data("002001", "2023-01-01", "2024-12-31"),  # 华夏回报
    }
    result_multi = run_portfolio_backtest(funds, initial_capital=100000)
    print(f"策略: {result_multi['strategy_name']}")
    print(f"标的: {result_multi['fund_codes']}")
    print(f"年化收益率: {result_multi['annual_return']:.2%}")
    print(f"最大回撤:   {result_multi['max_drawdown']:.2%}")
    print(f"夏普比率:   {result_multi['sharpe_ratio']:.2f}")
    print(f"总收益率:   {result_multi['total_return']:.2%}")
    print(f"净值曲线 (前5行):\n{result_multi['equity_curve'].head()}")

    # ======== 示例 2: 单基金定投 ========
    print("\n" + "=" * 60)
    print("示例 2: 单基金定投回测 (2023-01 ~ 2024-12)")
    print("=" * 60)

    single = {"000001": fetch_fund_data("000001", "2023-01-01", "2024-12-31")}
    result_dca = run_portfolio_backtest(single, initial_capital=100000)
    print(f"策略: {result_dca['strategy_name']}")
    print(f"年化收益率: {result_dca['annual_return']:.2%}")
    print(f"最大回撤:   {result_dca['max_drawdown']:.2%}")
    print(f"夏普比率:   {result_dca['sharpe_ratio']:.2f}")
    print(f"总收益率:   {result_dca['total_return']:.2%}")

    # ======== 示例 3: 策略对比 ========
    print("\n" + "=" * 60)
    print("示例 3: 一次性买入 vs 定投 对比")
    print("=" * 60)
    cmp = compare_strategies(single, initial_capital=100000)
    print(cmp.to_string(index=False))

    # ======== 示例 4: 永久投资组合 — 动态动量 vs 静态均分 ========
    print("\n" + "=" * 60)
    print("示例 4: 永久投资组合 — 动态动量 vs 静态 25% 均分")
    print("=" * 60)

    portfolio = fetch_permanent_portfolio_data(
        start_date="2019-01-01",
        end_date="2024-12-31",
    )
    print(f"组合数据: {portfolio.shape[0]} 行, 列: {list(portfolio.columns)}")

    weights = calculate_dynamic_weights(portfolio, lookback=120)
    print(f"权重表: {weights.shape[0]} 行")

    result_pp = run_dynamic_permanent_portfolio(portfolio, weights, initial_capital=100000)
    print("\n指标对比:")
    print(result_pp["comparison"].to_string(index=False))
