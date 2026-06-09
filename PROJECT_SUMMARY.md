# 量化回测平台 — 项目总结

> 一个基于 **AKShare + bt + Streamlit** 的股票/基金量化回测 Web 平台。
> 从数据获取 → 策略回测 → Web 可视化，全链路闭环。

---

## 一、项目概览

本项目实现了一套完整的量化回测工具体系，包含三个核心模块：

```
e:\Ai_Trading\
├── data_fetcher.py         # 模块一：数据下载与管理
├── backtest_engine.py      # 模块二：策略回测引擎
├── app.py                  # 模块三：Streamlit Web 界面
├── requirements.txt        # 依赖清单
├── .venv\                  # Python 3.13 虚拟环境
└── data\                   # 本地 CSV 缓存目录（自动生成）
```

---

## 二、开发路线图

### 阶段 1：数据层 ([data_fetcher.py](e:\Ai_Trading\data_fetcher.py))

**目标：** 打通 AKShare 数据源，实现可靠的本地数据管理。

| 函数 | 功能 | 数据源 |
|------|------|--------|
| `fetch_fund_data()` | 获取场外基金历史单位净值 | `akshare.fund_open_fund_info_em()` |
| `fetch_stock_data()` | 获取 A 股日 K 线（仅股票） | `akshare.stock_zh_a_hist()` |
| `fetch_etf_data()` | 获取 ETF 历史净值（走基金 API） | `akshare.fund_etf_fund_info_em()` |
| `fetch_asset_data()` | **统一入口**：自动检测代码类型并路由 | 自动分发到上述三个函数 |
| `_detect_code_type()` | 代码类型检测（stock/etf/fund） | — |
| `fetch_permanent_portfolio_data()` | 一键构建四大类资产数据 | 组合调用 `fetch_etf_data()` |
| `list_cache()` | 列出本地所有缓存文件 | — |
| `clear_cache()` | 清理指定或全部缓存 | — |

**类型检测规则 (`_detect_code_type`)：**

| 代码前缀 | 判定类型 | 示例 |
|---------|---------|------|
| `51`/`56`/`58`/`159` | `etf` | 510880 (红利), 511260 (国债), 518880 (黄金), 159915 (创业板) |
| `6` | `stock` | 600519 (茅台), 601318 (平安) |
| `000`-`003`/`30` | `stock` | 000001 (平安银行), 300750 (宁德时代) |
| 其他纯数字 | `fund` | 110011 (易方达中小盘), 004997 (广发) |

**请求路由流程图：**

```
fetch_asset_data(code)
  │
  ├── _detect_code_type(code)
  │     ├─ 'etf'   →  fetch_etf_data()      → fund_etf_fund_info_em    (基金服务器)
  │     ├─ 'stock' →  fetch_stock_data()     → stock_zh_a_hist          (东方财富股票)
  │     └─ 'fund'  →  fetch_fund_data()      → fund_open_fund_info_em   (基金服务器)
  │
  └── 统一清洗 → data/{code}.csv 缓存
```

**设计要点：**

- **前置类型检测**：`_detect_code_type()` 根据代码前缀判定 stock/etf/fund，避免"先试股票 API 再降级"的资源浪费
- **统一清洗流水线** (`_clean_data`)：日期列 → `datetime64` → 设为索引 → 仅保留价格列 → `pd.to_numeric` → `dropna` → 排序
- **双层缓存策略**：`data/{code}.csv` 存在则直接读取，不存在则 AKShare 下载后保存
- **日期格式兼容**：`YYYYMMDD` / `YYYY-MM-DD` 均可输入，`_normalize_date()` 统一处理
- **网络韧性**：`_bypass_proxy()` 绕过代理 + `_retry_call()` 指数退避重试 (2s/4s)
- **异常安全**：网络错误 → `RuntimeError`，空数据 → `ValueError`，缓存损坏 → 自动降级重下

**永久投资组合 (`fetch_permanent_portfolio_data()`)：**

灵活获取自由组合的资产历史日线，用于构建中国版 All-Weather Portfolio。

默认四类资产（定义在 `DEFAULT_PORTFOLIO_ASSETS`）：

| 资产类别 | 默认 ETF | 代码 | 备选 |
|---------|----------|------|------|
| 股票 (Stock) | 红利 ETF | 510880 | 沪深300 ETF (510300) |
| 债券 (Bond) | 十年国债 ETF | 511260 | — |
| 黄金 (Gold) | 黄金 ETF | 518880 | — |
| 现金 (Cash) | 银华日利货币 ETF | 511880 | 短债 ETF (511010) |

- **自定义组合**：通过 `assets` 参数传入任意 `{名称: ETF代码}` 字典，例如 `{"Bond": "511260", "Cash": "511880"}` 仅做债券+现金
- 返回值：统一 `DataFrame`，列名为 assets 的 key，日期索引
- 缺失值处理：`ffill()` 前向填充 + `dropna()` 删除任一资产缺失的行（回测从最晚上市 ETF 开始）

### 阶段 2：策略层 ([backtest_engine.py](e:\Ai_Trading\backtest_engine.py))

**目标：** 基于 `bt` 框架实现可复用的回测核心。

| 函数 | 功能 |
|------|------|
| `run_portfolio_backtest()` | 核心回测入口，自适应策略选择 |
| `compare_strategies()` | 一次性买入 vs 定投对比 |
| `calculate_dynamic_weights()` | 120 日动量动态权重计算 | 永久投资组合专用 |
| `run_dynamic_permanent_portfolio()` | 动态动量 vs 静态 25% 均分对比 | 永久投资组合专用 |
| `_compute_metrics()` | 从净值曲线提取五大指标 |

**策略矩阵：**

| 输入标的数 | 自动策略 | bt 算法栈 |
|-----------|---------|----------|
| **多只** | 每月初等权再平衡 | `RunMonthly` → `SelectAll` → `WeighEqually` → `Rebalance` |
| **单只** | 每月初固定金额定投 (DCA) | `RunMonthly` → `SelectAll` → `WeighTarget(预计算权重表)` → `Rebalance` |

**DCA 实现细节（核心技术点）：**

单基金定投的难点在于 `bt` 框架本身不原生支持"每月新增资金"。解决方案：
1. 在数据中插入虚拟现金资产 `__cash__`（净值恒为 1.0）
2. 预先扫描所有交易日的"每月首日"，生成逐月递增的权重 DataFrame
3. 将该 DataFrame 传入 `WeighTarget`，实现每月自动从现金向基金转移固定比例

**指标计算公式：**

| 指标 | 公式 |
|------|------|
| 年化收益率 | $(1 + R_{total})^{252 / n\_days} - 1$ |
| 最大回撤 | $\min(equity / cummax - 1)$ |
| 夏普比率 | $mean(daily\_ret) / std(daily\_ret) \times \sqrt{252}$ |
| 年化波动率 | $std(daily\_ret) \times \sqrt{252}$ |

**永久投资组合动态动量策略（新增）：**

| 策略 | bt 算法栈 | 权重逻辑 |
|------|----------|---------|
| **动态动量 (120日)** | `RunMonthly` → `SelectAll` → `WeighTarget(weights_df)` → `Rebalance` | 每月末计算各资产过去 120 日收益率，正值等权、负值归零、全负则全仓现金 |
| **静态均分 (25%)** | `RunMonthly` → `SelectAll` → `WeighEqually` → `Rebalance` | 四类资产每月初各 25% 等权再平衡（对照组） |

动量权重计算流程：
```
price_df (Stock/Bond/Gold/Cash 日线)
  │
  └── for 每月:
        ├── 取前月末最后交易日
        ├── 计算过去 120 日收益率
        ├── 筛选正收益资产 → 等权分配
        ├── 全部负收益 → 100% Cash
        └── 填入当月所有交易日
  │
  └── weights_df (与 price_df 同索引)
```

`run_dynamic_permanent_portfolio()` 同时运行两条策略，返回净值曲线 + 指标对比表，
直接可用于 Streamlit 图表展示。

### 阶段 3：表现层 ([app.py](e:\Ai_Trading\app.py))

**目标：** 用 Streamlit 将数据 + 回测组装成可交互的 Web 应用，支持双模式切换。

**双模式架构：**

侧边栏顶部 `st.radio` 切换两种回测模式，各自的参数区、主面板、欢迎页完全独立。

```
侧边栏:
  ┌─ 回测模式: [基金/股票] [永久投资组合] ─┐
  │                                        │
  │  (根据模式显示不同参数区)                │
  │                                        │
  │  [🚀 开始回测]                          │
  └────────────────────────────────────────┘
```

**模式 A — 基金/股票（原有功能）：**

```
┌─── 主面板 (Main Panel) ────────────────────────┐
│  ★ 8 个指标卡片 (st.metric)                     │
│  ★ 净值走势对比图 (策略 vs 沪深300)              │
│  ★ 一次性买入 vs 定投 对比表 (单基金)            │
│  ★ 可折叠详细数据 (净值 / 原始数据 / 收益分布)    │
└────────────────────────────────────────────────┘
```

**模式 B — 永久投资组合（支持自定义资产）：**

```
┌─── 侧边栏参数 ─────────────────────────────────┐
│  资产类别: [✓Stock] [✓Bond] [✓Gold] [✓Cash]    │
│            (st.multiselect 自由勾选)            │
│  🔧 自定义 ETF 代码 (st.expander)               │
│    Stock代码: [510880]  Bond代码: [511260]      │
│    Gold代码: [518880]  Cash代码: [511880]       │
│  动量窗口: [60日] [120日] [240日]               │
│  日期范围 · 初始资金 · 强制刷新                   │
│  策略说明（动态动量逻辑 + 静态均分 1/N 对照组）    │
└────────────────────────────────────────────────┘

┌─── 主面板 (Main Panel) ────────────────────────┐
│                                                │
│  ★ 策略对比指标卡 (st.metric，三列并排)          │
│   🔴 动态动量  |  🔵 静态均分  |  ⚡ 差值       │
│   年化收益+回撤  |  年化收益+回撤  |  收益差+回撤改善 │
│   夏普+总收益   |  夏普+总收益   |  夏普差       │
│                                                │
│  ★ 净值走势对比图 (st.line_chart)               │
│   动态动量 vs 静态均分，双曲线归一化              │
│                                                │
│  ★ 🎨 动态权重堆叠面积图 (st.area_chart)        │
│   按月展示所选资产的仓位变化（动态列标签）         │
│   直观看到何时重仓某类资产、何时空仓              │
│                                                │
│  ★ 资产持仓统计                                 │
│   各资产持仓时间占比 + 平均权重                   │
│                                                │
│  ★ 可折叠详细数据 (st.expander)                 │
│   ├─ 指标对比表                                 │
│   ├─ 动态权重表（月度）                          │
│   └─ 原始资产数据                               │
└────────────────────────────────────────────────┘
```

**性能优化：**

- `@st.cache_data(ttl=3600)` — Streamlit 内存缓存，三种缓存函数：`_load_asset_data`、`_load_benchmark`、`_load_permanent_portfolio`
- `force_refresh` — 逐层穿透，同时清除 Streamlit 缓存 + 底层 CSV 缓存
- 代码输入支持半角 `,` 和全角 `，` 逗号分隔
- 权重面积图按月重采样（`resample("MS").first()`），减少渲染数据量

---

## 三、技术栈

| 层级 | 技术 | 版本 | 用途 |
|------|------|------|------|
| 数据源 | AKShare | 1.18.64 | 东方财富基金净值 / A 股日 K 线 |
| 数据处理 | Pandas | 3.0.3 | 数据清洗、对齐、转换 |
| 数值计算 | NumPy | 2.4.6 | 收益率计算、统计指标 |
| 回测引擎 | bt | 1.2.0 | 策略构建、回测执行、净值跟踪 |
| Web 框架 | Streamlit | 1.58.0 | 交互式 Web 界面 |
| 可视化 | Plotly | 6.8.0 | 底层图表渲染 |
| 运行时 | Python | 3.13.5 | 虚拟环境 `.venv/` |

---

## 四、快速启动

```bash
# 1. 进入项目目录
cd e:\Ai_Trading

# 2. 激活虚拟环境 (Unix bash)
. .venv/Scripts/activate

# 3. 安装依赖（首次）
pip install -r requirements.txt

# 4. 启动 Web 应用
streamlit run app.py

# 浏览器访问 http://localhost:8501
```

---

## 五、模块间调用关系

```
app.py (Streamlit UI)
  │
  ├──> data_fetcher.py
  │     ├── _detect_code_type(code)         → 类型检测 (stock/etf/fund)
  │     ├── fetch_asset_data(code)          → 统一自动路由入口
  │     │     ├── fetch_stock_data()        → stock_zh_a_hist (股票)
  │     │     ├── fetch_etf_data()          → fund_etf_fund_info_em (ETF)
  │     │     └── fetch_fund_data()         → fund_open_fund_info_em (基金)
  │     └── fetch_permanent_portfolio_data()
  │           └── fetch_etf_data × 4        → ffill → 统一 DataFrame
  │
  ├──> backtest_engine.py
  │     ├── run_portfolio_backtest(data_dict, capital)
  │     └── compare_strategies(data_dict, capital)
  │
  └──> akshare (沪深300 基准数据)
```

---

## 六、已知限制与后续方向

### 当前限制

1. **策略种类有限** — 仅支持等权再平衡和定投，未涵盖趋势跟踪、动量轮动等
2. **基准单一** — 仅对比沪深 300，未提供中证 500、创业板等选项
3. **无交易成本模型** — 基金/股票均假定零佣金（基金近似合理，股票需补充）
4. **无风险利率取 0** — 夏普比率计算未扣除无风险利率
5. **单机运行** — 数据缓存为本地 CSV，未接入数据库

### 后续可扩展方向

- [x] **永久投资组合数据** — `fetch_permanent_portfolio_data()` 一键获取四类资产
- [x] **永久投资组合回测** — 动态动量策略 vs 静态 25% 均分对比回测
- [ ] **策略库扩展** — 添加更多动量/趋势/风险平价策略变体
- [ ] **多基准对比** — 支持自定义基准指数
- [ ] **数据库持久化** — 使用 SQLite/PostgreSQL 替代 CSV 缓存
- [ ] **参数优化** — 网格搜索 + 可视化参数热力图
- [ ] **报告导出** — 一键生成 PDF/Markdown 回测报告
- [ ] **用户认证** — 登录系统 + 个人回测历史保存
- [ ] **Docker 部署** — 容器化 + 云端部署

---

> **开发日期：** 2026-06-05
> **开发模式：** 对话式逐步构建（数据 → 回测 → 可视化三阶段）
