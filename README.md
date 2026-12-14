# A股量化工具

用 AKShare 免费行情数据做两件事：**选股筛选** 和 **盘中实时信号提醒**。命令行运行，结果输出为终端表格、CSV 和带K线图的 HTML 报告。

> ⚠ 仅供学习研究，不构成投资建议。

## HOT 盘后预测

```bash
python3 main.py hot_predict --refresh       # 盘后更新并生成两组各 5 只的观察名单
python3 main.py hot_predict                 # 使用独立日线缓存，注意核对行情日期
python3 main.py hot_predict --asof 20261211 # 截至指定日期重算
```

结果在 `output/hot_predict/`，按信号日保存预测、回测汇总与逐笔明细。明细的涨幅和净收益使用小数。原有 `hot` 独立运行。

- 以当前沪深 300 和中证 500 主板成分股为样本，排除名称含 ST 或退的股票。要求至少 60 根日线、收盘价至少 3 元、成交额至少 1 亿元。使用前复权日线和当前成分股，存在幸存者偏差，无法完整还原历史股票池。
- 强势榜优化次日收盘较信号日收盘涨超 5% 的比例。盈利榜优化次日开盘买入、再下一交易日收盘卖出、扣除 0.2% 往返成本后的正收益比例。停牌、买入开盘涨幅达 9.8%、卖出收盘跌幅达 9.8% 等不可结算信号不计净胜率，可能低估被套风险。平均净收益为单笔均值。
- 比较逻辑回归、放量波动、短线反转和追涨。逻辑回归使用多周期收益、波动率、量比、收盘位置、跳空、振幅、突破幅度、成交额和相对涨幅。放量波动按波动率与量比的截面百分位之和排序，反转和追涨分别取当日跌幅和涨幅最大的股票。
- 先用早期历史训练，再用 40 个信号日选模型，隔开 2 个交易日后在最近 40 个可结算信号日测试。测试期内固定模型，当前预测沿用选出的规则并用已结算数据重训。变更截止日期会滚动重选。历史测试不能保证未来收益。

## 安装

需要 Python 3.9 及以上（macOS 自带的 python3 即可）。

```bash
cd ~/claude-workspace/stock
python3 -m venv .venv && source .venv/bin/activate
pip3 install -r requirements.txt
```

先用离线模拟数据试一遍（不需要联网）：

```bash
python3 main.py --demo screen -s all --report
python3 main.py --demo monitor --once
```

## 常用命令

| 目的 | 命令 |
|---|---|
| 查看内置策略及参数 | `python3 main.py strategies` |
| 沪深300 今日 MACD 金叉 | `python3 main.py screen -s macd -u hs300` |
| 全市场活跃股近 3 日的均线/MACD 买点，并生成报告 | `python3 main.py screen -s ma_cross,macd -u all -l 3 --report` |
| 三个技术策略同时扫描（看共振数） | `python3 main.py screen -s all -u zz500 -l 2 --report` |
| 卖出信号扫描自选股 | `python3 main.py screen -s all -u watchlist -d sell` |
| 多因子打分 Top 30 | `python3 main.py screen -s multi_factor --top 30 --report` |
| 盘中监控自选股 | `python3 main.py monitor` |
| 临时监控几只股票，30 秒刷新 | `python3 main.py monitor --codes 600519,300750 -i 30` |
| 个股K线 + 指标图 | `python3 main.py chart 600519 000858` |
| 预下载日线缓存 | `python3 main.py update -u hs300` |

**股票池 `-u`**：`hs300`、`zz500`、`zz1000`、`sz50`、`kc50`、`cyb`、`all`（过滤后按成交额取前 N，默认 300）、`watchlist`（自选股）、`index:000905`（任意中证指数代码），或者直接写 `600519,000858`。

结果保存在 `output/` 目录：`screen_*.csv`（Excel 可以直接打开）、`report_*.html`（报告会自动在浏览器打开，加 `--no-open` 可以关掉）、`alerts.log`（提醒记录）。

## 内置策略

| 名称 | 逻辑 | 主要参数 |
|---|---|---|
| `ma_cross` 双均线 | MA5 上穿 MA20 买入（可要求放量），下穿卖出 | fast / slow / volume_confirm |
| `macd` MACD | DIF 上穿 DEA 为金叉、下穿为死叉；可以只认零轴上方的金叉 | fast / slow / signal / above_zero |
| `mean_reversion` 布林带+RSI | 跌破下轨且 RSI<30 之后重新站回下轨时买入；突破上轨且 RSI>70 之后跌回上轨时卖出 | boll_period / boll_std / rsi_low / rsi_high |
| `multi_factor` 多因子 | 全市场快照中取 60 日动量、年初至今涨幅、PE、PB、换手率、市值，先 MAD 去极值、再 z-score 标准化，按权重加总后排名 | factors 的权重与方向、max_pe |

所有参数都在 `config.yaml` 里改。

## 尾盘选股（每天 14:30）

每天输出 10 只候选股。两个模型同时计算、分别保存、分别复盘：

| 模型 | 做法 |
|---|---|
| `pattern` 尾盘回落型（默认主模型） | 当天在股票池里属于小跌（涨幅 20%–60% 分位）、收盘在当天低位（最低的 40%）、换手不在最高的 40%、波动不在最高的 20%，收盘位置越低排名越前。由 2345 条量价规则分段检验后总结而来，是回测里唯一有正收益的模型 |
| `rule` 反转规则 | 当日涨幅、K线实体、偏离20日线、20日涨幅、收盘相对均价、量比、换手、波动率、RSI6 这 9 项，在股票池内越弱越冷清，得分越高 |
| `trend` 趋势回踩 | 均线多头（MA5>MA10>MA20）且站上 60 日线，今天小幅回落（−3%~+0.5%）、收在当天低位。选的是上涨趋势中的回调股，不是下跌股 |
| `ml` 每日训练模型 | 每次运行用最近 120 个交易日重新训练 HistGradientBoosting，输入 20 个量价特征（横截面排名），预测次日收益在池内的排名；训练只用标签已经确定的数据 |

两个模型都会剔除涨跌停股票和成交额最低的 30%。

**趋势/市场状态过滤**（在 `config.yaml` 的 `tail` 下，默认开启）：

- `exclude_downtrend: true` —— 反转规则和短线五只剔除处于下跌趋势（收盘 < MA20 且 MA20 < MA60）的股票，避免一路下跌的飞刀。
- `market_regime: true` + `reversal_regimes: []` —— 按股票池等权指数的市场状态（up 上涨 / flat 震荡 / down 下跌）决定反转规则是否计入。默认 `[]` 即全部关闭：回测显示反转前 10 在三种状态下都没有超额收益，近期样本里还持续跑输。想恢复时把对应状态加进列表即可。

**持有天数与闸门**（`tail.short` 下）：

- `hold_days: 2` —— 建议持有 2 个交易日。回测的【持有天数 × 闸门/门槛】表里，成本每笔只扣一次，持有 2 天的超额最好；复盘表也会多一列“持有 N 日收盘%”。
- `min_p_up_pct`（概率闸门）和 `min_pool_edge`（择时闸门）是**相对**判断：前者要求个股上涨概率排在池内前列，后者要求全池平均上涨概率不低于训练窗口的基准上涨率。**两者默认关闭**——回测显示它们没有预测力，门槛越高收益越差。
- 注意：每笔往返成本按 0.15% 计，尾盘回落型持有 2 天的平均毛收益只有约 +0.13%，扣完成本基本打平，不要把它当成稳赚的信号。

回测时会额外输出一张【反转模型按市场状态分解】表，可以看到反转模型在上涨/震荡/下跌市里的次日表现，用来验证择时的价值。

```bash
python3 main.py tail                # 复盘 + 今日选股（短线精选：尾盘回落型优先排序）
python3 main.py tail -m ml          # 以 ML 模型为主
python3 main.py tail -m pattern     # 以尾盘回落型为主
python3 main.py tail -m trend       # 以趋势回踩为主
python3 main.py tail --backtest     # 各模型的历史回测对比（ML 为滚动训练）
python3 main.py tail --review       # 只看历史复盘
python3 main.py tail -u hs300       # 换股票池
```

在中证500 真实数据上的回测：反转规则和 ML 都只接近股票池平均（ML 略差），**只有尾盘回落型有正收益**。它们都不能可靠预测次日涨跌，请当作观察名单。每天的复盘会积累各模型的真实胜率，可以据此比较。

回测有两处近似：用收盘价代替 14:30 的价格；使用当前的指数成分股，存在幸存者偏差。

建议每个交易日 14:30–14:50 之间运行一次。

## 实时监控

`monitor` 在交易时段（9:30–11:30、13:00–15:00）按设定间隔刷新自选股：

1. **价格提醒**：在 `watchlist` 里给股票加 `above` / `below` / `pct_up` / `pct_down`
2. **策略信号**：把最新价拼成当天的K线，再跑一遍策略，出现金叉/死叉等信号时提醒

提醒会发到终端（买入红色、卖出绿色）和 macOS 系统通知，也可以推送到手机：在 `config.yaml` 的 `monitor.notify.webhook` 中填好 `type`（`wecom` / `dingtalk` / `feishu` / `serverchan`）和 `url`。如果用钉钉机器人，安全设置里的关键词请设成“信号”或“提醒”。

同一只股票、同一个信号，一天内只提醒一次（重启后也不会重复）。盘中信号基于还没收盘的K线，收盘前可能消失。

## 目录结构

```
main.py              命令行入口
config.yaml          全部配置（股票池过滤、策略参数、自选股、通知）
quant/
  data.py            AKShare 数据获取 + 本地缓存；MockProvider 离线模拟数据
  indicators.py      MA / EMA / MACD / RSI / 布林带 / ATR
  strategies/        策略（technical.py 技术面，multi_factor.py 多因子）
  screener.py        选股扫描
  monitor.py         实时监控
  notifier.py        通知通道
  report.py          HTML 图表报告（Plotly，红涨绿跌）
  tail.py            尾盘选股：打分、回测、复盘
scripts/
  install_schedule.sh  macOS 定时任务安装（launchd）
tests/               单元测试：python -m pytest -q
```

## 自己写策略

在 `quant/strategies/technical.py` 中继承 `Strategy`，实现 `compute(df)`，输出 `signal` 列（1 买 / -1 卖 / 0）和 `reason` 列，然后在 `strategies/__init__.py` 的 `TECHNICAL` 里注册。`screen`、`monitor`、`chart` 都能直接用上。

```python
class MyStrategy(Strategy):
    name, label = "my", "放量突破20日新高"
    def compute(self, df):
        hh = df["high"].rolling(20).max().shift()
        up = (df["close"] > hh) & (df["volume"] > 2 * df["volume"].rolling(20).mean())
        df["signal"] = up.astype(int)
        df["reason"] = up.map({True: "放量创20日新高", False: ""})
        return df
```

## 风险股过滤

- ST、*ST、退市整理股一律剔除。
- 股价低于 2 元的剔除（接近 1 元面值退市线），可在 `config.yaml` 的 `tail.min_price` 调整。
- 公告里出现立案、问询、风险警示、退市等字样的股票，在综合精选里剔除。
- 创业板、北交所、港股、B 股不在股票池里。

## 扩展数据：情绪、资金、分时、竞价、消息

`tail` 跑完三个模型后，会自动做第 3 步“综合评估”。加 `--fast` 可以跳过。

| 类别 | 用到的数据 | 来源（自动切换） |
|---|---|---|
| 尾盘量价 | 14:30 后涨跌、尾盘成交占比、是否站稳分时均价线、量价相关性、急拉/跳水形态 | 1 分钟K线：东方财富 → 新浪 |
| 量价形态 | 放量上涨 / 放量下跌 / 缩量整理（涨跌幅 × 量比） | 日线 |
| 大单 | 单笔 ≥20 万元的主动买入/卖出占比、大单净额 | 逐笔成交：东方财富 → 腾讯 |
| 活跃度 | 量比、换手、成交额/5日均、60 日高低位置 | 日线 |
| 资金 | 主力（超大单+大单）净流入、净占比、超大单+主力共振 | 东方财富 |
| 融资融券 | 融资余额、融券余量环比变化（T+1 数据，多头加杠杆/看空增加） | 上交所 / 深交所 |
| 龙虎榜 | 机构/游资/北向净额、龙虎榜净买额、买一是否一家独大、机构游资是否共振、量化席位 | 东方财富 → 新浪（新浪无席位明细） |
| 市场情绪 | 涨停/跌停/炸板家数、封板率、连板高度、晋级率、昨日涨停今日溢价 | 东方财富涨停池；拿不到时用全市场快照估算 |
| 指数与期货 | 中证500 尾盘涨跌、IF/IC/IM 升贴水、行业板块强弱 | 新浪 / 东方财富 |
| 资金面 | Shibor 隔夜/1周、回购定盘利率 FR001/FR007（资金面松紧） | 东方财富 |
| 消息事件 | 当日风险公告（立案、问询、减持等）、业绩预亏、30 日内解禁、近期减持、近期回购（利好加分） | 东方财富 |
| 次日竞价 | 高开/低开、竞价额占昨日成交额、昨日炸板股弱转强、跌停股是否继续被砸 | `python3 main.py auction` |

- **综合精选**：三个模型的候选股合并后，按上面的信号加减分。有风险公告、业绩预亏、减持，或放量尾盘跳水的股票会被剔除。
- **情绪温度**：情绪为“冰点/低迷”时，程序会提示观望。
- **权重未经检验**：加减分的权重目前是经验值。根据本项目对日线的检验，“尾盘急拉、收在高位”的股票次日反而偏弱，所以尾盘急拉算扣分项。
- **数据归档**：所有原始数据每天存到 `data/archive/日期/`，积累几周后可以检验哪些信号真的有效，再调整权重。

### 因子命中率复盘

积累几周归档后，用 `factors` 命令检验每个经验因子的方向是否真的成立——比较“命中该信号”的候选股与“未命中”的候选股在次日的平均表现，差值方向与打分方向一致才算被验证：

```bash
python3 main.py factors              # 复盘全部归档日的因子命中率
python3 main.py factors --days 30    # 只看最近 30 个归档日
python3 main.py factors --min-n 5    # 判定有效的最小命中数（默认 3）
```

输出是一张表：每个因子（尾盘急拉、缩量整理、融资余额增超5%、主力净流入、龙虎榜净买、量化席位、回购……）的命中数、覆盖天数、命中组与未命中组的次日收盘均值、差值、以及“方向一致 / 相反”。结果也存到 `output/factor_review_*.csv`。

**局限**：样本只来自每天进入综合评估的候选股（数量少、已被模型过滤，存在选择偏差）；以选股日收盘价为基准算次日收益；因子之间不独立。所以这是校准权重的参考，不是严格的多因子回归。
- **数据源限制**：东方财富不可用时，资金流、涨停池、龙虎榜席位、公告事件会缺失，程序会在“数据来源”一行里注明。

## 数据源

日线按 `config.yaml` 中 `data.sources` 的顺序依次尝试：东方财富 → 腾讯 → 新浪。前一个失败时自动换下一个，各源的数据都统一成相同的口径。

`python3 main.py check` 可以测试哪个数据源能用。

## 常见问题

- **下载慢或报错**：东方财富接口有频率限制，可以把 `data.max_workers` 调到 2。日线收盘后只下载一次，之后读 `data/cache`。
- **`universe=all` 扫描慢**：第一次需要下载约 300 只股票的日线，之后走缓存。
- **AKShare 接口变了**：`pip install -U akshare` 升级。


python3 main.py tail                # 尾盘运行，出“短线五只”
python3 main.py tail --all-models   # 同时显示各单模型的名单作参考
python3 main.py tail --backtest     # 看上面这些回测数字

