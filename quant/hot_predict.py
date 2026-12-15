"""盘后双目标预测。仅用信号日及以前的特征，按交易日隔离训练、验证和测试。"""
from html import escape
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .data import make_provider
from .timeutil import last_close_time

FEATURES = ["r1", "r3", "r5", "r20", "volatility", "volume_ratio", "position",
            "gap", "range", "breakout", "liquidity", "relative"]
TARGETS = {"强势": "next_return", "盈利": "marked_net"}
COST = 0.002
SKIP_OPEN = 0.098


def load_bars(cfg, refresh, cutoff):
    root = Path(cfg["data"]["cache_dir"])
    cache = root.parent / "predict_cache"
    if refresh:
        table = make_provider(cfg).stock_list()
    else:
        table = pd.read_csv(root / "stock_list.csv", dtype=str)
    pool = table.drop_duplicates("code").set_index("code").name
    # 沪深主板全部股票。创业板、科创板、北交所以代码排除。
    pool = pool[pool.index.str.startswith(("00", "60")) & ~pool.str.contains("ST|退", na=False)]
    if refresh:
        data = dict(cfg["data"], cache_dir=str(cache), adjust="qfq")
        provider = make_provider(dict(cfg, data=data))

        def progress(done, total):
            if done == total or done % 100 == 0:
                print(f"  日线 {done}/{total}", flush=True)

        provider.daily_batch(pool.index, max_workers=data["max_workers"], progress=progress)
    frames = []
    for code, name in pool.items():
        path = cache / "daily" / f"{code}_qfq.csv"
        if path.exists():
            bars = pd.read_csv(path, parse_dates=["date"])
            frames.append(bars[bars.date <= cutoff].assign(code=code, name=name))
    if not frames:
        raise SystemExit("无日线，请先运行 hot_predict --refresh")
    bars = pd.concat(frames, ignore_index=True).drop_duplicates(["code", "date"])
    counts = bars.groupby("date").size()
    if counts.empty or counts.iloc[-1] < len(pool) * .9:
        raise SystemExit("末日行情覆盖不足 90%，请检查日期或使用 --refresh 更新后重试")
    print(f"末日行情 {counts.index[-1]:%Y-%m-%d}，覆盖 {counts.iloc[-1]}/{len(pool)}")
    return bars


def panel(bars):
    df = bars.sort_values(["code", "date"]).reset_index(drop=True)
    dates = pd.DatetimeIndex(sorted(df.date.unique()))
    df["day"] = dates.get_indexer(df.date)
    g = df.groupby("code")
    c = df.close
    prev = g.close.shift()
    for n in (1, 3, 5, 20):
        df[f"r{n}"] = c / g.close.shift(n) - 1
    df["volatility"] = g.r1.transform(lambda x: x.rolling(20).std())
    df["volume_ratio"] = df.volume / g.volume.transform(lambda x: x.shift().rolling(20).mean())
    df["position"] = ((c - df.low) / (df.high - df.low)).fillna(.5)
    df["gap"] = df.open / prev - 1
    df["range"] = (df.high - df.low) / prev
    df["breakout"] = c / g.high.transform(lambda x: x.shift().rolling(20).max()) - 1
    df["liquidity"] = np.log(df.amount.clip(lower=1))
    df["relative"] = df.r1 - df.groupby("day").r1.transform("median")

    # 停牌不能跳到复牌日成交。开盘近涨停、卖出日收于近跌停时不假设成交。
    entry = g.open.shift(-1)
    following = g.day.shift(-1).eq(df.day + 1) & g.volume.shift(-1).gt(0)
    df["next_return"] = (g.close.shift(-1) / c - 1).where(following)
    df["next_high"] = (g.high.shift(-1) / c - 1).where(following)
    df["entered"] = following & entry.gt(0) & entry.lt(c * (1 + SKIP_OPEN))
    marked = df.entered & g.day.shift(-2).eq(df.day + 2) & g.volume.shift(-2).gt(0)
    df["marked_net"] = (g.close.shift(-2) / entry - 1 - COST).where(marked)
    df["locked"] = marked & g.r1.shift(-2).le(-.098)
    df["net"] = df.marked_net.mask(df.locked)
    # 涨跌停附近的股票次日往往无法按信号价成交，和尾盘模型使用同一条界限。
    eligible = ((c >= 3) & (df.amount >= 1e8) & (df.volume > 0) & (g.cumcount() >= 59)
                & df.r1.abs().lt(.095))
    return df[eligible & np.isfinite(df[FEATURES]).all(axis=1)].copy(), dates


def scores(train, sample, target):
    key = TARGETS[target]
    data = train.dropna(subset=[key])
    y = data[key] > (.05 if key == "next_return" else 0)
    if y.nunique() < 2:
        raise SystemExit("训练样本缺少正例或负例")
    model = make_pipeline(StandardScaler(), LogisticRegression(C=.1, max_iter=300))
    model.fit(data[FEATURES], y)
    result = pd.DataFrame(index=sample.index)
    result["逻辑回归"] = model.decision_function(sample[FEATURES])
    ranks = sample.groupby("day")[["r1", "volatility", "volume_ratio"]].rank(pct=True)
    result["放量波动"] = ranks.volatility + ranks.volume_ratio
    result["短线反转"] = -sample.r1
    result["追涨"] = sample.r1
    return result


def picks(sample, score, count=5):
    ordered = sample.assign(score=score).sort_values(
        ["day", "score", "code"], ascending=[True, False, True])
    top = ordered.groupby("day").head(count).copy()
    top["排名"] = top.groupby("day").cumcount() + 1
    return top


def metrics(rows):
    r, net = rows.next_return.dropna(), rows.marked_net.dropna()
    return {"信号数": len(rows), "次日有效": len(r), "次日上涨%": 100 * (r > 0).mean(),
            "次日均涨幅%": 100 * r.mean(), "盘中达3%占比": 100 * rows.next_high.dropna().ge(.03).mean(),
            "涨超5%占比": 100 * (r > .05).mean(), "可估值": len(net),
            "收盘近跌停": rows.locked.sum(), "买后缺估值": (rows.entered & rows.marked_net.isna()).sum(),
            "净胜率%": 100 * (net > 0).mean(), "平均净收益%": 100 * net.mean()}


def continuation(df, start, stop):
    """只对信号日上涨股预测次日收盘涨幅。训练标签最晚截至 start 前一天。"""
    up = df.r1.gt(0)
    train = df[up & df.day.lt(start - 1)].dropna(subset=["next_return"])
    sample = df[up & df.day.between(start, stop)]
    if train.empty or sample.empty:
        return picks(sample.iloc[:0], np.nan)
    model = HistGradientBoostingRegressor(max_iter=60, max_leaf_nodes=10,
                                         min_samples_leaf=150, early_stopping=False, random_state=42)
    model.fit(train[FEATURES], train.next_return)
    return picks(sample, model.predict(sample[FEATURES]))


def compare_strength(df, dates):
    """固定规则回放。留出最后一天的行情，单列上一信号日的次日表现。"""
    end = len(dates) - 1
    records, trades = [], []
    for label, start, stop in [("前段", end-122, end-63), ("近段", end-62, end-3),
                               ("昨日回放", end-1, end-1)]:
        sample = df[df.day.between(start, stop)]
        ranks = sample.groupby("day")[["volatility", "volume_ratio", "r1"]].rank(pct=True)
        vol = ranks.volatility + ranks.volume_ratio
        rising = sample[(sample.r1 > 0) & (sample.volume_ratio > 1) & (sample.position >= .5)]
        score = (vol + ranks.r1 + sample.position) / 4
        for name, part in [("原放量波动", picks(sample, vol)),
                           ("上涨放量", picks(rising, score.loc[rising.index])),
                           ("上涨股回归", continuation(df, start, stop))]:
            stats = metrics(part)
            if label == "昨日回放":
                for key in ("可估值", "收盘近跌停", "买后缺估值", "净胜率%", "平均净收益%"):
                    stats[key] = np.nan
            records.append(dict(阶段=label, 起始=dates[start], 结束=dates[stop], 模型=name, **stats))
            trades.append(part.assign(阶段=label, 模型=name))
    return pd.DataFrame(records), pd.concat(trades)


def prefer(stats):
    """按能带走的收益选择。涨超 5% 的次数只在收益打平时作参考。"""
    def num(key):
        value = stats[key]
        return value if np.isfinite(value) else -1e9
    return (num("平均净收益%"), num("净胜率%"), num("涨超5%占比"))


def evaluate(df, dates):
    end = len(dates) - 1
    test_start = end - 41
    valid_start = test_start - 42
    if valid_start - df.day.min() < 62 or df.empty:
        raise SystemExit("历史不足，请补充至少 205 个交易日")
    train = df[df.day < valid_start - 2]
    valid = df[df.day.between(valid_start, test_start - 3)]
    fit = df[df.day < test_start - 2]
    test = df[df.day.between(test_start, end - 2)]
    live = df[df.day == end]
    if any(len(part.groupby("day")) != size for part, size in [(valid, 40), (test, 40), (live, 1)]):
        raise SystemExit("评估期存在缺失交易日或无可选股票")
    report, details, forecasts = [], [], []
    for target in ("强势", "盈利"):
        candidates = scores(train, valid, target)
        results = {name: metrics(picks(valid, candidates[name])) for name in candidates}
        winner = max(results, key=lambda k: prefer(results[k]))
        for name, stats in results.items():
            report.append(dict(阶段="验证", 目标=target, 模型=name, **stats))
        ranked = scores(fit, test, target)
        for name in candidates:
            rows = picks(test, ranked[name])
            if name == winner:
                details.append(rows.assign(目标=target, 模型=name))
            report.append(dict(阶段="测试", 目标=target, 模型=name, **metrics(rows)))
        # 当前预测用已完整结算的历史重新拟合，目标与选模规则保持不变。
        current = scores(df[df.day <= end - 2], live, target)
        forecasts.append(picks(live, current[winner]).assign(目标=target, 模型=winner))
    baseline = picks(test, test.r1)
    details.append(baseline.assign(目标="基准", 模型="追涨"))
    report.append(dict(阶段="测试", 目标="基准", 模型="追涨", **metrics(baseline)))
    report.append(dict(阶段="测试", 目标="基准", 模型="全部候选", **metrics(test)))
    return pd.DataFrame(report), pd.concat(details), pd.concat(forecasts)


def chosen_book(report):
    valid = report[report.阶段 == "验证"]
    picked = report[(report.阶段 == "测试") & report.目标.isin(["强势", "盈利"])]

    def key(row):
        hit = valid[(valid.目标 == row.目标) & (valid.模型 == row.模型)].iloc[0]
        return hit["平均净收益%"], hit["净胜率%"]

    return max((row for _, row in picked.iterrows()), key=key)


def observation_list(report, forecasts):
    """先用验证期选定规则，测试期只允许否决。"""
    book = chosen_book(report)
    checks = report[(report.目标 == book.目标) & (report.模型 == book.模型)]
    if (not checks["平均净收益%"].gt(0).all() or checks["买后缺估值"].gt(0).any()):
        return forecasts.iloc[:0].copy()
    return forecasts[(forecasts.目标 == book.目标) & (forecasts.模型 == book.模型)].sort_values("排名")


def write_page(path, names, report, bars, dates, comparison, intraday=None):
    from .data import market_prefix
    from .swing_report import spark

    book = chosen_book(report)
    base = report[(report.阶段 == "测试") & (report.目标 == "基准") & (report.模型 == "全部候选")].iloc[0]
    day = dates[-1]
    link = f'<p><a href="{intraday.name}">盘中观察与五日冲高回放</a></p>' if intraday else ""
    rows = []
    for _, row in names.iterrows():
        url = f"https://quote.eastmoney.com/{market_prefix(row.code)}{row.code}.html"
        hist = bars[(bars.code == row.code) & (bars.date <= day)].sort_values("date").close.tail(20)
        color = "up" if row.r1 > 0 else "down"
        rows.append(
            f"<tr><td>{int(row.排名):02d}</td><td><strong><a href=\"{url}\" target=\"_blank\" "
            f"rel=\"noopener noreferrer\">{escape(row['name'])}</a></strong><small>{row.code}</small></td>"
            f"<td>{row.close:.2f}</td><td class=\"{color}\">{row.r1:+.2%}</td>"
            f"<td>{spark(list(hist))}</td></tr>")
    def table_rows(stage):
        lines = []
        for _, row in report[report.阶段 == stage].iterrows():
            if row.目标 == "基准":
                continue
            mark = " ✓" if row.目标 == book.目标 and row.模型 == book.模型 else ""
            lines.append(
                f"<tr><td>{row.目标}{mark}</td><td>{row.模型}</td><td>{row['涨超5%占比']:.1f}%</td>"
                f"<td>{row['净胜率%']:.1f}%</td><td>{row['平均净收益%']:+.2f}%</td>"
                f"<td>{row['收盘近跌停']:.0f}</td></tr>")
        return lines

    compare = table_rows("验证")
    held = table_rows("测试")
    if names.empty:
        watch = "<aside>空仓观察。验证期和测试期均须扣费后均值为正，且无买入后缺失估值的记录。本次未通过。</aside>"
    else:
        watch = ("<table><thead><tr><th>排名</th><th>股票</th><th>收盘 / 元</th><th>当日涨幅</th>"
                 "<th>近 20 日走势</th></tr></thead><tbody>" + "".join(rows) + "</tbody></table>")
    view = comparison[["阶段", "起始", "结束", "模型", "信号数", "次日上涨%", "次日均涨幅%",
                       "盘中达3%占比", "平均净收益%"]]
    strength = view.to_html(index=False, border=0, na_rep="待结算", float_format=lambda x: f"{x:.2f}%")
    path.write_text(f"""<!doctype html><html lang="zh-CN"><head><meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>HOT · {day:%Y-%m-%d}</title>
<style>
body{{margin:0 auto;padding:32px 5%;max-width:1120px;color:#192929;font:15px/1.65 system-ui,sans-serif;font-variant-numeric:tabular-nums}}
h1{{font-size:26px;margin:18px 0 6px}}p{{margin:6px 0 16px;color:#536064}}table{{width:100%;border-collapse:collapse}}
th,td{{text-align:right;padding:10px 8px;border-bottom:1px solid #dce5e3}}th{{font-size:13px;background:#edf5f3;color:#405d58}}
td:first-child,th:first-child,td:nth-child(2),th:nth-child(2),td:nth-child(6),th:nth-child(6),td:nth-child(7),th:nth-child(7),td:nth-child(8),th:nth-child(8){{text-align:left}}a{{color:#175ba5}}
.up{{color:#ba3039}}.down{{color:#097653}}section{{overflow:auto;white-space:nowrap}}aside{{border-left:3px solid #c48120;padding:6px 15px;background:#fff9ee}}
footer{{font-size:13px;color:#526064;border-top:1px solid #ccd7d6;padding-top:14px}}
</style></head><body>
<h1>{day:%Y 年 %m 月 %d 日}收盘 · 次日观察</h1>
{link}
{watch}
<h2>强势延续能否改善前五名表现？</h2>
<p>按信号日分组，每日最多 5 只。次日涨幅与盘中最高涨幅均以信号日收盘为基准。盘中触及 3% 不代表能赚 3%。
净收益按次日开盘模拟买入、再下一交易日收盘估值，扣往返成本 0.2%。昨日回放是事后重算。</p>
<section>{strength}</section>
<p>原放量波动只看波动率和量比。上涨放量要求股价上涨、量比大于 1、收在日内区间上半部。
上涨股回归用每段开始前已知的数据预测次日涨幅。两项新规则仅供研究，未参与下方选模。</p>
<h2>验证期四个规则</h2>
<p>打勾的一行是验证期选出的规则。近跌停列统计卖出日收盘跌幅达到 9.8% 的笔数。</p>
<table><thead><tr><th>目标</th><th>模型</th><th>涨超 5%</th><th>净胜率</th><th>平均净收益</th><th>近跌停</th></tr></thead>
<tbody>{''.join(compare)}</tbody></table>
<h2>测试期四个规则</h2>
<p>测试期只用于否决名单。同期全部候选净胜率 {base['净胜率%']:.1f}%，平均净收益 {base['平均净收益%']:+.2f}%。</p>
<table><thead><tr><th>目标</th><th>模型</th><th>涨超 5%</th><th>净胜率</th><th>平均净收益</th><th>近跌停</th></tr></thead>
<tbody>{''.join(held)}</tbody></table>
<footer>前复权日线。股票池为全部沪深主板，不限于沪深 300 和中证 500。信号日涨跌幅达到 9.5% 的股票不进入样本。使用当前股票列表，已退市股票不在池内。
买入日开盘涨幅达到 9.8% 或缺少估值的记录不计收益。卖出日近跌停仍按收盘计入，实际可能无法卖出。单笔均值不代表账户收益。仅供研究。</footer></body></html>""",
                       encoding="utf-8")


def run(args, cfg):
    cutoff = pd.Timestamp(last_close_time().date())
    if args.asof:
        cutoff = min(cutoff, pd.Timestamp(args.asof))
    bars = load_bars(cfg, args.refresh, cutoff)
    df, dates = panel(bars)
    report, details, forecasts = evaluate(df, dates)
    forecasts = observation_list(report, forecasts)
    comparison, replay = compare_strength(df, dates)
    out = Path(cfg["output_dir"]) / "hot_predict"
    out.mkdir(parents=True, exist_ok=True)
    cols = ["date", "目标", "模型", "排名", "code", "name", "close", "r1", "volume_ratio"]
    labels = dict(date="信号日", code="代码", name="名称", close="收盘价", r1="当日涨幅",
                  volume_ratio="量比20", next_return="次日涨幅", next_high="次日最高涨幅",
                  marked_net="净收益", locked="收盘近跌停", entered="模拟买入")
    forecast = forecasts[cols].rename(columns=labels)
    marks = ["next_return", "next_high", "entered", "locked", "marked_net"]
    trades = details[cols + marks].rename(columns=labels)
    record = replay[["阶段"] + [c for c in cols if c != "目标"] + marks].rename(columns=labels)
    for name, table in [("回测", report), ("明细", trades), ("预测", forecast),
                        ("强势对比", comparison), ("强势明细", record)]:
        table.to_csv(out / f"{name}_{dates[-1]:%Y%m%d}.csv", index=False, encoding="utf-8-sig")
    page = out / f"次日上涨预测_{(dates[-1] + pd.offsets.BDay(1)):%Y%m%d}.html"
    from .intraday import MIN_HISTORY
    from .intraday_report import publish
    intraday = None
    if len(dates) - df.day.min() >= MIN_HISTORY:
        intraday = publish(out, bars, df, dates, page, news=getattr(args, "news", False),
                           model=cfg.get("news", {}).get("model", "qwen3.5:latest"),
                           use_qlib=getattr(args, "qlib", False))
    else:
        print("历史长度仅支持原收盘模型，已跳过五日盘中回放。")
    write_page(page, forecasts, report, bars, dates, comparison, intraday)
    book = chosen_book(report)
    valid = report[(report.阶段 == "验证") & (report.目标 == book.目标) & (report.模型 == book.模型)].iloc[0]
    print(f"选中 {book.目标} / {book.模型}，验证期平均净收益 {valid['平均净收益%']:+.2f}%，"
          f"净胜率 {valid['净胜率%']:.1f}%")
    print(f"测试信号日 {details.date.min():%Y-%m-%d} 至 {details.date.max():%Y-%m-%d}，"
          f"平均净收益 {book['平均净收益%']:+.2f}%，往返成本 {COST:.2%}，近跌停按收盘估值。")
    print("空仓观察，未通过两段检查。" if forecast.empty else forecast.round(4).to_string(index=False))
    print(page)

