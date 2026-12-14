"""盘后双目标预测。仅用信号日及以前的特征，按交易日隔离训练、验证和测试。"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .data import make_provider
from .timeutil import last_close_time

FEATURES = ["r1", "r3", "r5", "r20", "volatility", "volume_ratio", "position",
            "gap", "range", "breakout", "liquidity", "relative"]
TARGETS = {"强势": "next_return", "盈利": "net"}
COST = 0.002


def load_bars(cfg, refresh, cutoff):
    root = Path(cfg["data"]["cache_dir"])
    cache = root.parent / "predict_cache"
    indices = ["000300", "000905"]
    if refresh:
        source = make_provider(cfg)
        tables = [source.index_constituents(i) for i in indices]
    else:
        tables = [pd.read_csv(root / f"index_{i}.csv", dtype=str) for i in indices]
    pool = pd.concat(tables).drop_duplicates("code").set_index("code").name
    pool = pool[pool.index.str.startswith(("00", "60")) & ~pool.str.contains("ST|退")]
    if refresh:
        data = dict(cfg["data"], cache_dir=str(cache), adjust="qfq")
        provider = make_provider(dict(cfg, data=data))
        provider.daily_batch(pool.index, max_workers=data["max_workers"])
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
    tradable = (following & g.day.shift(-2).eq(df.day + 2) & g.volume.shift(-2).gt(0)
                & entry.gt(0) & entry.lt(c * 1.098) & g.r1.shift(-2).gt(-.098))
    df["net"] = (g.close.shift(-2) / entry - 1 - COST).where(tradable)
    eligible = (c >= 3) & (df.amount >= 1e8) & (df.volume > 0) & (g.cumcount() >= 59)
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


def picks(sample, score):
    ordered = sample.assign(score=score).sort_values(
        ["day", "score", "code"], ascending=[True, False, True])
    top = ordered.groupby("day").head(5).copy()
    top["排名"] = top.groupby("day").cumcount() + 1
    return top


def metrics(rows):
    r, net = rows.next_return.dropna(), rows.net.dropna()
    return {"信号数": len(rows), "次日有效": len(r), "次日上涨%": 100 * (r > 0).mean(),
            "涨超5%占比": 100 * (r > .05).mean(), "可结算": len(net),
            "净胜率%": 100 * (net > 0).mean(), "平均净收益%": 100 * net.mean()}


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
    for target, metric in [("强势", "涨超5%占比"), ("盈利", "净胜率%")]:
        candidates = scores(train, valid, target)
        results = {name: metrics(picks(valid, candidates[name])) for name in candidates}
        winner = max(results, key=lambda k: results[k][metric])
        for name, stats in results.items():
            report.append(dict(阶段="验证", 目标=target, 模型=name, **stats))
        ranked = scores(fit, test, target)
        rows = picks(test, ranked[winner]).assign(目标=target, 模型=winner)
        details.append(rows)
        report.append(dict(阶段="测试", 目标=target, 模型=winner, **metrics(rows)))
        # 当前预测用已完整结算的历史重新拟合，目标与选模规则保持不变。
        current = scores(df[df.day <= end - 2], live, target)
        forecasts.append(picks(live, current[winner]).assign(目标=target, 模型=winner))
    baseline = picks(test, test.r1)
    details.append(baseline.assign(目标="基准", 模型="追涨"))
    report.append(dict(阶段="测试", 目标="基准", 模型="追涨", **metrics(baseline)))
    report.append(dict(阶段="测试", 目标="基准", 模型="全部候选", **metrics(test)))
    return pd.DataFrame(report), pd.concat(details), pd.concat(forecasts)


def run(args, cfg):
    cutoff = pd.Timestamp(last_close_time().date())
    if args.asof:
        cutoff = min(cutoff, pd.Timestamp(args.asof))
    df, dates = panel(load_bars(cfg, args.refresh, cutoff))
    report, details, forecasts = evaluate(df, dates)
    out = Path(cfg["output_dir"]) / "hot_predict"
    out.mkdir(parents=True, exist_ok=True)
    cols = ["date", "目标", "模型", "排名", "code", "name", "close", "r1", "volume_ratio"]
    labels = dict(date="信号日", code="代码", name="名称", close="收盘价", r1="当日涨幅",
                  volume_ratio="量比20", next_return="次日涨幅", net="净收益")
    forecast = forecasts[cols].rename(columns=labels)
    trades = details[cols + ["next_return", "net"]].rename(columns=labels)
    for name, table in [("回测", report), ("明细", trades), ("预测", forecast)]:
        table.to_csv(out / f"{name}_{dates[-1]:%Y%m%d}.csv", index=False, encoding="utf-8-sig")
    print(f"测试信号日 {details.date.min():%Y-%m-%d} 至 {details.date.max():%Y-%m-%d}，"
          f"往返成本 {COST:.2%}，未能结算的信号不计入净胜率")
    print(report.round(2).to_string(index=False))
    print(forecast.round(4).to_string(index=False))
    print(f"结果保存在 {out}，历史回测仅供研究。")

