"""14:30 信号，14:45 模拟成交，下一交易日退出。"""
import json
from concurrent.futures import ThreadPoolExecutor
from html import escape
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .data import market_prefix
from .hot_predict import COST, FEATURES
from .tail import pullback_score
from .timeutil import now_cn

URL = "https://quotes.sina.cn/cn/api/jsonp_v2.php/=/CN_MarketDataService.getKLineData"
EXITS = ["09:45", "10:30", "14:30"]
FACTORS = FEATURES + ["pullback", "vwap_gap", "last30", "afternoon", "breadth"]


def universe(root):
    stocks = pd.concat([pd.read_csv(root / f"index_{i}.csv", dtype=str)
                        for i in ("000300", "000905")]).drop_duplicates("code")
    return stocks[stocks.code.str.startswith(("00", "60")) &
                  ~stocks.name.str.contains("ST|退")].set_index("code").name


def refresh(pool, folder, workers):
    folder.mkdir(exist_ok=True, parents=True)

    def download(code):
        params = dict(symbol=market_prefix(code) + code, scale=15, ma="no", datalen=1970)
        for _ in range(2):
            try:
                res = requests.get(URL, params=params, timeout=10)
                res.raise_for_status()
                raw = json.loads(res.text.split("=(", 1)[1].split(");")[0])
                df = pd.DataFrame(raw)[["day", "open", "high", "low", "close", "volume"]]
                df["day"] = pd.to_datetime(df.day)
                if len(df) < 16:
                    continue
                path = folder / f"{code}.csv"
                tmp = path.with_suffix(".tmp")
                df.to_csv(tmp, index=False)
                tmp.replace(path)
                return True
            except (ValueError, IndexError, KeyError, requests.RequestException):
                continue
        return False

    with ThreadPoolExecutor(max_workers=workers) as executor:
        print("分钟行情更新成功", sum(executor.map(download, pool.index)), "/", len(pool))


def panel(bars, swing=False):
    x = bars.drop_duplicates(["code", "day"]).sort_values(["code", "day"]).copy()
    x["date"] = x.day.dt.normalize()
    x["time"] = x.day.dt.strftime("%H:%M")
    dates = pd.DatetimeIndex(sorted(x.date.unique()))
    keys = ["code", "date"]
    times = [f"{m // 60:02d}:{m % 60:02d}" for start in (570, 780)
             for m in range(start + 15, start + 121, 15)]
    early = x[x.time.isin(times[:14])].copy()
    early["cash"] = early.close * early.volume
    daily = early.groupby(keys).agg(
        open=("open", "first"), high=("high", "max"), low=("low", "min"),
        volume=("volume", "sum"), amount=("cash", "sum"), count=("time", "size"))
    prices = x.pivot(index=keys, columns="time", values="close").reindex(columns=times)
    vols = x.pivot(index=keys, columns="time", values="volume").reindex(columns=times)
    d = daily.join(prices.where(vols > 0), how="outer").sort_index().reset_index()
    d["idx"] = dates.get_indexer(d.date)
    g = d.groupby("code")
    c = d["14:30"]
    prev = g["15:00"].shift()
    for n in (1, 3, 5, 20):
        d[f"r{n}"] = c / g["15:00"].shift(n) - 1
    d["volatility"] = g.r1.transform(lambda a: a.rolling(20).std())
    d["volume_ratio"] = d.volume / g.volume.transform(lambda a: a.shift().rolling(20).mean())
    d["position"] = (c - d.low) / (d.high - d.low)
    d["gap"] = d.open / prev - 1
    d["range"] = (d.high - d.low) / prev
    d["breakout"] = c / g.high.transform(lambda a: a.shift().rolling(20).max()) - 1
    d["liquidity"] = np.log(d.amount.clip(lower=1))
    d["pullback"] = pullback_score(d.position)
    d["vwap_gap"] = c * d.volume / d.amount - 1
    d["last30"] = c / d["14:00"] - 1
    d["afternoon"] = c / d["11:30"] - 1
    valid = d["count"].eq(14) & g.idx.shift().eq(d.idx - 1) & c.notna()
    r = d.r1.where(valid)
    d["relative"] = r - r.groupby(d.date).transform("median")
    d["breadth"] = r.gt(0).astype(float).where(r.notna()).groupby(d.date).transform("mean")
    # 仅标签使用信号后价格，停牌或涨跌停无法成交的样本保留空值。
    entry = d["14:45"]
    filled = entry.lt(prev * 1.098) & entry.gt(0) & g.idx.shift(-1).eq(d.idx + 1)
    for time in EXITS:
        sell = g[time].shift(-1)
        d["net" + time] = (sell / entry - 1 - COST).where(filled & sell.gt(.902 * d["15:00"]))
    keep = valid & c.ge(3) & d.amount.ge(1e8) & d.r1.abs().lt(.095)
    if swing:
        from .swing import add_returns
        add_returns(d, prev, times)
    return d[keep & np.isfinite(d[FACTORS]).all(axis=1)].copy(), dates


def fit(train, time):
    target = "net" + time
    sample = train.dropna(subset=[target])
    y = sample[target].gt(0)
    if y.nunique() < 2:
        raise SystemExit("可结算样本不足，无法训练")
    model = make_pipeline(StandardScaler(), LogisticRegression(C=.1, max_iter=300))
    return model.fit(sample[FACTORS], y)


def select(model, rows):
    score = model.predict_proba(rows[FACTORS])[:, 1]
    ranked = rows.assign(score=score).sort_values(["date", "score", "code"],
                                                   ascending=[True, False, True])
    return ranked[ranked.breadth >= .25].groupby("date").head(5).copy()


def stats(rows, time):
    net = rows["net" + time].dropna()
    return dict(卖点=time, 信号=len(rows), 结算=len(net), 胜率=net.gt(0).mean(),
                平均净收益=net.mean(), 最差单笔=net.min())


def quality(row):
    """先要平均净收益为正，再比胜率。胜率更高但期望为负的卖点不采用。"""
    return (row["平均净收益"] > 0, row["胜率"], row["平均净收益"], row["最差单笔"])


def evaluate(d, dates):
    end = len(dates) - 1
    if end < 100 or d.empty or d.idx.max() != end:
        raise SystemExit("请检查分钟行情，至少需要 101 个交易日及末日有效候选")
    train = d[d.idx < end - 42]
    valid = d[d.idx.between(end - 41, end - 22)]
    test = d[d.idx.between(end - 20, end - 1)]
    if valid.date.nunique() != 20 or test.date.nunique() != 20:
        raise SystemExit("验证或测试区间行情缺失")
    results = [stats(select(fit(train, t), valid), t) for t in EXITS]
    eligible = [v for v in results if v["结算"] >= 30]
    if not eligible:
        raise SystemExit("验证期可结算信号不足 30 条")
    time = max(eligible, key=quality)["卖点"]
    held = select(fit(d[d.idx < end - 21], time), test)
    results.extend([stats(held, time), stats(test[test.breadth >= .25], time)])
    report = pd.DataFrame(results, index=["验证"] * len(EXITS) + ["测试", "同期候选"])
    model = fit(d[d.idx < end - 1], time)
    live = select(model, d[d.idx == end])
    return report, held, live, model, time


def run(args, cfg):
    import joblib

    root = Path(cfg["data"]["cache_dir"])
    folder = root.parent / "overnight"
    pool = universe(root)
    now = now_cn()
    day = pd.Timestamp(args.asof or now.date()).normalize()
    if day.date() > now.date() or (day.date() == now.date() and now.strftime("%H:%M") < "14:30"):
        raise SystemExit("请在 14:30 分钟线完成后运行，或指定 --asof 回放历史")
    if args.refresh:
        refresh(pool, folder, cfg["data"]["max_workers"])
    frames = [pd.read_csv(folder / f"{code}.csv").assign(code=code)
              for code in pool.index if (folder / f"{code}.csv").exists()]
    if not frames:
        raise SystemExit("请先使用 overnight --refresh 获取行情")
    bars = pd.concat(frames, ignore_index=True)
    bars["day"] = pd.to_datetime(bars.day)
    cutoff = day + pd.Timedelta(hours=14, minutes=30)
    bars = bars[bars.day <= cutoff]
    count = bars.loc[bars.day == cutoff, "code"].nunique()
    if count < len(pool) * .9:
        raise SystemExit(f"14:30 覆盖仅 {count}/{len(pool)}，请核对日期并用 --refresh 更新")
    print(f"{cutoff} 覆盖 {count}/{len(pool)}", flush=True)
    if getattr(args, "swing", False):
        from .swing import run_swing
        return run_swing(*panel(bars, swing=True), pool, Path(cfg["output_dir"]) / "swing", bars)
    d, dates = panel(bars)
    report, held, live, model, time = evaluate(d, dates)
    out = Path(cfg["output_dir"]) / "overnight"
    out.mkdir(exist_ok=True, parents=True)
    stamp = day.strftime("%Y%m%d")
    joblib.dump(dict(model=model, features=FACTORS, exit_time=time, asof=stamp),
                out / f"model_{stamp}.joblib")
    for table in (held, live):
        table["name"] = table.code.map(pool)
        table["卖点"] = time
    held.to_csv(out / f"trades_{stamp}.csv", index=False, encoding="utf-8-sig")
    cols = ["code", "name", "14:30", "r1", "volume_ratio", "score", "卖点"]
    picks = live[cols].copy()
    picks.to_csv(out / f"picks_{stamp}.csv", index=False, encoding="utf-8-sig")
    print(report.round(4).to_string())
    print(picks.to_string(index=False))
    path = out / f"overnight_{stamp}.html"
    write_report(path, picks, report, dates, time)
    print(path)


def write_report(path, picks, report, dates, time):
    rows = []
    for code, name, price, r, vr, score, _ in picks.itertuples(index=False, name=None):
        url = f"https://quote.eastmoney.com/{market_prefix(code)}{code}.html"
        rows.append(f'<tr><td><a href="{url}" target="_blank" rel="noopener">{escape(name)}</a>'
                    f' {code}</td><td>{price:.2f}</td><td>{r:+.2%}</td>'
                    f'<td>{vr:.2f}×</td><td>{score*100:.1f}</td></tr>')
    table = report.to_html(formatters={key: "{:.2%}".format for key in
                                      ["胜率", "平均净收益", "最差单笔"]}, border=0)
    msg = "样本外单笔均值未能覆盖成本，仅供观察。" if report.loc["测试", "平均净收益"] <= 0 else ""
    path.write_text(f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>尾盘隔夜研究</title>
<style>body{{max-width:920px;margin:auto;padding:24px;font:15px/1.7 system-ui;color:#183231}}
h1{{font-size:24px}}h2{{font-size:18px}}section{{overflow:auto}}table{{width:100%;border-collapse:collapse}}
td,th{{text-align:right;white-space:nowrap;padding:10px;border-bottom:1px solid #dae5df}}
th{{background:#edf5ef}}td:first-child,th:first-child{{text-align:left}}a{{color:#185fa4}}
strong{{color:#a14620}}</style><h1>{dates[-1]:%Y-%m-%d} · 尾盘隔夜观察</h1>
<p>14:30 截止选股　/　14:45 模拟买入　/　次一交易日 {time} 模拟卖出</p>
<strong>{msg}</strong><section><table><tr><th>股票</th><th>14:30 价格</th><th>涨幅</th>
<th>同期量比</th><th>模型分</th></tr>{''.join(rows) or '<tr><td>空仓观察</td></tr>'}</table></section>
<h2>样本外信号日 {dates[-21]:%m/%d} 至 {dates[-2]:%m/%d}</h2><section>{table}</section>
<p>模型分只用于排序。验证期先保留平均净收益为正的卖点，再按胜率选择，测试期固定该卖点。上涨占比低于 25% 时空仓。
按 15 分钟收盘价模拟，扣除往返 {COST:.2%}。缺失行情和近涨停买入、近跌停卖出不计入结算，可能高估收益。
当前成分股存在幸存者偏差，新浪未复权数据受除权影响。仅供研究。</p></html>""", encoding="utf-8")
