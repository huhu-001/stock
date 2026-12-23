"""14:30 选股，14:45 买入，下一交易日冲高卖出。"""
import time
from html import escape
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from .data import bypass_proxy_for_cn_sources, market_prefix
from .overnight import COST, FACTORS, fit, panel, refresh, select, stats, universe
from .timeutil import is_trading_day, is_trading_time, now_cn

RULE = "1日止盈2%"
TARGET = 0.02
QUOTE = "https://qt.gtimg.cn/q="


def add_rally_returns(d, prev, times, target=TARGET):
    g = d.groupby("code")
    entry = d["14:45"]
    valid = entry.gt(0) & entry.lt(prev * 1.098)
    pending = pd.Series(False, index=d.index)
    completed = pd.Series(np.nan, index=d.index)
    future = g[times + ["idx"]].shift(-1)
    base = g["15:00"].shift(0)
    valid = valid & future.idx.eq(d.idx + 1) & base.gt(0)
    for t in times:
        price = future[t]
        valid = valid & price.gt(0)
        gross = price / entry - 1
        net = (gross - COST).where(valid & price.gt(base * .902))
        filled = pending & completed.isna()
        completed = completed.mask(filled, net)
        completed = completed.mask(filled & net.isna(), -np.inf)
        pending |= gross >= target
        if t == "14:30":
            d["net1日固定"] = net
            d["net" + RULE] = completed.fillna(net).replace(-np.inf, np.nan)


def evaluate(d, dates):
    end = len(dates) - 1
    if end < 100 or d.empty or d.idx.max() != end:
        raise SystemExit("请检查分钟行情，至少需要 101 个交易日及末日有效候选")
    train = d[d.idx < end - 42]
    valid = d[d.idx.between(end - 41, end - 22)]
    test = d[d.idx.between(end - 20, end - 1)]
    if valid.date.nunique() != 20 or test.date.nunique() != 20:
        raise SystemExit("验证或测试区间行情缺失")
    results = [stats(select(fit(train, RULE), valid), RULE),
               stats(select(fit(train, "1日固定"), valid), "1日固定")]
    if results[0]["结算"] < 30:
        raise SystemExit("验证期可结算信号不足 30 条")
    held = select(fit(d[d.idx < end - 21], RULE), test)
    results.extend([stats(held, RULE), stats(test[test.breadth >= .25], RULE)])
    report = pd.DataFrame(results, index=["验证", "验证固定", "测试", "同期候选"])
    model = fit(d[d.idx < end - 1], RULE)
    live = select(model, d[d.idx == end])
    return report, held, live, model


def fill_entry(picks, bars, day):
    stamp = pd.Timestamp(day).normalize()
    buy_at = stamp + pd.Timedelta(hours=14, minutes=45)
    rows = picks.copy()
    buys, skips = [], []
    for code in rows.code:
        hist = bars[bars.code == code].sort_values("day")
        buy = hist.loc[hist.day == buy_at, "close"]
        prev = hist.loc[hist.day.dt.normalize() < stamp, "close"]
        price = float(buy.iloc[-1]) if len(buy) else np.nan
        last = float(prev.iloc[-1]) if len(prev) else np.nan
        blocked = pd.notna(price) and pd.notna(last) and price >= last * 1.098
        buys.append(np.nan if blocked or not pd.notna(price) or price <= 0 else price)
        skips.append("尾盘涨停附近不买" if blocked else "")
    rows["买价"] = buys
    rows["不买原因"] = skips
    base = rows["买价"].fillna(rows["14:30"])
    rows["止盈价"] = np.ceil(base * (1 + TARGET) * 100 - 1e-9) / 100
    rows.loc[rows["不买原因"].ne(""), "止盈价"] = np.nan
    return rows


def attach_returns(d):
    times = [f"{m // 60:02d}:{m % 60:02d}" for start in (570, 780)
             for m in range(start + 15, start + 121, 15)]
    prev = d.groupby("code")["15:00"].shift()
    add_rally_returns(d, prev, times)
    return d


def run(args, cfg):
    root = Path(cfg["data"]["cache_dir"])
    folder = root.parent / "overnight"
    pool = universe(root)
    now = now_cn()
    if getattr(args, "watch", False):
        return watch(args, cfg)
    day = pd.Timestamp(args.asof or now.date()).normalize()
    if day.date() > now.date() or (day.date() == now.date() and now.strftime("%H:%M") < "14:30"):
        raise SystemExit("请在 14:30 分钟线完成后运行，或指定 --asof 回放历史")
    if args.refresh:
        refresh(pool, folder, cfg["data"]["max_workers"])
    frames = [pd.read_csv(folder / f"{code}.csv").assign(code=code)
              for code in pool.index if (folder / f"{code}.csv").exists()]
    if not frames:
        raise SystemExit("请先使用 rally --refresh 获取行情")
    raw = pd.concat(frames, ignore_index=True)
    raw["day"] = pd.to_datetime(raw.day)
    cutoff = day + pd.Timedelta(hours=14, minutes=30)
    bars = raw[raw.day <= cutoff]
    count = bars.loc[bars.day == cutoff, "code"].nunique()
    if count < len(pool) * .9:
        raise SystemExit(f"14:30 覆盖仅 {count}/{len(pool)}，请核对日期并用 --refresh 更新")
    print(f"{cutoff} 覆盖 {count}/{len(pool)}", flush=True)
    d, dates = panel(bars)
    run_rally(attach_returns(d), dates, pool, Path(cfg["output_dir"]) / "rally", raw)


def run_rally(d, dates, pool, folder, bars):
    import joblib

    report, held, live, model = evaluate(d, dates)
    folder.mkdir(parents=True, exist_ok=True)
    stamp = dates[-1].strftime("%Y%m%d")
    joblib.dump(dict(model=model, features=FACTORS, rule=RULE, asof=stamp),
                folder / f"model_{stamp}.joblib")
    live = live.copy()
    live["name"] = live.code.map(pool)
    live["卖点"] = RULE
    picks = fill_entry(live[["code", "name", "14:30", "r1", "volume_ratio", "score", "卖点"]],
                       bars, dates[-1])
    held = held.copy()
    held["name"] = held.code.map(pool)
    held.to_csv(folder / f"trades_{stamp}.csv", index=False, encoding="utf-8-sig")
    picks.to_csv(folder / f"picks_{stamp}.csv", index=False, encoding="utf-8-sig")
    report.to_csv(folder / f"report_{stamp}.csv", encoding="utf-8-sig")
    print(report.round(4).to_string())
    print(picks.to_string(index=False) if len(picks) else "空仓观察")
    path = folder / f"尾盘冲高_{stamp}.html"
    write_report(path, picks, report, dates)
    print(path)
    return path


def write_report(path, picks, report, dates):
    rows = []
    for i, (_, row) in enumerate(picks.iterrows(), 1):
        url = f"https://quote.eastmoney.com/{market_prefix(row.code)}{row.code}.html"
        buy = f"{row.买价:.2f}" if pd.notna(row.买价) else "14:45待成交"
        take = f"{row.止盈价:.2f}" if pd.notna(row.止盈价) else ""
        note = row.不买原因 or "次日冲高卖"
        rows.append(
            f'<tr><td>{i}</td><td><a href="{url}" target="_blank" rel="noopener">'
            f'{escape(row["name"])}</a> {row.code}</td><td>{buy}</td><td>{take}</td>'
            f'<td>{note}</td><td>{row["14:30"]:.2f}</td><td>{row.r1:+.2%}</td>'
            f'<td>{row.volume_ratio:.2f}×</td><td>{row.score*100:.1f}</td></tr>')
    table = report.to_html(formatters={key: "{:.2%}".format for key in
                                      ["胜率", "平均净收益", "最差单笔"]}, border=0)
    warn = []
    if report.loc["验证", "平均净收益"] <= 0:
        warn.append("验证期扣完成本后单笔均值为负，名单只作对照。")
    if report.loc["测试", "平均净收益"] <= 0:
        warn.append("样本外单笔均值未能覆盖成本，仅供观察。")
    path.write_text(f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>尾盘冲高隔夜</title>
<style>body{{max-width:1100px;margin:auto;padding:24px;font:15px/1.7 system-ui;color:#183231}}
h1{{font-size:24px}}h2{{font-size:18px}}section{{overflow:auto}}table{{width:100%;border-collapse:collapse}}
td,th{{text-align:right;padding:10px 8px;border-bottom:1px solid #dae5df}}
th{{background:#edf5ef}}td:first-child,th:first-child,td:nth-child(2),th:nth-child(2){{text-align:left}}
a{{color:#185fa4}}strong{{color:#a14620}}</style>
<h1>{dates[-1]:%Y-%m-%d} · 尾盘买入，次日冲高卖出</h1>
<p>14:30 截止选股　/　14:45 尾盘买入　/　次日盘中相对买价上涨 {TARGET:.0%} 就卖　/　未冲高则 14:30 卖</p>
<strong>{' '.join(warn)}</strong>
<section><table><tr><th>排名</th><th>股票</th><th>买价</th><th>止盈价</th><th>提示</th>
<th>14:30 价格</th><th>涨幅</th><th>同期量比</th><th>模型分</th></tr>
{''.join(rows) or '<tr><td colspan="9">空仓观察</td></tr>'}</table></section>
<h2>样本外信号日 {dates[-21]:%m/%d} 至 {dates[-2]:%m/%d}</h2><section>{table}</section>
<p>模型分只用于排序。卖出规则固定为次日冲高 {TARGET:.0%}，不按测试期改规则。
上涨占比低于 25% 时空仓。按 15 分钟收盘价模拟，触发后下一根收盘卖出，扣除往返 {COST:.2%}。
止盈价在 14:45 成交前按 14:30 价格估算，成交后按买价重算。跳空高开达到止盈价按当时价格卖。
未复权、当前成分股、近涨停买不进都会影响结果。仅供研究，不下单。</p></html>""", encoding="utf-8")


def latest_sell_picks(folder, today):
    files = sorted(Path(folder).glob("picks_*.csv"))
    ready = [p for p in files if p.stem.split("_")[1] < today.strftime("%Y%m%d")]
    if not ready:
        raise SystemExit("没有待卖名单，请先在上一交易日 14:30 运行 rally")
    return ready[-1]


def load_quotes(codes):
    bypass_proxy_for_cn_sources()
    symbols = ",".join(market_prefix(code) + code for code in codes)
    res = requests.get(QUOTE + symbols, timeout=10)
    res.raise_for_status()
    text = res.content.decode("gbk", errors="ignore")
    out = {}
    for line in text.split(";"):
        if "~" not in line:
            continue
        parts = line.split("~")
        if len(parts) < 35:
            continue
        code = parts[2].zfill(6)
        out[code] = dict(name=parts[1], price=float(parts[3] or 0),
                         high=float(parts[33] or 0), prev=float(parts[4] or 0))
    return out


def watch(args, cfg):
    folder = Path(cfg["output_dir"]) / "rally"
    now = now_cn()
    path = latest_sell_picks(folder, now)
    picks = pd.read_csv(path, dtype={"code": str})
    picks["code"] = picks.code.str.zfill(6)
    cache = Path(cfg["data"]["cache_dir"]).parent / "overnight"
    if picks["买价"].isna().any() and cache.exists():
        frames = [pd.read_csv(cache / f"{code}.csv").assign(code=code)
                  for code in picks.code if (cache / f"{code}.csv").exists()]
        if frames:
            bars = pd.concat(frames, ignore_index=True)
            bars["day"] = pd.to_datetime(bars.day)
            day = pd.Timestamp(path.stem.split("_")[1])
            picks = fill_entry(picks.drop(columns=[c for c in ("买价", "止盈价", "不买原因")
                                                  if c in picks.columns]), bars, day)
            picks.to_csv(path, index=False, encoding="utf-8-sig")
    live = picks[picks["买价"].notna() & picks["不买原因"].fillna("").eq("")].copy()
    if live.empty:
        print("没有可卖持仓")
        return
    sold = set()
    once = getattr(args, "once", False)
    print(f"盯盘 {path.name}，冲高 {TARGET:.0%} 卖出，未触发则 14:30 卖")
    while True:
        now = now_cn()
        quotes = load_quotes(live.code.tolist())
        expired = now.strftime("%H:%M") >= "14:30" or not is_trading_day(now)
        for row in live.itertuples(index=False):
            if row.code in sold:
                continue
            q = quotes.get(row.code)
            if not q or q["price"] <= 0:
                print(f"{row.name} {row.code} 暂无行情")
                continue
            take = float(row.止盈价)
            hit = q["price"] >= take or q["high"] >= take
            if hit:
                print(f"卖出 {row.name} {row.code} 现价 {q['price']:.2f} 最高 {q['high']:.2f} 止盈 {take:.2f}")
                sold.add(row.code)
            elif expired:
                print(f"到期卖出 {row.name} {row.code} 现价 {q['price']:.2f} 未到止盈 {take:.2f}")
                sold.add(row.code)
            else:
                print(f"持有 {row.name} {row.code} 现价 {q['price']:.2f} 最高 {q['high']:.2f} 止盈 {take:.2f}")
        if once or expired or len(sold) == len(live):
            break
        if not is_trading_time(now) and now.strftime("%H:%M") < "14:30":
            time.sleep(30)
            continue
        time.sleep(int(getattr(args, "interval", 30) or 30))
