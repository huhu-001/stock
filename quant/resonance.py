"""收盘后技术共振。用已完成的价格路径训练，独立记录次日方向和交易风险。"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from .hot_predict import COST, SKIP_OPEN, load_bars
from .indicators import macd
from .timeutil import last_close_time, now_cn

WINDOW = 5
TEST = 60
BLOCK = 10
SIGNALS = ["均线转强", "MACD增强", "KDJ回升", "量价配合", "回踩或突破"]
INPUTS = SIGNALS + ["涨幅", "五日涨幅", "二十日涨幅", "量比", "收盘位置", "波动",
                    "距MA20", "均线间距", "柱变化", "J", "J变化", "距前高", "相对涨幅",
                    "成交额对数", "粘合发散", "连续放量", "顶背离预警", "共振数"]


def panel(bars):
    def wide(field):
        return bars.pivot(index="date", columns="code", values=field).sort_index()

    o, h, l, c, v, amount = map(wide, ["open", "high", "low", "close", "volume", "amount"])
    dates = c.index
    base = ((c >= 3) & (amount >= 1e8) & v.gt(0).rolling(60).sum().eq(60)
            & c.rolling(60).count().eq(60))
    r = c / c.shift() - 1
    base &= r.abs() < .095
    days, stocks = np.where(base.to_numpy())
    df = pd.DataFrame(dict(day=days, date=dates[days], code=c.columns[stocks]))

    def save(key, frame):
        df[key] = frame.to_numpy()[days, stocks]

    def recent(signal, n):
        return signal.rolling(n).max().eq(1)

    m5, m10, m20 = (c.rolling(n).mean() for n in (5, 10, 20))
    spread = (np.maximum(np.maximum(m5, m10), m20) - np.minimum(np.minimum(m5, m10), m20)) / m20
    bull = (c > m5) & (m5 > m10) & (m10 > m20)
    fan = bull & recent(spread.shift() < .025, 5) & (spread > spread.shift()) & (m5 > m5.shift())
    save("粘合发散", fan)
    save("均线转强", bull | ((c > m5) & (c > m10) & (m5 > m5.shift())))
    save("均线间距", spread)
    save("距MA20", c / m20 - 1)
    for key, frame in zip(["收盘", "MA5", "MA10", "MA20"], [c, m5, m10, m20]):
        save(key, frame)

    dif, dea, hist = macd(c)
    cross = (hist > 0) & (hist.shift() <= 0)
    save("MACD增强", ((dea > 0) & (hist > 0) & (hist > hist.shift())) |
         (recent(cross, 3) & (hist > 0) & (dif > dif.shift())))
    save("柱变化", hist.diff() / c)
    save("DIF", dif)
    save("DEA", dea)
    floor = l.rolling(9).min()
    width = h.rolling(9).max() - floor
    rsv = (100 * (c - floor) / width).mask(width == 0, 50)
    k = rsv.ewm(alpha=1/3, adjust=False).mean()
    d = k.ewm(alpha=1/3, adjust=False).mean()
    j = 3 * k - 2 * d
    up = (j.shift() < 20) & (j > j.shift()) & ((j.shift() <= j.shift(2)) |
                                                ((k > d) & (k.shift() <= d.shift())))
    save("KDJ回升", recent(up, 5) & (j > j.shift()) & (j < 90))
    save("K", k)
    save("D", d)
    save("J", j)
    save("J变化", j.diff())
    high = h.shift().rolling(15).max()
    breakout = (c > high) & (high / l.shift().rolling(15).min() <= 1.15)
    bounce = (l >= .97*m20) & (l <= 1.015*m20) & (c >= m20) & (c > o) & (m20 >= m20.shift())
    save("回踩或突破", breakout | (recent(bounce, 4) & (c >= m20)))
    save("距前高", c / high - 1)
    save("顶背离预警", (c > c.shift().rolling(20).max()) & (dif < dif.shift().rolling(20).max())
         & (hist < hist.shift()))
    vr = v / v.shift().rolling(20).mean()
    save("量价配合", (r > 0) & (v > v.shift()) & (vr >= 1) & (vr <= 3))
    save("连续放量", (v > v.shift()) & (v.shift() > v.shift(2)))
    save("量比", vr)
    save("成交额对数", np.log(amount.clip(lower=1)))
    save("收盘位置", ((c-l)/(h-l)).mask(h == l, .5))
    save("波动", r.rolling(20).std())
    save("相对涨幅", r.sub(r.median(axis=1), axis=0))
    for n, key in [(1, "涨幅"), (5, "五日涨幅"), (20, "二十日涨幅")]:
        save(key, c/c.shift(n)-1)
    save("失守MA5", (c < m5).rolling(3).sum() == 3)
    save("高位双死叉", (dea > 0) & (hist < 0) & (hist.shift() >= 0) & (j.shift() > 80) & (j < 80))
    df["共振数"] = df[SIGNALS].sum(axis=1)
    hot = (df.五日涨幅 > .12) | (df.二十日涨幅 > .20)
    df["高位滞涨"] = hot & (df.量比 >= 2) & (df.涨幅 <= .01)
    df["候选"] = ((df.共振数 >= 3) & ~hot & (df.涨幅 <= .05) & (df.收盘位置 >= .5)
                & ~df.失守MA5 & ~df.高位双死叉 & ~df.顶背离预警 & (df.量比 <= 3))
    # 标签在所有选股条件完成后构造。跌停不剔除，按收盘估值。
    entry = o.shift(-1)
    valid = (entry > 0) & (entry < c*(1+SKIP_OPEN)) & (v.shift(-1) > 0)
    save("次日收涨", (c.shift(-1) > c).astype(float).where(v.shift(-1) > 0))
    save("次日开盘", entry)
    save("次日最低", l.shift(-1))
    save("次日有量", v.shift(-1) > 0)
    save("次日收盘", c.shift(-1))
    save("第2日收盘", c.shift(-2).where(v.shift(-2) > 0))
    for n in range(2, WINDOW+1):
        valid &= (v.shift(-n) > 0) & c.shift(-n).notna()
        save(f"净{n}", (c.shift(-n)/entry-1-COST).where(valid))
    save("最深浮亏", (1-l.rolling(WINDOW).min().shift(-WINDOW)/entry).clip(lower=0).where(valid))
    net = df[[f"净{n}" for n in range(2, WINDOW+1)]]
    df["盈利天数占比"] = (net > 0).mean(axis=1).where(df.最深浮亏.notna())
    df["多日均值"] = net.mean(axis=1, skipna=False)
    return df[np.isfinite(df[INPUTS].astype(float)).all(axis=1)].copy(), dates


def rank(train, sample):
    """三个模型分别拟合方向、可卖日盈利占比、最大不利波动。输出仅用于截面排序。"""
    out = sample.copy()
    if sample.empty:
        for col in ("方向", "持续", "下行", "得分"):
            out[col] = np.nan
        return out
    for target, col in [("次日收涨", "方向"), ("盈利天数占比", "持续"), ("最深浮亏", "下行")]:
        data = train.dropna(subset=[target])
        model = HistGradientBoostingRegressor(max_iter=42, max_leaf_nodes=9, min_samples_leaf=150,
                                             random_state=42, early_stopping=False)
        model.fit(data[INPUTS].astype(float), data[target])
        out[col] = model.predict(out[INPUTS].astype(float)).clip(0, 1)
    q = out.groupby("day")[["方向", "持续", "下行"]].rank(pct=True)
    out["得分"] = 100*(.35*q.方向 + .30*q.持续 + .35*(1-q.下行))
    return out.sort_values(["day", "得分", "code"], ascending=[True, False, True]).groupby("day").head(5)


def metrics(rows):
    settled = rows.dropna(subset=["最深浮亏"])
    return {"信号": len(rows), "有效": len(settled), "次日收涨%": 100*rows.次日收涨.mean(),
            "可卖日盈利占比%": 100*settled.盈利天数占比.mean(),
            "平均最深浮亏%": -100*settled.最深浮亏.mean(),
            "第2日均值%": 100*settled.净2.mean(), "第5日均值%": 100*settled.净5.mean()}


def evaluate(df, dates):
    last = len(dates)-1
    first = last-WINDOW-TEST+1
    if df.empty or first-WINDOW-df.day.min() < 60:
        raise SystemExit("历史数据不足，请更新至少 190 个交易日的日线")
    selected = []
    for start in range(first, last-WINDOW+1, BLOCK):
        train = df[df.day < start-WINDOW]
        sample = df[df.候选 & df.day.between(start, start+BLOCK-1)]
        selected.append(rank(train, sample))
    test = df[df.day.between(first, last-WINDOW)]
    held = pd.concat(selected)
    report = pd.DataFrame({key: metrics(part) for key, part in [
        ("基础池", test), ("共振候选", test[test.候选]), ("模型前五", held)]}).T
    live = rank(df[df.day <= last-WINDOW], df[df.候选 & (df.day == last)])
    return report, held, live


def risk_rank(train, sample):
    """以可卖日净收益与浮亏排序。开盘估值训练，限价成交另行回放。"""
    train = train.dropna(subset=["多日均值", "最深浮亏"])
    rows = sample.copy()
    if rows.empty or train.empty:
        return rows.iloc[:0].assign(得分=np.nan, 下行=np.nan, 限价=np.nan)
    for target, col in [("净2", "短期"), ("多日均值", "持续"), ("最深浮亏", "下行")]:
        model = HistGradientBoostingRegressor(max_iter=42, max_leaf_nodes=9, min_samples_leaf=150,
                                             random_state=42, early_stopping=False)
        model.fit(train[INPUTS].astype(float), train[target])
        rows[col] = model.predict(rows[INPUTS].astype(float))
    rows = rows[rows.下行 < .04].copy()
    rows["得分"] = 100*((rows.短期 + rows.持续)*.5 - .2*rows.下行)
    rows["限价"] = np.floor(rows.收盘 * 98 + 1e-7)/100
    return rows.sort_values(["day", "得分", "code"], ascending=[True, False, True]).groupby("day").head(5)


def simulate(rows):
    """信号日收盘定限价，次日全天有效。仅触价未穿过时保守按未成交。"""
    result = rows.copy()
    fill = rows.次日有量 & rows.次日开盘.gt(0) & rows.次日最低.gt(0) & (rows.次日最低 < rows.限价)
    result["模拟买价"] = np.minimum(rows.次日开盘, rows.限价).where(fill)
    result["净收益"] = rows.第2日收盘 / result.模拟买价 - 1 - COST
    result["退出受限"] = fill & ((rows.第2日收盘 <= .902 * rows.次日收盘) | rows.第2日收盘.isna())
    return result


def execution_stats(order):
    pnl = order.净收益.dropna()
    # 同一日选出的多只股票一起抽取，避免当成独立样本。
    daily = order.dropna(subset=["净收益"]).groupby("date").净收益.agg(["sum", "size"]).values
    lo = hi = np.nan
    if len(daily) > 1:
        draws = np.random.default_rng(42).integers(len(daily), size=(10000, len(daily)))
        totals = daily[draws].sum(axis=1)
        lo, hi = np.quantile(totals[:, 0]/totals[:, 1], [.025, .975])
    return {"信号": len(order), "成交": order.模拟买价.count(), "有效": len(pnl),
            "成交日": order.loc[order.模拟买价.notna(), "date"].nunique(),
            "退出受限": order.退出受限.sum(),
            "胜率%": 100 * pnl.gt(0).mean(), "净均值%": 100*pnl.mean(),
            "中位%": 100*pnl.median(), "最差%": 100*pnl.min(),
            "剔除最大盈利后%": 100*pnl.sort_values().iloc[:-1].mean(),
            "成本加倍%": 100*(pnl.mean()-COST),
            "区间下界%": 100*lo, "区间上界%": 100*hi,
            "同名单开盘买%": 100*order.净2.mean()}


def check_windows(summary):
    checks = {"有效交易少于30笔": summary.有效 < 30, "成交日少于20天": summary.成交日 < 20,
              "存在未估值或退出受限持仓": (summary.成交 != summary.有效) | (summary.退出受限 > 0),
              "扣费后均值未转正": ~(summary["净均值%"] > 0),
              "去掉最大盈利后均值未转正": ~(summary["剔除最大盈利后%"] > 0),
              "成本加倍后均值未转正": ~(summary["成本加倍%"] > 0)}
    return [f"{idx} {reason}" for reason, failed in checks.items() for idx in summary.index[failed]]


def replay(df, dates):
    last = len(dates)-1
    start = last - WINDOW - TEST + 1
    pieces, summaries = [], {}
    for label, first in [("前段", start-TEST-WINDOW-1), ("近段", start)]:
        if first - WINDOW - df.day.min() < 60:
            raise SystemExit("两段回放历史不足，请更新至少 255 个交易日的日线")
        orders = []
        for day in range(first, first+TEST, BLOCK):
            train = df[df.day < day-WINDOW]
            sample = df[df.候选 & df.day.between(day, day+BLOCK-1)]
            orders.append(risk_rank(train, sample))
        book = simulate(pd.concat(orders)).assign(区间=label)
        pieces.append(book)
        summaries[label] = execution_stats(book)
    summary = pd.DataFrame(summaries).T
    problems = check_windows(summary)
    live = risk_rank(df[df.day <= last-WINDOW], df[df.候选 & (df.day == last)])
    if problems:
        live = live.iloc[:0].copy()
    return summary, pd.concat(pieces), live, problems


def run(args, cfg):
    cutoff = pd.Timestamp(last_close_time().date())
    day = pd.Timestamp(args.asof) if args.asof else cutoff
    if day > cutoff:
        raise SystemExit("请使用已收盘的交易日")
    bars = load_bars(cfg, args.refresh, day)
    if bars.date.max() != day:
        raise SystemExit(f"缓存截至 {bars.date.max():%Y-%m-%d}，请使用 --refresh 更新或 --asof 指定交易日")
    df, dates = panel(bars)
    report, held, _ = evaluate(df, dates)
    summary, orders, live, problems = replay(df, dates)
    print(report.round(2).to_string())
    print(summary.round(3).to_string())
    if problems:
        print("空仓观察。", "，".join(problems))
    names = bars.drop_duplicates("code").set_index("code").name
    for table in (live, held):
        table["名称"] = table.code.map(names)
        table["依据"] = ["、".join(k for k in SIGNALS if row[k]) for _, row in table.iterrows()]
    out = Path(cfg["output_dir"]) / "resonance"
    out.mkdir(exist_ok=True, parents=True)
    stamp = day.strftime("%Y%m%d")
    live["行业"] = "未核对"
    live["大单买占比"] = "未核对"
    if args.orders and day.date() == now_cn().date():
        from .marketdata import MarketData
        md = MarketData(Path(cfg["data"]["cache_dir"]).parent / "archive", retries=1,
                        big_order_amount=cfg.get("deep", {}).get("big_order_amount", 200000))
        for idx, code in live.code.items():
            live.loc[idx, "行业"] = md.industry(code) or "暂无"
            try:
                info = md.big_orders(code) or {}
                ratio = info.get("大单主动买占比", np.nan)
                live.loc[idx, "大单买占比"] = f"{ratio:.1%}" if np.isfinite(ratio) else "暂无"
            except (KeyError, TypeError, ValueError):
                live.loc[idx, "大单买占比"] = "暂无"
    cols = ["date", "code", "名称", "收盘", "涨幅", "量比", "得分", "依据"]
    if not live.empty:
        print(live[cols + ["限价"]].round(3).to_string(index=False))
    elif not problems:
        print("当日无符合条件的候选，空仓观察。")
    report.to_csv(out / f"滚动回测_{stamp}.csv", encoding="utf-8-sig")
    summary.to_csv(out / f"限价回测_{stamp}.csv", encoding="utf-8-sig")
    orders[["区间", "date", "code", "收盘", "限价", "次日开盘", "次日最低", "模拟买价", "第2日收盘",
            "净收益", "退出受限", "净2", "下行", "得分"]].to_csv(
        out / f"限价明细_{stamp}.csv", index=False, encoding="utf-8-sig")
    live[cols + ["限价", "MA5", "MA10", "MA20", "DIF", "DEA", "K", "D", "J", "行业", "大单买占比"]].to_csv(
        out / f"共振观察_{stamp}.csv", index=False, encoding="utf-8-sig")
    held[cols + ["次日收涨", "次日开盘", "净2", "净3", "净4", "净5", "最深浮亏"]].to_csv(
        out / f"逐笔复核_{stamp}.csv", index=False, encoding="utf-8-sig")
    from .resonance_report import write_page
    path = out / f"技术共振_{stamp}.html"
    write_page(path, live, bars, dates, report, TEST, WINDOW, summary, problems)
    print(path)

