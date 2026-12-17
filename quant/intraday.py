"""盘后选股。按次日开盘后的盘中路径回放，买入当天单独观察。"""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from .hot_predict import COST, FEATURES, picks

DAYS = 5  # 买入后的可卖交易日数
GAP = DAYS + 1
VALID, TEST = 40, 60
MIN_HISTORY = 60 + 2*GAP + VALID + TEST
INPUTS = FEATURES + ["distance", "range5", "range20", "rebound", "upper", "activity",
                     "run", "ma_gap", "volume5", "price_log", "prior_pop", "momentum"]
# Qlib 两个分类/集成模型只使用可直接解释的方向、量能、位置和市场强弱字段。
# 不把 20 日波动率或一篮子宽泛 K 线形态混进上涨目标。
QLIB_FEATURES = ["r1", "r3", "r5", "r20", "volume_ratio", "position", "gap",
                 "breakout", "liquidity", "relative", "ma_gap", "volume5",
                 "momentum", "breadth"]
RULES = ["近期振幅", "缩量回踩", "低位回升", "盘中触达", "回撤约束"]
POOL = "全部候选"
EXTRA = "市场分组"
MERGED = "三模型合并"
FACTORS = ["KMID", "KLEN", "KLOW", "KUP", "KSFT"] + [
    f"{name}{n}" for n in (5, 10, 20) for name in ("MA", "MAX", "MIN", "CNTP", "VMA", "RSV")]


def prepare(bars, base, dates):
    """所有特征截至信号日收盘。按交易日对齐，避免将停牌日挪至复牌日。"""
    b = bars.sort_values(["code", "date"]).reset_index(drop=True)
    g = b.groupby("code", sort=False)
    price = b.close
    span = (b.high - b.low) / price
    vol = b.volume
    code = b.code

    def roll(s, days, op="mean"):
        return getattr(s.groupby(code, sort=False).rolling(days), op)().to_numpy()

    # 仅在有完整近期成交记录的常规波动股中比较，避免极端追涨和连续下跌。
    f = base[(base.r1.between(-.05, .07)) & base.r5.between(-.15, .12)
             & (base.r20 <= .25) & (base.volume_ratio <= 4)].copy()
    valid = g.date.shift(19).eq(b.date.map(pd.Series(dates, index=dates).shift(19)))
    valid &= roll((vol > 0).astype(float), 20, "min") == 1
    f = f[valid.loc[f.index]]
    if not b.loc[f.index, ["code", "date"]].equals(f[["code", "date"]]):
        raise ValueError("日线与基础特征索引不一致")
    ma5, ma20 = roll(price, 5), roll(price, 20)
    low = roll(b.low, 20, "min")
    high = roll(b.high, 20, "max")
    features = {
        "distance": price / ma20 - 1, "range5": roll(span, 5), "range20": roll(span, 20),
        "rebound": (price - low) / np.maximum(high - low, .01),
        "upper": (b.high - np.maximum(b.open, b.close)) / price,
        "activity": roll((b.high / b.open >= 1.02).astype(float), 20),
        "run": price / roll(price, 5, "min") - 1, "ma_gap": ma5 / ma20 - 1,
        "volume5": vol / roll(vol, 5), "price_log": np.log(price.clip(lower=.01)),
        "prior_pop": roll(b.high / b.open - 1, 5),
        "momentum": price / g.close.shift(10) - 1,
    }
    for key, series in features.items():
        f[key] = np.asarray(series)[f.index]
    f = f[np.isfinite(f[INPUTS]).all(axis=1)].copy()
    f["cap"] = np.floor(f.close * 102 + 1e-7) / 100
    # Qlib Alpha158 的部分公开公式，按本地前复权日线计算。
    # https://github.com/microsoft/qlib/blob/main/qlib/contrib/data/loader.py
    f["KMID"] = (f.close - f.open) / f.open
    f["KLEN"] = (f.high - f.low) / f.open
    f["KLOW"] = (np.minimum(f.open, f.close) - f.low) / f.open
    f["KUP"] = (f.high - np.maximum(f.open, f.close)) / f.open
    f["KSFT"] = (2*f.close - f.high - f.low) / f.open
    up = (price > g.close.shift()).astype(float)
    for n in (5, 10, 20):
        hi = roll(b.high, n, "max")[f.index]
        lo = roll(b.low, n, "min")[f.index]
        f[f"MA{n}"] = roll(price, n)[f.index] / f.close
        f[f"MAX{n}"] = hi / f.close
        f[f"MIN{n}"] = lo / f.close
        f[f"CNTP{n}"] = roll(up, n)[f.index]
        f[f"VMA{n}"] = roll(vol, n)[f.index] / (f.volume + 1e-12)
        f[f"RSV{n}"] = (f.close - lo) / (hi - lo + 1e-12)
    breadth = up.where(vol > 0).groupby(b.date).mean().rolling(5).mean()
    f["breadth"] = f.date.map(breadth)
    return paths(f, b, dates)


def paths(f, bars, dates):
    """次日盘前提交限价，开盘严格低于上限才计入，随后不追单。"""
    idx = pd.MultiIndex.from_arrays([bars.code, dates.get_indexer(bars.date)])
    quote = bars[["open", "high", "low", "close", "volume"]].to_numpy(float)
    future = []
    for i in range(1, GAP+1):
        loc = idx.get_indexer(pd.MultiIndex.from_arrays([f.code, f.day + i]))
        q = quote[loc]
        ok = ((loc >= 0) & np.isfinite(q).all(axis=1) & (q > 0).all(axis=1)
              & (q[:, 1] >= np.maximum(q[:, 0], q[:, 3]))
              & (q[:, 2] <= np.minimum(q[:, 0], q[:, 3])))
        q[~ok] = np.nan
        future.append(q)
    op, high, low, close, _ = np.stack(future, axis=1).transpose(2, 0, 1)
    signal_loc = idx.get_indexer(pd.MultiIndex.from_arrays([f.code, f.day]))
    signal_close = quote[signal_loc, 3]
    # 标签只用下一交易日收盘，后面几天的高低价不改这个标签。
    f["next_up"] = next_close_up(close, signal_close)
    price = op[:, 0]
    fill = price < f.cap.to_numpy()
    f["entry"] = np.where(fill, price, np.nan)
    f["buy_peak"] = np.where(fill, high[:, 0] / price - 1, np.nan)
    # 收益门槛从实际模拟开盘价计算。后续的日内最高价不含买入日。
    for n in (1, 3, 5):
        f[f"peak{n}"] = np.where(fill, high[:, 1:n+1].max(axis=1) / price - 1, np.nan)
    limit = np.ceil(price * 102 - 1e-7)/100
    f["target"] = np.where(fill, limit, np.nan)
    alive = fill.copy()
    worst = low[:, 0].copy()
    exit_price = np.full(len(f), np.nan)
    exit_day = np.full(len(f), np.nan)
    blocked = np.zeros(len(f), dtype=bool)
    for d in range(1, DAYS+1):
        alive &= np.isfinite(high[:, d])
        sold = alive & (high[:, d] > limit)
        exit_price[sold] = np.maximum(limit, op[:, d])[sold]
        exit_day[sold] = d
        # 若开盘已越过目标则不计卖出后低点。否则低点顺序未知，按先跌后涨保守计算。
        held = alive & ~(sold & (op[:, d] > limit))
        worst[held] = np.minimum(worst[held], low[held, d])
        alive &= ~sold
    exit_day[alive] = DAYS
    exit_price[alive] = close[alive, DAYS]
    blocked[alive] = close[alive, DAYS] <= close[alive, DAYS-1] * .902
    f["exit_day"], f["exit_price"], f["blocked"] = exit_day, exit_price, blocked
    f["pnl"] = exit_price / price - 1 - COST
    f["draw"] = np.where(np.isfinite(exit_price), np.minimum(worst/price-1, 0), np.nan)
    # 用不同门槛、不同期限共同评分，避免只预测微小波动或某一天的收盘。
    hit = sum((f[f"peak{n}"] >= t - 1e-9).astype(float)
              for t in (.01, .02) for n in (1, 3, 5)) / 6
    f["hit"] = hit.where(f.peak5.notna())
    f["utility"] = f.hit - .25 * (f.draw <= -.05 + 1e-9) + 2 * f.pnl.clip(-.10, .10)
    return f


def next_close_up(future_close, signal_close):
    """下一交易日收盘是否高于信号日收盘。只看第一列，随后交易日不计入。"""
    future_close = np.asarray(future_close, dtype=float)
    nxt = future_close[:, 0] if future_close.ndim == 2 else future_close
    signal_close = np.asarray(signal_close, dtype=float)
    complete = np.isfinite(nxt) & np.isfinite(signal_close) & (signal_close > 0)
    result = np.full(len(signal_close), np.nan)
    result[complete] = (nxt[complete] > signal_close[complete]).astype(float)
    return result


def by_market(train, sample):
    """按五日上涨家数占比对历史分组，每天等权，估计因子方向并向全期均值收缩。"""
    past = train.groupby("day")[FACTORS].rank(pct=True) - .5
    centered = train.utility - train.groupby("day").utility.transform("mean")
    daily = past.mul(centered, axis=0).groupby(train.day).mean()
    breadth = train.groupby("day").breadth.first()
    ranks = sample.groupby("day")[FACTORS].rank(pct=True) - .5
    def group(x):
        return (x > .45).astype(int) + (x > .55).astype(int)
    regimes = group(sample.breadth)
    result = pd.Series(index=sample.index, dtype=float)
    for state in regimes.unique():
        similar = daily[group(breadth) == state]
        weights = similar.sum() + 20 * daily.mean()
        weights /= max(weights.abs().sum(), 1e-12)
        mask = regimes == state
        result.loc[mask] = ranks.loc[mask].dot(weights)
    return result


def rank_rules(train, sample, rules=RULES, count=5):
    """同一信号时点计算排名。模型只拟合已走完五个可卖日的样本。"""
    fit = train.dropna(subset=["hit", "utility"])
    if fit.empty or sample.empty:
        raise ValueError("没有可训练或可排序的行情")
    ranks = sample.groupby("day")[["range5", "activity", "position", "volume_ratio",
                                    "ma_gap", "rebound", "r1"]].rank(pct=True)
    scores = {"近期振幅": ranks.range5 + ranks.activity,
              "缩量回踩": ranks.ma_gap - ranks.volume_ratio - ranks.r1 + ranks.position,
              "低位回升": ranks.position + ranks.r1 - ranks.rebound + ranks.activity}
    if EXTRA in rules:
        scores[EXTRA] = by_market(fit, sample)
    for name, key in [("盘中触达", "hit"), ("回撤约束", "utility")]:
        if name in rules:
            model = HistGradientBoostingRegressor(max_iter=65, max_leaf_nodes=12,
                                                 min_samples_leaf=180, early_stopping=False,
                                                 random_state=42)
            model.fit(fit[INPUTS], fit[key])
            scores[name] = model.predict(sample[INPUTS])
    return {name: picks(sample, scores[name], count) for name in rules}


def stats(rows):
    def reach(col, threshold):
        v = rows[col].dropna()
        return 100 * ((v >= threshold-1e-9) if threshold else (v > 0)).mean()

    pnl = rows.pnl.dropna()
    fills = rows.entry.notna().sum()
    return {"信号": len(rows), "开盘成交": fills, "完整路径": rows.peak5.count(),
            "次日有效": rows.peak1.count(), "三日有效": rows.peak3.count(),
            "三日高于买价%": reach("peak3", 0),
            "未估值": fills-len(pnl), "近跌停": rows.blocked.sum(),
            "当日高于买价%": reach("buy_peak", 0), "当日达1%": reach("buy_peak", .01),
            "当日达2%": reach("buy_peak", .02),
            "次日高于买价%": reach("peak1", 0), "次日达1%": reach("peak1", .01),
            "次日达2%": reach("peak1", .02), "三日达1%": reach("peak3", .01),
            "三日达2%": reach("peak3", .02), "五日高于买价%": reach("peak5", 0),
            "五日达1%": reach("peak5", .01), "五日达2%": reach("peak5", .02),
            "五日达3%": reach("peak5", .03), "五日达5%": reach("peak5", .05),
            "平均最深浮亏%": 100*rows.draw.mean(),
            "浮亏达5%占比": 100*(rows.draw.dropna() <= -.05 + 1e-9).mean(),
            "模拟净胜率%": 100*(pnl > 0).mean(), "单笔净均值%": 100*pnl.mean(),
            "最差单笔%": 100*pnl.min(), "综合分": 100*rows.utility.fillna(0).mean()}


def merge_top_lists(sample, lists, count=5):
    """三方前五采用等权 Borda 名次，名单缺席记零，避免模型分数尺度不可比。"""
    votes = []
    for name, frame in lists.items():
        if frame is None or frame.empty:
            continue
        part = frame[["day", "code", "排名"]].copy()
        part["票分"] = count + 1 - part["排名"].astype(float)
        part["来源"] = name
        votes.append(part[["day", "code", "来源", "票分"]])
    if not votes:
        raise ValueError("合并模型没有可用的单模型名单")
    vote = pd.concat(votes, ignore_index=True)
    score = vote.groupby(["day", "code"]).票分.sum()
    all_rows = sample.set_index(["day", "code"], drop=False)
    score = score.reindex(all_rows.index, fill_value=0)
    chosen = picks(sample, pd.Series(score.to_numpy(), index=sample.index), count)
    tally = vote.groupby(["day", "code"]).agg(模型数=("来源", "nunique"), 合并票分=("票分", "sum"))
    meta = chosen.set_index(["day", "code"]).join(tally).fillna({"模型数": 0, "合并票分": 0})
    chosen["模型数"] = meta.模型数.to_numpy()
    chosen["合并票分"] = meta.合并票分.to_numpy()
    return chosen


def exit_replay(rows, bars, dates, gap_low=-.03, gap_high=.03,
                stop_loss=.03, take_profit=.04, max_hold=3):
    """开盘区间过滤后按日线模拟固定止盈止损。止损止盈同日触及时保守按止损先成交。"""
    if rows.empty:
        return {"买入": 0, "净胜率%": np.nan, "净均值%": np.nan, "平均回撤%": np.nan}, pd.DataFrame()
    day_index = pd.Series(np.arange(len(dates)), index=pd.DatetimeIndex(dates))
    lookup = bars.set_index(["code", "date"])[["open", "high", "low", "close"]]
    trades = []
    for row in rows.itertuples():
        signal_date = pd.Timestamp(row.date)
        day = int(day_index.loc[signal_date])
        entry_date = pd.Timestamp(dates[day + 1]) if day + 1 < len(dates) else None
        if entry_date is None or (row.code, entry_date) not in lookup.index:
            continue
        entrybar = lookup.loc[(row.code, entry_date)]
        entry = float(entrybar.open)
        gap = entry / float(row.close) - 1
        if not np.isfinite(entry) or entry <= 0 or not gap_low <= gap <= gap_high:
            continue
        stop = np.floor(entry * (1-stop_loss) * 100 + 1e-8) / 100
        target = np.ceil(entry * (1+take_profit) * 100 - 1e-8) / 100
        exit_price, exit_day, reason, worst = np.nan, np.nan, "", 0.
        for offset in range(max_hold):
            idx = day + 1 + offset
            if idx >= len(dates):
                break
            d = pd.Timestamp(dates[idx])
            if (row.code, d) not in lookup.index:
                break
            bar = lookup.loc[(row.code, d)]
            op, hi, lo, cl = map(float, bar)
            worst = min(worst, lo / entry - 1)
            if op <= stop:
                exit_price, exit_day, reason = op, offset + 1, "跳空止损"
                break
            if op >= target:
                exit_price, exit_day, reason = op, offset + 1, "跳空止盈"
                break
            hit_stop, hit_target = lo <= stop, hi >= target
            if hit_stop and hit_target:
                exit_price, exit_day, reason = stop, offset + 1, "同日双触发按止损"
                break
            if hit_stop:
                exit_price, exit_day, reason = stop, offset + 1, "止损"
                break
            if hit_target:
                exit_price, exit_day, reason = target, offset + 1, "止盈"
                break
            if offset == max_hold - 1:
                exit_price, exit_day, reason = cl, offset + 1, "到期收盘"
        if np.isfinite(exit_price):
            trades.append({"代码": row.code, "信号日": signal_date, "开盘跳空": gap,
                           "买入价": entry, "卖出价": exit_price, "持有日": exit_day,
                           "退出原因": reason, "最深浮亏": worst,
                           "净收益": exit_price / entry - 1 - COST})
    t = pd.DataFrame(trades)
    if t.empty:
        return {"买入": 0, "净胜率%": np.nan, "净均值%": np.nan, "平均回撤%": np.nan}, t
    return {"买入": len(t), "净胜率%": 100*(t.净收益 > 0).mean(),
            "净均值%": 100*t.净收益.mean(), "平均回撤%": 100*t.最深浮亏.mean()}, t


def evaluate(f, dates, watch_count=5, qlib_dir=None):
    last = len(dates) - 1
    test = last - GAP - TEST + 1
    valid = test - GAP - VALID
    if f.empty or valid - GAP - f.day.min() < 60:
        raise SystemExit("盘中回放历史不足，请补充至少 240 个交易日日线")
    records, history, qlib_direction = [], [], []
    for label, first, size in [("验证", valid, VALID), ("测试", test, TEST)]:
        train = f[f.day < first - GAP]
        sample = f[f.day.between(first, first + size - 1)]
        if sample.day.nunique() != size:
            raise SystemExit("盘中回放期间缺少交易日")
        results = rank_rules(train, sample, [*RULES, EXTRA])
        qlib_lists, qlib_vote_lists = {}, {}
        if qlib_dir is not None:
            from .qlib_model import predict
            scores = predict(train, sample, QLIB_FEATURES, qlib_dir, GAP)
            for name, score in scores.items():
                ranked = picks(sample, score, count=5)
                qlib_vote_lists[name] = ranked
                known = ranked[ranked.next_up.notna()]
                pool = sample[sample.next_up.notna()]
                qlib_direction.append({
                    "阶段": label, "模型": name, "入选": len(known),
                    "入选收盘上涨%": 100 * known.next_up.mean() if len(known) else np.nan,
                    "全体收盘上涨%": 100 * pool.next_up.mean() if len(pool) else np.nan,
                })
                if not ranked.empty:
                    history.append(ranked.assign(阶段=label, 规则=name))
            results[MERGED] = merge_top_lists(
                sample, {EXTRA: results[EXTRA], **qlib_vote_lists}
            )
        for name, rows in {POOL: sample, **results}.items():
            records.append(dict(阶段=label, 规则=name, 开始=dates[first], 结束=dates[first+size-1],
                                **stats(rows)))
            if name != POOL:
                history.append(rows.assign(阶段=label, 规则=name))
        if label == "验证":
            winner = max((r for r in records if r["规则"] in RULES), key=lambda r: r["综合分"])["规则"]
    # 单独记录追加实验的前五，只用于今后的逐日跟踪，不把它作为验证期赢家。
    live_sample = f[f.day == last]
    live = rank_rules(f[f.day <= last-GAP], live_sample, [EXTRA], count=watch_count)[EXTRA]
    if qlib_dir is not None:
        from .qlib_model import predict
        train = f[f.day < last-GAP]
        live_scores = predict(train, live_sample, QLIB_FEATURES, qlib_dir, GAP)
        live_lists = {EXTRA: live}
        live_lists.update({name: picks(live_sample, score, count=5)
                           for name, score in live_scores.items()})
        live = merge_top_lists(live_sample, live_lists, count=watch_count)
        live["规则"] = MERGED
    else:
        live = live.assign(规则=EXTRA)
    history_frame = pd.concat(history)
    history_frame.attrs["qlib_direction"] = pd.DataFrame(qlib_direction)
    return pd.DataFrame(records), history_frame, live, winner
