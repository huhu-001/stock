"""盘后截面超额收益预测。仅用信号日及以前的特征，按交易日隔离训练、验证和测试。"""
from html import escape
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge

from .data import make_provider
from .timeutil import last_close_time, next_trading_day

# 个股日线因子。尾盘和盘中策略共用这一列，不要把只在本模块生成的情绪列加进来。
FEATURES = ["r1", "r3", "r5", "r20", "volatility", "volume_ratio", "position",
            "gap", "range", "breakout", "liquidity", "relative"]
TECHNICAL = ["macd_dif", "macd_dea", "macd_hist"]
SENTIMENT = ["breadth", "limit_up", "broken",
             "r1_breadth", "volume_breadth", "r1_limit", "volume_limit",
             "r1_broken", "volume_broken"]
# 保留 MODEL_FEATURES 兼容既有测试；截面排序时去掉与 r1 日内秩完全重合的 relative。
MODEL_FEATURES = FEATURES + TECHNICAL
CS_FEATURES = [col for col in MODEL_FEATURES if col != "relative"]
TARGETS = {"风控盈利": "marked_net", "盈利": "marked_net", "收涨": "next_return"}
TARGET_DOWNSIDE = {"风控盈利": 0.5, "盈利": 0.0, "收涨": 0.5}
TARGET_FEATURES = {target: list(CS_FEATURES) for target in TARGETS}
ENSEMBLE_TARGET = "集成"
ENSEMBLE_MODEL = "验证优选合并"
ENSEMBLE_TOP10_MODEL = "验证优选合并(前十)"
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
        raw_data = dict(cfg["data"], cache_dir=str(cache), adjust="")
        raw_provider = make_provider(dict(cfg, data=raw_data))
        raw_provider.daily_batch(pool.index, max_workers=data["max_workers"], progress=progress)
    frames = []
    for code, name in pool.items():
        path = cache / "daily" / f"{code}_qfq.csv"
        if path.exists():
            bars = pd.read_csv(path, parse_dates=["date"])
            frames.append(bars[bars.date <= cutoff].assign(code=code, name=name))
    if not frames:
        raise SystemExit("无日线，请先运行 hot_predict --refresh")
    bars = pd.concat(frames, ignore_index=True).drop_duplicates(["code", "date"])
    bars = attach_raw(bars, cache / "daily")
    counts = bars.groupby("date").size()
    if counts.empty or counts.iloc[-1] < len(pool) * .9:
        raise SystemExit("末日行情覆盖不足 90%，请检查日期或使用 --refresh 更新后重试")
    print(f"末日行情 {counts.index[-1]:%Y-%m-%d}，覆盖 {counts.iloc[-1]}/{len(pool)}")
    return bars


def attach_raw(bars, folder):
    """合并未复权缓存，保留较新文件的重叠日期和各文件独有日期。"""
    frames = []
    folder = Path(folder)
    for code, part in bars.groupby("code", sort=False):
        sources = []
        for path in (folder / f"{code}_raw.csv", folder / f"{code}_none.csv"):
            if not path.exists():
                continue
            raw = pd.read_csv(path, usecols=["date", "high", "close"], parse_dates=["date"])
            raw["source_mtime"] = path.stat().st_mtime_ns
            sources.append(raw)
        if not sources:
            continue
        raw = pd.concat(sources, ignore_index=True).sort_values(["date", "source_mtime"])
        # newer cache wins on overlap, while older-only dates remain available.
        raw = raw.groupby("date", as_index=False)[["high", "close"]].last()
        raw["code"] = code
        frames.append(raw)
    if not frames:
        return bars.assign(raw_high=np.nan, raw_close=np.nan, raw_prev=np.nan, raw_age=np.nan)
    raw = pd.concat(frames, ignore_index=True).sort_values(["code", "date"])
    raw["raw_prev"] = raw.groupby("code").close.shift()
    raw = raw.rename(columns={"high": "raw_high", "close": "raw_close"})
    keep = raw[["code", "date", "raw_high", "raw_close", "raw_prev"]]
    keep = keep.drop_duplicates(["code", "date"], keep="last")
    return bars.merge(keep, on=["code", "date"], how="left")


def add_technical(df):
    """按个股计算价格归一化 MACD（PPO），只用当日及以前的收盘价，消除高价股量纲偏差。"""
    grouped = df.groupby("code", sort=False)
    ema_fast = grouped.close.transform(lambda x: x.ewm(span=12, adjust=False).mean())
    ema_slow = grouped.close.transform(lambda x: x.ewm(span=26, adjust=False).mean())
    df["macd_dif"] = (ema_fast - ema_slow) / df.close
    df["macd_dea"] = df.groupby("code", sort=False).macd_dif.transform(
        lambda x: x.ewm(span=9, adjust=False).mean())
    df["macd_hist"] = 2 * (df.macd_dif - df.macd_dea)
    return df


def limit_up_price(prev, ratio=1.1):
    """涨停价：昨收乘涨跌幅限制后按分四舍五入。"""
    prev_arr = np.asarray(prev, dtype=float)
    cents = np.round(prev_arr * 100)
    price = np.floor(cents * np.asarray(ratio, dtype=float) + .5) / 100
    price[~np.isfinite(prev_arr)] = np.nan
    return price


def add_sentiment(df, prev):
    """用当日已收盘行情计算市场情绪，并与个股涨幅、量比相乘。

    只使用未复权行情。除权日价格基准无法和前复权信号日可靠对齐时，
    不计入涨停和炸板分母。当前缓存没有上市日期，无法可靠识别新股无涨跌幅限制日。
    """
    ratio = np.full(len(df), 1.1)
    if "name" in df.columns:
        ratio = np.where(df.name.astype(str).str.contains("ST", na=False), 1.05, ratio)
    if {"raw_close", "raw_high", "raw_prev"}.issubset(df.columns):
        ref = df.raw_prev.to_numpy(dtype=float)
        close = df.raw_close.to_numpy(dtype=float)
        high = df.raw_high.to_numpy(dtype=float)
        qfq_prev = np.asarray(prev, dtype=float)
        factor = df.close.to_numpy(dtype=float) / close
        factor_prev = qfq_prev / ref
        same_basis = np.isfinite(factor) & np.isfinite(factor_prev) & (
            np.abs(factor - factor_prev) <= 1e-3 * np.abs(factor_prev))
    else:
        # 前复权价格不能作为交易所涨停价的基准。
        ref = np.full(len(df), np.nan)
        close = np.full(len(df), np.nan)
        high = np.full(len(df), np.nan)
        same_basis = np.zeros(len(df), dtype=bool)
    up_px = limit_up_price(ref, ratio)
    finite = same_basis & np.isfinite(up_px)
    sealed = finite & (close + 1e-6 >= up_px)
    touched = finite & (high + 1e-6 >= up_px)
    day = df.day
    df["breadth"] = df.groupby("day").r1.transform(lambda s: np.nanmean(s.to_numpy(dtype=float) > 0))
    known = pd.Series(finite, index=df.index)
    df["limit_data_valid"] = finite
    known_n = known.groupby(day).transform("sum")
    seal_n = pd.Series(sealed, index=df.index).groupby(day).transform("sum")
    touch_n = pd.Series(touched, index=df.index).groupby(day).transform("sum")
    broke_n = pd.Series(touched & ~sealed, index=df.index).groupby(day).transform("sum")
    df["limit_up"] = np.divide(seal_n, known_n, out=np.full(len(df), np.nan), where=known_n.to_numpy() > 0)
    df["broken"] = np.divide(broke_n, touch_n, out=np.zeros(len(df), dtype=float), where=touch_n.to_numpy() > 0)
    df.loc[known_n.eq(0), "broken"] = np.nan
    df["r1_breadth"] = df.r1 * (df.breadth - .5)
    df["volume_breadth"] = df.volume_ratio * df.breadth
    df["r1_limit"] = df.r1 * df.limit_up
    df["volume_limit"] = df.volume_ratio * df.limit_up
    df["r1_broken"] = df.r1 * df.broken
    df["volume_broken"] = df.volume_ratio * df.broken
    return df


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
    add_technical(df)
    add_sentiment(df, prev)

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
    return df[eligible & np.isfinite(df[MODEL_FEATURES]).all(axis=1)].copy(), dates


def cross_sectional_rank(frame, cols):
    """按交易日独立做截面秩归一化到 [-0.5, 0.5]，不跨日泄露且对异常值稳健。"""
    if frame.empty:
        return pd.DataFrame(index=frame.index, columns=cols, dtype=float)
    return frame.groupby("day")[cols].rank(pct=True) - 0.5


def excess_target(frame, key, downside=0.0):
    """截尾并按日去均值后的连续超额收益；downside>0 时对负收益施加非对称惩罚。"""
    clipped = frame[key].clip(-0.10, 0.10)
    if downside:
        clipped = clipped + downside * clipped.clip(upper=0.0)
    return clipped - clipped.groupby(frame["day"]).transform("mean")


def upside_elasticity(frame):
    """偏向近期波动较大、成交活跃且收盘保持正向动能的股票。"""
    cols = ["volatility", "range", "volume_ratio", "r1", "position"]
    ranks = cross_sectional_rank(frame, cols)
    return ranks[cols].sum(axis=1)


def scores(train, sample, target, columns=None, include_baselines=None):
    """拟合截面连续超额收益回归（岭回归 + 正则树模型），并按需输出无参数风控基线。"""
    key = TARGETS[target]
    cols = list(columns or TARGET_FEATURES[target])
    data = train.dropna(subset=[key])
    cols = [col for col in cols if np.isfinite(data[col]).any()]
    data = data[np.isfinite(data[cols]).all(axis=1)]
    if len(data) < 2:
        raise SystemExit("训练样本不足")
    x_train = cross_sectional_rank(data, cols)
    y_train = excess_target(data, key, TARGET_DOWNSIDE[target])
    ready = np.isfinite(sample[cols]).all(axis=1)
    x_sample = cross_sectional_rank(sample.loc[ready], cols)

    result = pd.DataFrame(index=sample.index)
    result["岭回归"] = np.nan
    result["树模型"] = np.nan
    if ready.any():
        alpha = max(10.0, 0.02 * len(data))
        ridge = Ridge(alpha=alpha)
        ridge.fit(x_train, y_train)
        result.loc[ready, "岭回归"] = ridge.predict(x_sample)

        leaf = min(300, max(20, len(data) // 20))
        gbdt = HistGradientBoostingRegressor(
            max_iter=60, max_leaf_nodes=8, min_samples_leaf=leaf,
            l2_regularization=10.0, learning_rate=0.05,
            early_stopping=False, random_state=42,
        )
        gbdt.fit(x_train, y_train)
        result.loc[ready, "树模型"] = gbdt.predict(x_sample)

    if include_baselines is None:
        include_baselines = (target == "风控盈利" and columns is None)
    if include_baselines:
        base_cols = ["r1", "volatility", "range", "volume_ratio", "macd_hist"]
        ranks = cross_sectional_rank(sample, base_cols)
        result["低波缩量"] = -(ranks["volatility"] + ranks["range"] + ranks["volume_ratio"])
        result["短线反转"] = -ranks["r1"]
        result["归一化MACD"] = ranks["macd_hist"]
        result["上行弹性"] = upside_elasticity(sample)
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
    model.fit(train[MODEL_FEATURES], train.next_return)
    return picks(sample, model.predict(sample[MODEL_FEATURES]))


def compare_strength(df, dates):
    """固定规则回放，对比低波缩量、上行弹性与旧版追高波动规则。"""
    end = len(dates) - 1
    records, trades = [], []
    for label, start, stop in [("前段", end-122, end-63), ("近段", end-62, end-3),
                               ("昨日回放", end-1, end-1)]:
        sample = df[df.day.between(start, stop)]
        ranks = sample.groupby("day")[["volatility", "volume_ratio", "range", "r1"]].rank(pct=True)
        vol = ranks.volatility + ranks.volume_ratio
        low_vol = -(ranks.volatility + ranks.range + ranks.volume_ratio)
        elastic = upside_elasticity(sample)
        rising = sample[(sample.r1 > 0) & (sample.volume_ratio > 1) & (sample.position >= .5)]
        score = (vol + ranks.r1 + sample.position) / 4
        for name, part in [("低波缩量", picks(sample, low_vol)),
                           ("原放量波动(反面对照)", picks(sample, vol)),
                           ("上行弹性", picks(sample, elastic)),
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
    """按能带走的收益选择，优先平均净收益，其次低跌停与净胜率。"""
    def num(key):
        value = stats[key]
        return value if np.isfinite(value) else -1e9
    crash = stats.get("收盘近跌停", 0)
    crash = float(crash) if np.isfinite(crash) else 1e9
    return (num("平均净收益%"), -crash, num("净胜率%"))


def select_ensemble_models(valid_results, pool_stats):
    """仅根据验证期表现筛选进入集成的模型：平均净收益跑赢全部候选，且近跌停率不高于全部候选。"""
    pool_net = pool_stats["平均净收益%"]
    pool_crash_rate = pool_stats["收盘近跌停"] / max(pool_stats["可估值"], 1)
    selected = []
    for key, stats in valid_results.items():
        crash_rate = stats["收盘近跌停"] / max(stats["可估值"], 1)
        if (np.isfinite(stats["平均净收益%"]) and stats["平均净收益%"] > pool_net
                and stats["买后缺估值"] == 0 and crash_rate <= pool_crash_rate):
            selected.append(key)
    if not selected and valid_results:
        best = max(valid_results, key=lambda k: prefer(valid_results[k]))
        selected = [best]
    return selected


def ensemble_scores(sample, score_map, selected_keys):
    """对验证期入选模型按交易日截面秩等权平均，避免高波动单模型离群值主导榜单。"""
    if sample.empty or not selected_keys:
        return pd.Series(dtype=float, index=sample.index)
    total = pd.Series(0.0, index=sample.index, dtype=float)
    for key in selected_keys:
        total = total + score_map[key].groupby(sample["day"]).rank(pct=True)
    return total / len(selected_keys)


def evaluate(df, dates):
    end = len(dates) - 1
    test_start = end - 41
    valid_start = test_start - 42
    train = df[df.day < valid_start - 2]
    valid = df[df.day.between(valid_start, test_start - 3)]
    fit = df[df.day < test_start - 2]
    test = df[df.day.between(test_start, end - 2)]
    live = df[df.day == end]
    if df.empty or train.empty:
        raise SystemExit("训练样本不足，请补充验证期开始前的日线")
    if any(len(part.groupby("day")) != size for part, size in [(valid, 40), (test, 40), (live, 1)]):
        raise SystemExit("评估期存在缺失交易日或无可选股票")

    report, details, forecasts = [], [], []
    valid_pool = metrics(valid)
    test_pool = metrics(test)
    valid_score_map, test_score_map, live_score_map = {}, {}, {}
    valid_results = {}

    for target in TARGETS:
        val_cand = scores(train, valid, target)
        results = {name: metrics(picks(valid, val_cand[name])) for name in val_cand}
        winner = max(results, key=lambda k: prefer(results[k]))
        for name, stats in results.items():
            valid_score_map[(target, name)] = val_cand[name]
            valid_results[(target, name)] = stats
            report.append(dict(阶段="验证", 目标=target, 模型=name, **stats))
        test_cand = scores(fit, test, target)
        for name in val_cand:
            test_score_map[(target, name)] = test_cand[name]
            rows = picks(test, test_cand[name])
            if name == winner:
                details.append(rows.assign(目标=target, 模型=name))
            report.append(dict(阶段="测试", 目标=target, 模型=name, **metrics(rows)))
        # 当前预测用已完整结算的历史重新拟合，目标与选模规则保持不变。
        live_cand = scores(df[df.day <= end - 2], live, target)
        for name in val_cand:
            live_score_map[(target, name)] = live_cand[name]
        forecasts.append(picks(live, live_cand[winner]).assign(目标=target, 模型=winner))

    # 严格按验证期筛选入选模型，在验证期与测试期同步回测「验证优选合并」前五与前十。
    selected_keys = select_ensemble_models(valid_results, valid_pool)
    val_ens = ensemble_scores(valid, valid_score_map, selected_keys)
    test_ens = ensemble_scores(test, test_score_map, selected_keys)
    live_ens = ensemble_scores(live, live_score_map, selected_keys)
    for model_label, count in [(ENSEMBLE_MODEL, 5), (ENSEMBLE_TOP10_MODEL, 10)]:
        report.append(dict(阶段="验证", 目标=ENSEMBLE_TARGET, 模型=model_label,
                           **metrics(picks(valid, val_ens, count=count))))
        test_rows = picks(test, test_ens, count=count)
        report.append(dict(阶段="测试", 目标=ENSEMBLE_TARGET, 模型=model_label,
                           **metrics(test_rows)))
        if count == 5:
            details.append(test_rows.assign(目标=ENSEMBLE_TARGET, 模型=model_label))
            forecasts.append(picks(live, live_ens, count=5).assign(
                目标=ENSEMBLE_TARGET, 模型=model_label))

    baseline_low = picks(test, -cross_sectional_rank(test, ["volatility", "range", "volume_ratio"]).sum(axis=1))
    details.append(baseline_low.assign(目标="基准", 模型="低波缩量"))
    report.append(dict(阶段="验证", 目标="基准", 模型="全部候选", **valid_pool))
    report.append(dict(阶段="测试", 目标="基准", 模型="低波缩量", **metrics(baseline_low)))
    report.append(dict(阶段="测试", 目标="基准", 模型="全部候选", **test_pool))

    report_df = pd.DataFrame(report)
    report_df.attrs["selected_models"] = selected_keys
    return report_df, pd.concat(details), pd.concat(forecasts)


def chosen_book(report):
    valid = report[report.阶段 == "验证"]
    allowed = set(TARGETS) | {ENSEMBLE_TARGET}
    picked = report[(report.阶段 == "测试") & report.目标.isin(allowed)
                    & (report.模型 != ENSEMBLE_TOP10_MODEL)]

    def key(row):
        hit = valid[(valid.目标 == row.目标) & (valid.模型 == row.模型)].iloc[0]
        return prefer(hit)

    return max((row for _, row in picked.iterrows()), key=key)


def open_skip_price(close):
    """开盘达到该价时涨幅已到 9.8%，按分向上取到第一个不买价。"""
    threshold = float(close) * (1 + SKIP_OPEN)
    return float(np.ceil(threshold * 100 - 1e-6) / 100)


def observation_list(report, forecasts):
    """先用验证期选定规则，测试期只允许否决。双段均须净收益为正、无缺估值且跑赢同期基准。"""
    book = chosen_book(report)
    checks = report[(report.目标 == book.目标) & (report.模型 == book.模型)]
    if not checks["平均净收益%"].gt(0).all() or checks["买后缺估值"].gt(0).any():
        return forecasts.iloc[:0].copy()
    for stage in ("验证", "测试"):
        pool = report[(report.阶段 == stage) & (report.目标 == "基准") & (report.模型 == "全部候选")]
        stage_row = checks[checks.阶段 == stage]
        if not pool.empty and not stage_row.empty:
            if float(stage_row["平均净收益%"].iloc[0]) <= float(pool["平均净收益%"].iloc[0]):
                return forecasts.iloc[:0].copy()
    return forecasts[(forecasts.目标 == book.目标) & (forecasts.模型 == book.模型)].sort_values("排名")


def risk_label(row, sample):
    """Simple transparent risk flags, not a calibrated probability."""
    vol_rank = (sample.volatility.rank(pct=True).get(row.name, .5)
                if "volatility" in sample else .5)
    flags = [
        row.get("r1", 0) >= .07,
        row.get("r5", 0) <= -.10,
        vol_rank >= .80,
        row.get("volume_ratio", 0) >= 4,
        row.get("gap", 0) >= .05,
    ]
    count = sum(bool(flag) for flag in flags)
    return "高" if count >= 2 else "中" if count == 1 else "低"


def _scale_high(series):
    values = pd.to_numeric(series, errors="coerce")
    finite = values[np.isfinite(values)]
    if finite.empty:
        return pd.Series(0.0, index=series.index)
    lo, hi = float(finite.min()), float(finite.max())
    if hi <= lo:
        return pd.Series(1.0, index=series.index)
    return ((values - lo) / (hi - lo)).fillna(0.0)


def _scale_low(series):
    values = pd.to_numeric(series, errors="coerce")
    finite = values[np.isfinite(values)]
    if finite.empty:
        return pd.Series(0.0, index=series.index)
    lo, hi = float(finite.min()), float(finite.max())
    if hi <= lo:
        return pd.Series(1.0, index=series.index)
    return ((hi - values) / (hi - lo)).fillna(0.0)


def sort_stable(frame, score_col, swing=True):
    """等权打分，综合分高的在前。供 Qlib 与既有排序工具复用。"""
    if frame is None or frame.empty:
        return frame
    ordered = frame.copy()
    parts = [ordered["风险"].map({"低": 1.0, "中": 0.5, "高": 0.0}).fillna(0.0)]
    if swing:
        parts.append(_scale_low(ordered["r1"].abs()))
        if "r5" in ordered:
            parts.append(_scale_low(ordered["r5"].abs()))
    if "支持条件数" in ordered:
        parts.append(_scale_high(ordered["支持条件数"]))
    parts.append(_scale_high(ordered[score_col]))
    win_col = "支持条件平均测试净胜率%"
    if win_col in ordered:
        parts.append(_scale_high(ordered[win_col]))
    ordered["综合分"] = sum(parts) / len(parts) * 100
    ordered = ordered.sort_values(
        ["综合分", score_col, "code"], ascending=[False, False, True])
    return ordered


def all_model_live(df, dates, report, count=10):
    """Rank the top N for every model and objective, plus the validation-selected ensemble."""
    end = len(dates) - 1
    fit = df[df.day <= end - 2]
    live = df[df.day == end]
    rows = []
    live_score_map = {}
    for target in TARGETS:
        ranked = scores(fit, live, target)
        for model_name in ranked.columns:
            live_score_map[(target, model_name)] = ranked[model_name]
            top = picks(live, ranked[model_name], count=count).copy()
            hist = report[(report.阶段 == "测试") & (report.目标 == target)
                          & (report.模型 == model_name)]
            win_rate = float(hist["净胜率%"].iloc[0]) if not hist.empty else np.nan
            valid = report[(report.阶段 == "验证") & (report.目标 == target)
                           & (report.模型 == model_name)]
            valid_rate = float(valid["净胜率%"].iloc[0]) if not valid.empty else np.nan
            top["目标"] = target
            top["模型"] = model_name
            top["测试净胜率%"] = win_rate
            top["验证净胜率%"] = valid_rate
            top["风险"] = [risk_label(row, live) for _, row in top.iterrows()]
            rows.append(top)
    if not rows:
        return pd.DataFrame()
    all_df = pd.concat(rows, ignore_index=True)

    selected_keys = report.attrs.get("selected_models")
    if not selected_keys:
        valid_rows = report[(report.阶段 == "验证") & report.目标.isin(TARGETS)]
        pool_rows = report[(report.阶段 == "验证") & (report.目标 == "基准") & (report.模型 == "全部候选")]
        if not valid_rows.empty and not pool_rows.empty:
            val_dict = {(r.目标, r.模型): r.to_dict() for _, r in valid_rows.iterrows()}
            selected_keys = select_ensemble_models(val_dict, pool_rows.iloc[0].to_dict())
        else:
            selected_keys = list(live_score_map.keys())
    selected_keys = [k for k in selected_keys if k in live_score_map]

    ens = ensemble_scores(live, live_score_map, selected_keys)
    ens_top = picks(live, ens, count=count).copy()
    ens_top["集成排名分"] = (ens_top["score"] * 100).round(2)
    ens_top["风险"] = [risk_label(row, live) for _, row in ens_top.iterrows()]
    # 统计每只入选股在验证优选子模型中的前 50 命中数和平均排名百分位。
    hits = pd.Series(0, index=ens_top.index, dtype=int)
    for key in selected_keys:
        pct = live_score_map[key].rank(pct=True)
        hits = hits + (pct.reindex(ens_top.index) >= 0.95).astype(int)
    ens_top["支持条件数"] = hits.to_numpy()
    ens_top["合并分"] = ens_top["集成排名分"]
    ens_top["入选模型"] = "、".join(f"{t}/{m}" for t, m in selected_keys)
    ens_hist = report[(report.阶段 == "测试") & (report.目标 == ENSEMBLE_TARGET)
                      & (report.模型 == ENSEMBLE_TOP10_MODEL)]
    ens_win = float(ens_hist["净胜率%"].iloc[0]) if not ens_hist.empty else np.nan
    ens_top["支持条件平均测试净胜率%"] = ens_win
    ens_top["综合分"] = ens_top["集成排名分"]
    all_df.attrs["ensemble_top"] = ens_top.reset_index(drop=True)
    all_df.attrs["selected_models"] = selected_keys
    return all_df


def sentiment_walkforward(df, dates, folds=3, window=40):
    """Compare baseline and sentiment feature sets over fully settled rolling windows."""
    end = len(dates) - 3
    first = end - folds * window + 1
    common = CS_FEATURES + SENTIMENT
    results = []
    variants = [
        ("原始截面因子", CS_FEATURES),
        ("全部9个情绪因子", CS_FEATURES + SENTIMENT),
        ("6个个股交互因子", CS_FEATURES + SENTIMENT[3:]),
    ]
    for fold in range(folds):
        start = first + fold * window
        stop = start + window - 1
        train = df[(df.day < start - 2) & df.next_return.notna()]
        sample = df[df.day.between(start, stop)]
        train = train[np.isfinite(train[common]).all(axis=1)]
        sample = sample[np.isfinite(sample[common]).all(axis=1)]
        for target in TARGETS:
            for variant, columns in variants:
                score = scores(train, sample, target, columns, include_baselines=False)["岭回归"]
                stats = metrics(picks(sample, score))
                results.append({
                    "阶段": fold + 1,
                    "起始": dates[start],
                    "结束": dates[stop],
                    "目标": target,
                    "因子方案": variant,
                    **stats,
                })
    return pd.DataFrame(results)


def summarize_sentiment_validation(detail):
    """Summarize fold means and paired net-return deltas against the baseline model."""
    rows = []
    for target, group in detail.groupby("目标", sort=False):
        base = group[group["因子方案"] == "原始截面因子"].set_index("阶段")
        for variant, part in group.groupby("因子方案", sort=False):
            aligned = part.set_index("阶段")
            delta = aligned["平均净收益%"] - base["平均净收益%"]
            rows.append({
                "目标": target,
                "因子方案": variant,
                "次日上涨率%": aligned["次日上涨%"].mean(),
                "平均净收益%": aligned["平均净收益%"].mean(),
                "净收益变化百分点": delta.mean(),
                "净收益改善段数": int(delta.gt(0).sum()),
                "分段数": len(delta),
            })
    return pd.DataFrame(rows)


def unique_model_lists(frame):
    """同一模型的名单完全相同时只保留一份，避免重复计分。"""
    if frame is None or frame.empty or "模型" not in frame.columns or "排名" not in frame.columns:
        return frame
    keys = ["目标", "模型"] if "目标" in frame.columns else ["模型"]
    kept, seen = [], {}
    for key, part in frame.groupby(keys, sort=False):
        model = key[-1]
        signature = tuple(part.sort_values("排名")["code"].astype(str))
        signatures = seen.setdefault(model, set())
        if signature in signatures:
            continue
        signatures.add(signature)
        kept.append(part)
    return pd.concat(kept, ignore_index=True) if kept else frame.iloc[:0]


def merge_rankings(frame, groups, count=10):
    """Borda-style rank merge. Each source list contributes 11-rank points."""
    if frame is None or frame.empty:
        return pd.DataFrame()
    rows = []
    for code, stock in frame.groupby("code", sort=False):
        stock = stock.sort_values("排名")
        points = sum(11 - int(row.排名) for _, row in stock.iterrows())
        sources = list(dict.fromkeys(str(row) for row in stock[groups].itertuples(index=False, name=None)))
        record = stock.iloc[0].to_dict()
        record["合并分"] = points
        record["支持条件数"] = len(sources)
        record["支持条件"] = "、".join(sources)
        if "测试净胜率%" in stock:
            record["支持条件平均测试净胜率%"] = stock["测试净胜率%"].mean()
        rows.append(record)
    result = (pd.DataFrame(rows).sort_values(["合并分", "支持条件数", "code"],
                                             ascending=[False, False, True])
              .head(count).reset_index(drop=True))
    result["排名"] = np.arange(1, len(result) + 1)
    return result


def write_page(path, names, report, bars, dates, comparison, intraday=None, all_ranked=None,
               sentiment_summary=None):
    from .data import market_prefix

    book = chosen_book(report)
    valid_base = report[(report.阶段 == "验证") & (report.目标 == "基准") & (report.模型 == "全部候选")]
    test_base = report[(report.阶段 == "测试") & (report.目标 == "基准") & (report.模型 == "全部候选")]
    valid_base_net = float(valid_base.iloc[0]["平均净收益%"]) if not valid_base.empty else np.nan
    base = test_base.iloc[0]
    test_base_net = float(base["平均净收益%"])
    day = dates[-1]
    link = f'<p><a href="{intraday.name}">盘中观察与五日冲高回放</a></p>' if intraday else ""

    def table_rows(stage, pool_net):
        lines = []
        for _, row in report[report.阶段 == stage].iterrows():
            if row.目标 == "基准":
                continue
            mark = " ✓" if row.目标 == book.目标 and row.模型 == book.模型 else ""
            alpha = row["平均净收益%"] - pool_net if np.isfinite(pool_net) else np.nan
            alpha_text = f"{alpha:+.2f}%" if np.isfinite(alpha) else "—"
            lines.append(
                f"<tr><td>{escape(str(row.目标))}{mark}</td><td>{escape(str(row.模型))}</td>"
                f"<td>{row['涨超5%占比']:.1f}%</td><td>{row['净胜率%']:.1f}%</td>"
                f"<td>{row['平均净收益%']:+.2f}%</td><td>{alpha_text}</td>"
                f"<td>{row['收盘近跌停']:.0f}</td></tr>")
        return lines

    compare = table_rows("验证", valid_base_net)
    held = table_rows("测试", test_base_net)

    ens_top = all_ranked.attrs.get("ensemble_top") if all_ranked is not None else None
    selected_keys = (all_ranked.attrs.get("selected_models") if all_ranked is not None else None) or []
    if ens_top is not None and not ens_top.empty:
        other_top = ens_top.copy()
    else:
        ranked_once = unique_model_lists(all_ranked)
        other_top = merge_rankings(ranked_once, ["目标", "模型"])
        if not other_top.empty:
            other_top = sort_stable(other_top, "合并分", swing=False).reset_index(drop=True)
            other_top["排名"] = np.arange(1, len(other_top) + 1)

    buy_day = pd.Timestamp(next_trading_day(day, 1))
    sell_day = pd.Timestamp(next_trading_day(day, 2))
    actionable = not names.empty

    def format_hint(close):
        skip = open_skip_price(close)
        if actionable:
            return (f"{buy_day:%m月%d日}开盘买；开盘达到{skip:.2f}不买；"
                    f"{sell_day:%m月%d日}收盘卖；不补仓")
        return (f"未过门槛 · 仅观察（参考窗口：{buy_day:%m月%d日}开盘→{sell_day:%m月%d日}收盘，"
                f"9.8%不买价 {skip:.2f}）")

    def candidate_table(frame):
        lines = []
        for rank, (_, item) in enumerate(frame.iterrows(), 1):
            url = f"https://quote.eastmoney.com/{market_prefix(str(item['code']))}{item['code']}.html"
            win_rate = item.get("支持条件平均测试净胜率%", np.nan)
            win_text = f"{win_rate:.1f}%" if np.isfinite(win_rate) else "未单独统计"
            hint = format_hint(item["close"])
            lines.append(f"<tr><td>{rank}</td><td><a href=\"{url}\" target=\"_blank\" "
                f"rel=\"noopener noreferrer\">{escape(str(item['name']))}</a> {item['code']}</td>"
                f"<td>{item['close']:.2f}</td><td>{item['r1']:+.2%}</td><td>{item['r5']:+.2%}</td>"
                f"<td>{int(item['支持条件数'])}</td><td>{item['合并分']:.1f}</td><td>{win_text}</td>"
                f"<td>{escape(str(item['风险']))}</td><td class=\"hint\">{escape(hint)}</td></tr>")
        return ("<section><table><thead><tr><th>排名</th><th>股票</th><th>收盘价</th>"
                "<th>当日涨幅</th><th>近五日涨幅</th><th>优选前5%命中数</th><th>集成排名分</th>"
                "<th>前十测试净胜率</th><th>风险</th>"
                f"<th class=\"hint\">状态与参考</th></tr></thead><tbody>{''.join(lines)}</tbody></table></section>")

    other_table = candidate_table(other_top)
    if not other_top.empty:
        other_top = other_top.copy()
        other_top["买入日"] = buy_day.strftime("%Y-%m-%d")
        other_top["卖出日"] = sell_day.strftime("%Y-%m-%d")
        other_top["提示"] = other_top["close"].map(format_hint)
    other_top.to_csv(path.parent / f"其他条件合并前十_{day:%Y%m%d}.csv", index=False, encoding="utf-8-sig")

    def source_table(frame):
        lines = []
        for _, item in frame.sort_values("排名").iterrows():
            url = f"https://quote.eastmoney.com/{market_prefix(str(item['code']))}{item['code']}.html"
            lines.append(f"<tr><td>{int(item['排名'])}</td><td><a href=\"{url}\" target=\"_blank\" "
                f"rel=\"noopener noreferrer\">{escape(str(item['name']))}</a> {item['code']}</td>"
                f"<td>{item['close']:.2f}</td><td>{item['r1']:+.2%}</td><td>{item['r5']:+.2%}</td>"
                f"<td>{escape(str(item['风险']))}</td></tr>")
        return ("<section><table><thead><tr><th>排名</th><th>股票</th><th>收盘价</th>"
                "<th>当日涨幅</th><th>近五日涨幅</th><th>风险</th></tr></thead>"
                f"<tbody>{''.join(lines)}</tbody></table></section>")

    source_blocks = []
    if all_ranked is not None and not all_ranked.empty:
        for (target, model_name), frame in all_ranked.groupby(["目标", "模型"], sort=False):
            source_blocks.append(f"<h3>{escape(str(target))} / {escape(str(model_name))}</h3>"
                                 + source_table(frame))
    sources = "".join(source_blocks)

    ens_val = report[(report.阶段 == "验证") & (report.目标 == ENSEMBLE_TARGET)
                     & (report.模型 == ENSEMBLE_TOP10_MODEL)]
    ens_test = report[(report.阶段 == "测试") & (report.目标 == ENSEMBLE_TARGET)
                      & (report.模型 == ENSEMBLE_TOP10_MODEL)]
    ens_note = ""
    if not ens_val.empty and not ens_test.empty:
        ev, et = ens_val.iloc[0], ens_test.iloc[0]
        names_str = "、".join(f"{t}/{m}" for t, m in selected_keys)
        ens_note = (
            f"<p><strong>验证优选合并(前十)样本外实测</strong>：入选模型（{escape(names_str)}）均由验证期独立筛出"
            f"（要求平均净收益跑赢全市场且近跌停率不高于全市场）。"
            f"验证期平均净收益 {ev['平均净收益%']:+.2f}%（超额 {ev['平均净收益%'] - valid_base_net:+.2f}%，近跌停 {ev['收盘近跌停']:.0f} 笔）；"
            f"测试期平均净收益 {et['平均净收益%']:+.2f}%（超额 {et['平均净收益%'] - test_base_net:+.2f}%，净胜率 {et['净胜率%']:.1f}%，近跌停 {et['收盘近跌停']:.0f} 笔）。</p>"
        )

    if names.empty:
        watch = ("<aside><strong>当前未通过双段正收益门槛（空仓观察）</strong>：验证期和测试期需同时达到平均净收益为正、"
                 "跑赢全部候选且无缺估值。下表仅用于样本外复盘与研究，不构成买入信号。</aside>")
    else:
        watch = (f"<aside><strong>历史门槛通过</strong>：验证期选出的 {escape(str(book.目标))} / {escape(str(book.模型))} "
                 "在验证期和测试期均保持正平均净收益且跑赢全部候选。历史表现不代表未来收益。</aside>")

    view = comparison[["阶段", "起始", "结束", "模型", "信号数", "次日上涨%", "次日均涨幅%",
                       "盘中达3%占比", "平均净收益%"]]
    strength = view.to_html(index=False, border=0, na_rep="待结算", float_format=lambda x: f"{x:.2f}%")
    sentiment_table = ""
    if sentiment_summary is not None and not sentiment_summary.empty:
        table = sentiment_summary.rename(columns={
            "次日上涨率%": "次日上涨率均值%",
            "平均净收益%": "平均净收益均值%",
            "净收益变化百分点": "相对基础截面因子变化百分点",
        })
        sentiment_table = table.to_html(index=False, border=0,
            formatters={
                "次日上涨率均值%": lambda x: f"{x:.2f}%",
                "平均净收益均值%": lambda x: f"{x:+.2f}%",
                "相对基础截面因子变化百分点": lambda x: f"{x:+.2f}",
            })
    path.write_text(f"""<!doctype html><html lang="zh-CN"><head><meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>HOT · {day:%Y-%m-%d}</title>
<style>
body{{margin:0 auto;padding:32px 5%;max-width:1280px;color:#192929;font:15px/1.65 system-ui,sans-serif;font-variant-numeric:tabular-nums}}
h1{{font-size:26px;margin:18px 0 6px}}p{{margin:6px 0 16px;color:#536064}}table{{width:100%;border-collapse:collapse}}
th,td{{text-align:right;padding:10px 8px;border-bottom:1px solid #dce5e3}}th{{font-size:13px;background:#edf5f3;color:#405d58}}
td:first-child,th:first-child,td:nth-child(2),th:nth-child(2),td:nth-child(6),th:nth-child(6),td:nth-child(7),th:nth-child(7),td:nth-child(8),th:nth-child(8),td.hint,th.hint{{text-align:left}}a{{color:#175ba5}}
.up{{color:#ba3039}}.down{{color:#097653}}section{{overflow:auto;white-space:nowrap}}td.hint{{white-space:normal;min-width:240px}}aside{{border-left:3px solid #c48120;padding:10px 15px;background:#fff9ee;margin:14px 0}}
footer{{font-size:13px;color:#526064;border-top:1px solid #ccd7d6;padding-top:14px}}
</style></head><body>
<h1>{day:%Y 年 %m 月 %d 日}收盘 · 次日观察</h1>
{link}
<h2>候选前十（验证优选集成）</h2>
{watch}
{ens_note}
<p>全部特征按交易日截面秩标准化，MACD 已按收盘价归一化（PPO），目标改为连续截面超额收益回归（风控盈利与收涨对负收益施加 1.5 倍下行惩罚）。
集成排名分 = 验证期入选子模型的截面百分位均值（0–100）；交易日期按 A 股法定休市日历顺推（买入日 {buy_day:%Y-%m-%d}，卖出日 {sell_day:%Y-%m-%d}）。</p>
<h3>验证优选合并前十</h3>
{other_table}
<h2>各模型前十</h2>
<p>下面是合并前的原始单模型名单。已剔除高波动追高反向基线（原「放量波动」「追涨」与「强势&gt;5%」尾部二分类）。</p>
{sources}
<h2>低波缩量、上行弹性与原追高波动规则对比</h2>
<p>按信号日分组，每日最多 5 只。次日涨幅与盘中最高涨幅均以信号日收盘为基准。
净收益按次日开盘模拟买入、再下一交易日收盘估值，扣往返成本 0.2%。昨日回放是事后重算。</p>
<section>{strength}</section>
<h2>情绪因子滚动验证</h2>
<p>使用最近三个各 40 个已结算交易日的样本外窗口，每日取前五名，训练数据只取窗口开始前已结算的样本，底层模型为截面岭回归。</p>
{sentiment_table}
<h2>验证期规则</h2>
<p>打勾的一行是验证期选出的规则。同期全部候选平均净收益 {valid_base_net:+.2f}%。近跌停列统计卖出日收盘跌幅达到 9.8% 的笔数。</p>
<table><thead><tr><th>目标</th><th>模型</th><th>涨超 5%</th><th>净胜率</th><th>平均净收益</th><th>超额净收益</th><th>近跌停</th></tr></thead>
<tbody>{''.join(compare)}</tbody></table>
<h2>测试期规则</h2>
<p>测试期只用于否决名单。同期全部候选净胜率 {base['净胜率%']:.1f}%，平均净收益 {base['平均净收益%']:+.2f}%。</p>
<table><thead><tr><th>目标</th><th>模型</th><th>涨超 5%</th><th>净胜率</th><th>平均净收益</th><th>超额净收益</th><th>近跌停</th></tr></thead>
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
    latest = df[df.day == len(dates) - 1]
    valid_limits = int(latest.limit_data_valid.sum())
    print(f"末日涨停价可核验 {valid_limits}/{len(latest)} 只")
    report, details, forecasts = evaluate(df, dates)
    sentiment_detail = sentiment_walkforward(df, dates)
    sentiment_summary = summarize_sentiment_validation(sentiment_detail)
    all_ranked = all_model_live(df, dates, report, count=10)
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
    sentiment_detail.to_csv(out / f"情绪因子滚动验证_明细_{dates[-1]:%Y%m%d}.csv",
                            index=False, encoding="utf-8-sig")
    sentiment_summary.to_csv(out / f"情绪因子滚动验证_{dates[-1]:%Y%m%d}.csv",
                             index=False, encoding="utf-8-sig")
    rank_cols = ["date", "目标", "模型", "排名", "code", "name", "close", "r1", "r5",
                 "volume_ratio", "验证净胜率%", "测试净胜率%", "风险"]
    all_ranked[rank_cols].rename(columns={
        "date": "信号日", "code": "代码", "name": "名称", "close": "收盘价",
        "r1": "当日涨幅", "r5": "近五日涨幅", "volume_ratio": "量比20",
    }).to_csv(out / f"各模型前十_{dates[-1]:%Y%m%d}.csv", index=False, encoding="utf-8-sig")
    buy_day = pd.Timestamp(next_trading_day(dates[-1], 1))
    page = out / f"次日上涨预测_{buy_day:%Y%m%d}.html"
    from .intraday import MIN_HISTORY
    from .intraday_report import publish
    intraday = None
    if len(dates) - df.day.min() >= MIN_HISTORY:
        intraday = publish(out, bars, df, dates, page, news=getattr(args, "news", False),
                           model=cfg.get("news", {}).get("model", "qwen3.5:latest"),
                           use_qlib=getattr(args, "qlib", False))
    else:
        print("历史长度仅支持原收盘模型，已跳过五日盘中回放。")
    write_page(page, forecasts, report, bars, dates, comparison, intraday, all_ranked,
               sentiment_summary)
    book = chosen_book(report)
    valid = report[(report.阶段 == "验证") & (report.目标 == book.目标) & (report.模型 == book.模型)].iloc[0]
    print(f"选中 {book.目标} / {book.模型}，验证期平均净收益 {valid['平均净收益%']:+.2f}%，"
          f"净胜率 {valid['净胜率%']:.1f}%")
    print(f"测试信号日 {details.date.min():%Y-%m-%d} 至 {details.date.max():%Y-%m-%d}，"
          f"平均净收益 {book['平均净收益%']:+.2f}%，往返成本 {COST:.2%}，近跌停按收盘估值。")
    print("空仓观察，未通过两段检查。" if forecast.empty else forecast.round(4).to_string(index=False))
    print(page)
