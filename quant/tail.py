"""尾盘选股（14:30）：每天给出 10 只候选股，并用历史数据回测、每日复盘。

两个模型，每天都会计算、分别保存与复盘，方便用实盘结果比较：

1) rule  反转规则（默认）
   依据 2025-04 ~ 2026-09 中证500 真实数据的因子检验：下列指标越"强"，次日表现越差
     当日涨幅、K线实体、偏离20日线、20日涨幅、收盘相对均价、近5日放量、换手、波动率、RSI6
   对这 9 个指标做横截面反向排名取平均 → 得分 0~100。

2) ml    每日训练的机器学习模型（HistGradientBoosting）
   每次运行用最近 window 个交易日的数据重新训练：20 个量价特征（横截面排名）
   → 预测次日收益在股票池中的排名。训练只用已完全确定的标签（不偷看未来）。
   在同样数据上的滚动（walk-forward）回测里，它不如反转规则，作为对照观察。

两个模型的回测都只接近股票池平均水平，不能可靠预测次日涨跌，请当作观察名单。
过滤：涨跌停（买不到/卖不掉）、ST、成交额最低的 30%。
"""
from __future__ import annotations

import logging
import re
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from .data import BaseProvider
from .monitor import merge_live_bar
from .screener import _names, _progress, get_spot_safe, resolve_universe
from .timeutil import SESSIONS, is_trading_time, now_cn

log = logging.getLogger(__name__)

MODELS = {"short": "短线五只", "hot": "热门强势", "rule": "反转规则", "pattern": "尾盘回落型", "trend": "趋势回踩",
          "ml": "ML模型", "combo": "综合精选"}

# 短线精选（Top 5 综合配额版）：3 只尾盘回落型（震荡反弹）+ 2 只趋势回踩（上涨顺势），
# 剔除空头排列与高波动、不含 ML/反转，不足时由另一侧顺延补齐。
SHORT_DEFAULTS = {"top_n": 5, "n_pattern": 3, "n_trend": 2, "big_move": 0.03,
                  "take_profit": 0.015, "stop_loss": -0.03, "max_days": 3,   # 仅 exit_returns 工具函数使用
                  "market_drop_5d": -0.03,
                  "hold_days": 2,         # 建议持有交易日数（回测：持有 2 天超额最好、成本摊得最薄）
                  "max_vol_pct": 0.8,     # 剔除 20 日波动率排在池内最高的 (1-x) 股票（控制单票大跌尾部风险）
                  "max_rsi6": 70,         # 剔除 RSI6 超买（>70）。12/08~12/09 实盘超买票次日更容易打止损
                  "max_temp": 75,         # 市场情绪温度 ≥ 此值（过热）→ 空仓。12/08 温度 80.4 次日 3/5 打止损
                  # 以下两个闸门默认关闭：回测显示它们没有预测力，门槛越高收益越差（见 tail --backtest 的持有天数表）
                  "min_p_up_pct": 0.0,    # 概率闸门（相对）：上涨概率需排在池内前 (1-x)；0 = 关闭，0.5 = 高于池中位数
                  "min_pool_edge": None}  # 择时闸门（相对）：全池平均上涨概率 − 训练窗口基准上涨率 < 此值 → 空仓观望；None = 关闭
RISK_NAME = r"ST|退"          # ST、*ST、退市整理股一律剔除

# 尾盘回落型：由 2345 条量价规则的分段检验 + 随机对照总结而来（中证500，2025-12 ~ 2026-10）
# 条件均为当天股票池内的横截面分位（0=最低, 1=最高）
PATTERN = {
    "pos_max": 0.4,            # 收盘在当日高低区间的位置：池内最低的 40%
    "pos_min": 0.08,           # 绝对位置下限：贴死最低点（尾盘砸盘）不选。12/08~12/09 第一名都是收在最低附近、次日更弱
    "pos_target": 0.22,        # 回落适中最好（约当日振幅下 1/5），不再是越接近最低分越高
    "r1_range": (0.2, 0.6),    # 当日涨幅：池内 20%~60% 分位（小跌或平盘，约 -1.8% ~ +0.3%）
    "turn_max": 0.6,           # 换手率：不在最高的 40%
    "vol20_max": 0.8,          # 20日波动率：不在最高的 20%
}


def pullback_score(pos: pd.Series, target: float | None = None,
                   lo: float | None = None, hi: float | None = None) -> pd.Series:
    """回落适中得分（0~100）：pos 靠近 target 最高，贴死最低点或回落到中位都降分。"""
    target = PATTERN["pos_target"] if target is None else target
    lo = PATTERN["pos_min"] if lo is None else lo
    hi = PATTERN["pos_max"] if hi is None else hi
    width = max(target - lo, hi - target) or 1.0
    return ((1 - (pos.astype(float) - target).abs() / width) * 100).clip(0, 100).round(1)


def pattern_score(x: pd.DataFrame) -> pd.Series:
    """满足尾盘回落型条件的行给出得分（回落适中最高，贴死最低点为 NaN）。"""
    g = x.groupby("date")
    q = {f: g[f].rank(pct=True) for f in ("pos", "r1", "turn", "vol20")}
    lo, hi = PATTERN["r1_range"]
    ok = ((q["pos"] <= PATTERN["pos_max"])
          & (x["pos"] >= PATTERN["pos_min"]) & (x["pos"] <= PATTERN["pos_max"])
          & (q["r1"] > lo) & (q["r1"] <= hi)
          & (q["turn"] <= PATTERN["turn_max"]) & (q["vol20"] <= PATTERN["vol20_max"]))
    return pullback_score(x["pos"]).where(ok)

DEFAULTS = {
    "universe": "zz500",       # 选股池：zz500 / hs300 / zz1000 / all / watchlist ...
    "top_n": 10,
    "min_amount_pct": 0.3,     # 剔除成交额最低的 30%
    "cost": 0.0015,            # 回测往返交易成本
    "min_price": 2.0,          # 股价低于 2 元剔除（接近 1 元面值退市线）
    "exclude_downtrend": True, # 反转/综合选股剔除 ma20<ma60 的下跌趋势股（不接飞刀）
    "market_regime": True,     # 按市场状态开关反转模型（见 reversal_regimes）
    "reversal_regimes": [],    # 反转规则允许生效的市场状态（up/flat/down）。默认全部关闭：
                               # 回测显示反转前10在上涨/震荡/下跌市都没有超额收益，且近期持续跑输
    "ml": {
        "window": 120,         # 训练窗口（交易日）
        "retrain_every": 5,    # 回测时每隔几天重新训练（实盘每次运行都重新训练）
        "max_iter": 150, "learning_rate": 0.05, "max_depth": 3, "min_samples_leaf": 200,
    },
}

# 反转因子：数值越小越好（得分取反向排名）
FACTORS = {
    "r1": "当日涨幅", "body": "K线实体", "ma20gap": "偏离20日线", "r20": "20日涨幅",
    "vwapgap": "收盘相对均价", "vr20": "5日/60日量比", "turn": "换手率", "vol20": "20日波动率",
    "rsi6": "RSI6",
}
ML_FEATURES = list(FACTORS) + ["r3", "r5", "r60", "vr", "turn20", "pos", "upper", "lower",
                               "ma60gap", "disthigh", "amt"]


def params(cfg: dict) -> dict:
    user = cfg.get("tail") or {}
    p = {k: user.get(k, v) for k, v in DEFAULTS.items() if k != "ml"}   # 忽略旧版废弃参数
    p["ml"] = {**DEFAULTS["ml"], **(user.get("ml") or {})}
    p["short"] = {**SHORT_DEFAULTS, **(user.get("short") or {})}
    return p


def limit_pct(code: str) -> float:
    return 0.195 if code.startswith(("300", "301", "688")) else 0.097


def elapsed_fraction(dt: datetime | None = None) -> float:
    """当日已交易时间占全天 240 分钟的比例，用于把盘中成交量折算成全天。"""
    dt = dt or now_cn()
    if not is_trading_time(dt):
        return 1.0
    mins = 0.0
    t = dt.hour * 60 + dt.minute
    for s, e in SESSIONS:
        a, b = s.hour * 60 + s.minute, e.hour * 60 + e.minute
        mins += max(0, min(t, b) - a)
    return max(mins / 240, 0.05)


# ----------------------------------------------------------------------------
def stock_features(df: pd.DataFrame, code: str, with_forward: bool = False) -> pd.DataFrame:
    """单只股票逐日特征（最后一行可以是盘中实时K线）。"""
    c, o, h, l, v, a = df["close"], df["open"], df["high"], df["low"], df["volume"], df["amount"]
    f = pd.DataFrame(index=df.index)
    f["code"] = code
    f["close"] = c
    f["r1"] = c.pct_change()
    f["r3"] = c / c.shift(3) - 1
    f["r5"] = c / c.shift(5) - 1
    f["r20"] = c / c.shift(20) - 1
    f["r60"] = c / c.shift(60) - 1
    f["body"] = (c - o) / o
    f["ma20gap"] = c / c.rolling(20).mean() - 1
    f["ma60gap"] = c / c.rolling(60).mean() - 1
    vwap = a / (v * 100)
    vwap = vwap.where((vwap > l * 0.95) & (vwap < h * 1.05))
    f["vwapgap"] = c / vwap - 1
    f["vr"] = v / v.shift().rolling(5).mean()
    f["vr20"] = v.rolling(5).mean() / v.rolling(60).mean()
    f["turn"] = df["turnover"] if "turnover" in df else np.nan
    f["turn20"] = f["turn"].rolling(20).mean()
    f["vol20"] = f["r1"].rolling(20).std()
    rng = (h - l).replace(0, np.nan)
    f["pos"] = (c - l) / rng
    f["upper"] = (h - np.maximum(o, c)) / c
    f["lower"] = (np.minimum(o, c) - l) / c
    f["disthigh"] = c / h.shift().rolling(20).max() - 1
    d = c.diff()
    up = d.clip(lower=0).ewm(alpha=1 / 6, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / 6, adjust=False).mean()
    f["rsi6"] = 100 - 100 / (1 + up / dn.replace(0, np.nan))
    f["amt20"] = a.rolling(20).mean()
    f["amt"] = np.log(f["amt20"])
    f["limit"] = f["r1"].abs() >= limit_pct(code)
    ma5, ma10, ma20, ma60 = (c.rolling(n).mean() for n in (5, 10, 20, 60))
    f["trend_up"] = (ma5 > ma10) & (ma10 > ma20) & (c > ma60)      # 均线多头且站上 60 日线
    f["trend_down"] = (c < ma20) & (ma20 < ma60)                   # 空头排列
    if with_forward:
        for k in (1, 2, 3):
            f[f"o{k}"] = o.shift(-k) / c - 1
            f[f"h{k}"] = h.shift(-k) / c - 1
            f[f"l{k}"] = l.shift(-k) / c - 1
            f[f"c{k}"] = c.shift(-k) / c - 1
        f["ret_open"] = o.shift(-1) / c - 1
        f["ret_high"] = h.shift(-1) / c - 1
        f["ret_close"] = c.shift(-1) / c - 1
        f["ret_2d"] = c.shift(-2) / c - 1
    return f


def tradable(feat: pd.DataFrame, p: dict) -> pd.DataFrame:
    """剔除涨跌停、成交额最低的一部分、因子缺失过多的行。feat 需含 date 列。"""
    x = feat.reset_index(drop=True).dropna(subset=["r1", "amt20"]).copy()
    x = x[~x["limit"]]
    x = x[x["close"] >= p.get("min_price", 2.0)]
    x = x[x.groupby("date")["amt20"].rank(pct=True) > p["min_amount_pct"]]
    x = x[x[list(FACTORS)].notna().sum(axis=1) >= len(FACTORS) - 2]
    return x


def score_cross_section(feat: pd.DataFrame, p: dict) -> pd.DataFrame:
    """反转规则：按日期横截面打分，返回过滤后带 score(0~100) 的数据。"""
    x = tradable(feat, p)
    return _rule_on(x, exclude_downtrend=p.get("exclude_downtrend", True))


# ---------------------------- ML 模型 -------------------------------------
def _require_sklearn():
    try:
        import sklearn  # noqa: F401
    except ImportError as e:
        raise RuntimeError("ML 模型需要 scikit-learn，请执行: pip3 install scikit-learn") from e


def add_ml_columns(x: pd.DataFrame) -> pd.DataFrame:
    """横截面排名特征（-0.5~0.5，缺失填 0）与标签（次日收益在池内的排名）。"""
    k = x.groupby("date")[ML_FEATURES].rank(pct=True) - 0.5
    x = x.copy()
    for f in ML_FEATURES:
        x["k_" + f] = k[f].fillna(0.0)
    if "ret_close" in x:
        x["label"] = x.groupby("date")["ret_close"].rank(pct=True) - 0.5
    return x


def fit_ml(train: pd.DataFrame, mp: dict):
    _require_sklearn()
    from sklearn.ensemble import HistGradientBoostingRegressor
    train = train.dropna(subset=["label"])
    model = HistGradientBoostingRegressor(
        max_iter=int(mp["max_iter"]), learning_rate=float(mp["learning_rate"]),
        max_depth=int(mp["max_depth"]), min_samples_leaf=int(mp["min_samples_leaf"]),
        l2_regularization=1.0, random_state=0)
    model.fit(train[["k_" + f for f in ML_FEATURES]].values, train["label"].values)
    return model


def predict_ml(model, x: pd.DataFrame) -> pd.Series:
    pred = model.predict(x[["k_" + f for f in ML_FEATURES]].values)
    s = pd.Series(pred, index=x.index)
    return (s.groupby(x["date"]).rank(pct=True) * 100).round(1)   # 池内百分位 0~100


def ml_score_today(panel: pd.DataFrame, today, p: dict) -> pd.DataFrame:
    """用 today 之前、标签已完全确定的数据训练，给 today 打分。"""
    mp = p["ml"]
    dates = sorted(panel["date"].unique())
    hist_dates = [d for d in dates if d < today]
    # 最近一个历史日的标签依赖今天的收盘（盘中还没确定），不参与训练
    train_dates = hist_dates[:-1][-int(mp["window"]):]
    if len(train_dates) < 40:
        raise RuntimeError(f"ML 训练数据不足（{len(train_dates)} 天），至少需要 40 个交易日")
    train = panel[panel["date"].isin(train_dates)]
    model = fit_ml(train, mp)
    now = panel[panel["date"] == today].copy()
    now["score"] = predict_ml(model, now)
    return now


def trend_score(x: pd.DataFrame) -> pd.Series:
    """趋势回踩：均线多头、站上 60 日线，今天小幅回落（-3%~+0.5%）且收在当日偏低位置。
    回落适中得分最高（贴死最低点不选）。
    在中证500 数据（2025-12~2026-10）上前后两段次日收益都高于股票池：+0.42% vs +0.21%，-0.06% vs -0.20%。"""
    ok = (x["trend_up"].fillna(False).astype(bool) & x["r1"].between(-0.03, 0.005)
          & x["pos"].between(PATTERN["pos_min"], PATTERN["pos_max"]))
    return pullback_score(x["pos"]).where(ok)


def exit_returns(t: pd.DataFrame, tp: float, sl: float, n: int) -> np.ndarray:
    """模拟止盈/止损/到期卖出。开盘直接越过止盈或止损按开盘价成交；同一天既碰止盈又碰止损时按止损算（保守）。"""
    r = np.full(len(t), np.nan)
    done = np.zeros(len(t), bool)
    for k in range(1, n + 1):
        o, h, l, c = (t[f"{a}{k}"].values for a in ("o", "h", "l", "c"))
        for cond, val in ((o >= tp, o), (o <= sl, o)):
            m = ~done & cond
            r[m] = val[m]
            done |= m
        m = ~done & (l <= sl)
        r[m] = sl
        done |= m
        m = ~done & (h >= tp)
        r[m] = tp
        done |= m
        if k == n:
            m = ~done
            r[m] = c[m]
    return r


def short_rank(x: pd.DataFrame, max_vol_pct: float = 0.8, max_rsi6: float | None = 70) -> pd.Series:
    """短线精选候选得分（0~100）：仅保留满足“尾盘回落型”或“趋势回踩”的标的（优先取回落分，否则取趋势分），
    不再混入 ML/反转得分；剔除高波动，以及 RSI6 超买（默认 >70）。"""
    s = x["s_pat"].astype(float).combine_first(x["s_trend"].astype(float))
    if max_vol_pct and max_vol_pct < 1.0 and "vol20" in x:
        q_vol = x.groupby("date")["vol20"].rank(pct=True)
        s = s.where(q_vol <= max_vol_pct)
    if max_rsi6 is not None and "rsi6" in x:
        s = s.where(x["rsi6"] <= float(max_rsi6))
    return s.round(1)


def sentiment_watch_reason(sp: dict, temp_score) -> str | None:
    """市场情绪过热时返回 'overheat'（应由实盘空仓），否则 None。"""
    mx = sp.get("max_temp")
    if mx is None or temp_score is None or (isinstance(temp_score, float) and np.isnan(temp_score)):
        return None
    try:
        if float(temp_score) >= float(mx):
            return "overheat"
    except (TypeError, ValueError):
        return None
    return None


def select_quota(df: pd.DataFrame, sp: dict) -> pd.DataFrame:
    """按固定配额从候选表中选出最终短线精选：n_pattern 只尾盘回落型 + n_trend 只趋势回踩，
    任一侧不足时由另一侧顺延补齐（总数不超过 top_n），最后按得分降序排列。"""
    if df is None or df.empty:
        return pd.DataFrame() if df is None else df.copy()
    n_pat = int(sp.get("n_pattern", 3))
    n_trd = int(sp.get("n_trend", 2))
    top_n = int(sp.get("top_n", n_pat + n_trd))
    src = df["入选依据"].fillna("") if "入选依据" in df.columns else pd.Series("", index=df.index)
    by_score = df.sort_values("得分", ascending=False)
    pat = by_score[src.reindex(by_score.index).str.contains("回落")].head(n_pat)
    rem = by_score[~by_score["代码"].isin(pat["代码"])]
    trd = rem[src.reindex(rem.index).str.contains("趋势")].head(n_trd)
    picked = pd.concat([pat, trd])
    if len(picked) < top_n:
        rest = by_score[~by_score["代码"].isin(picked["代码"])]
        picked = pd.concat([picked, rest.head(top_n - len(picked))])
    picked = picked.head(top_n).sort_values("得分", ascending=False).reset_index(drop=True)
    picked["排名"] = range(1, len(picked) + 1)
    return picked


def _pick_quota_panel(df: pd.DataFrame, sp: dict) -> pd.DataFrame:
    """回测用按日固定配额选股（与实盘 select_quota 口径一致）：每天 n_pattern 只回落 + n_trend 只趋势。"""
    n_pat = int(sp.get("n_pattern", 3))
    n_trd = int(sp.get("n_trend", 2))
    top_n = int(sp.get("top_n", n_pat + n_trd))
    valid = df.dropna(subset=["s_short"])
    if valid.empty:
        return valid
    parts = []
    for _, gd in valid.groupby("date"):
        a = gd.dropna(subset=["s_pat"]).sort_values("s_pat", ascending=False).head(n_pat)
        rem = gd[~gd["code"].isin(a["code"])]
        b = rem.dropna(subset=["s_trend"]).sort_values("s_trend", ascending=False).head(n_trd)
        c = pd.concat([a, b])
        if len(c) < top_n:
            rest = gd[~gd["code"].isin(c["code"])].sort_values("s_short", ascending=False)
            c = pd.concat([c, rest.head(top_n - len(c))])
        parts.append(c.head(top_n))
    return pd.concat(parts) if parts else valid.iloc[0:0]


PROB_FEATURES = None   # 运行时生成：k_* 量价特征 + 各模型信号


def add_model_signals(x: pd.DataFrame, exclude_downtrend: bool = True) -> pd.DataFrame:
    """把各模型的结果变成特征：反转分（池内排名）、是否满足尾盘回落型 / 趋势回踩条件。"""
    x = x.copy()
    x["f_rule"] = _rule_on(x, exclude_downtrend=exclude_downtrend)["score"] \
        .groupby(x["date"]).rank(pct=True).fillna(0.0)
    x["f_pat"] = pattern_score(x).notna().astype(float)
    x["f_trend"] = trend_score(x).notna().astype(float)
    return x


def prob_features() -> list:
    return ["k_" + f for f in ML_FEATURES] + ["f_rule", "f_pat", "f_trend"]


def fit_prob(train: pd.DataFrame, mp: dict, target: pd.Series):
    """综合概率模型：梯度提升分类器，输出"明天满足 target"的概率。"""
    _require_sklearn()
    from sklearn.ensemble import HistGradientBoostingClassifier
    ok = target.notna()
    m = HistGradientBoostingClassifier(max_iter=int(mp["max_iter"]),
                                       learning_rate=float(mp["learning_rate"]),
                                       max_depth=int(mp["max_depth"]),
                                       min_samples_leaf=int(mp["min_samples_leaf"]),
                                       l2_regularization=1.0, random_state=0)
    m.fit(train.loc[ok, prob_features()].values, target[ok].astype(int).values)
    return m


def _base_rate(tr: pd.DataFrame, exclude_downtrend: bool = True) -> float:
    """训练窗口里个股次日上涨的实际比例（基准率）。模型输出的绝对概率围绕它波动，
    所以“今天整体偏好还是偏差”要和它比，而不是和固定的 50% 比。
    口径要与选股池一致：选股时剔除了下跌趋势股，这里也剔除，否则基准系统性偏高。"""
    if exclude_downtrend and "trend_down" in tr:
        tr = tr[~tr["trend_down"].fillna(False).astype(bool)]
    r = tr["ret_close"].dropna()
    return float((r > 0).mean()) if len(r) else float("nan")


def prob_today(panel: pd.DataFrame, asof, p: dict) -> pd.DataFrame:
    """用 asof 之前、标签已确定的数据训练，返回 asof 当天每只股票：明日上涨概率 p_up、明日大涨概率 p_big。
    base_up 列为训练窗口的基准上涨率（用于相对择时）。"""
    mp, big = p["ml"], p["short"]["big_move"]
    x = add_model_signals(panel, exclude_downtrend=p.get("exclude_downtrend", True))
    dates = sorted(x["date"].unique())
    hist_dates = [d for d in dates if d < asof][:-1][-int(mp["window"]):]
    if len(hist_dates) < 40:
        raise RuntimeError(f"概率模型训练数据不足（{len(hist_dates)} 天）")
    tr = x[x["date"].isin(hist_dates)]
    now = x[x["date"] == asof].copy()
    up = fit_prob(tr, mp, (tr["ret_close"] > 0).where(tr["ret_close"].notna()))
    bigm = fit_prob(tr, mp, (tr["ret_close"] >= big).where(tr["ret_close"].notna()))
    now["p_up"] = up.predict_proba(now[prob_features()].values)[:, 1]
    now["p_big"] = bigm.predict_proba(now[prob_features()].values)[:, 1]
    now["base_up"] = _base_rate(tr, p.get("exclude_downtrend", True))
    return now


def market_5d(panel: pd.DataFrame) -> pd.Series:
    """股票池等权指数的 5 日涨跌（用来判断大盘是否刚经历急跌）。"""
    m = panel.groupby("date")["r1"].mean()
    idx = (1 + m.fillna(0)).cumprod()
    return idx / idx.shift(5) - 1


def reversal_allowed(regime: str, p: dict) -> bool:
    """当前市场状态下反转规则是否计入。market_regime 关闭时不做状态判断、始终允许。"""
    if not p.get("market_regime", True):
        return True
    return regime in set(p.get("reversal_regimes") or [])


def market_regime(panel: pd.DataFrame) -> pd.Series:
    """股票池等权指数的趋势状态，返回 date -> 'up'/'down'/'flat'。

    反转模型在上涨趋势里"越弱越好"的假设失效（动量占优，弱势股持续跑输），
    而在下跌/震荡市里超跌反弹反而更常见，所以识别市场状态用于择时。
    """
    m = panel.groupby("date")["close"].mean().sort_index()
    ma20 = m.rolling(20).mean()
    ma60 = m.rolling(60).mean()
    reg = pd.Series("flat", index=m.index)
    reg[(m > ma20) & (ma20 > ma60)] = "up"
    reg[(m < ma20) & (ma20 < ma60)] = "down"
    return reg


def _tags(r: pd.Series) -> str:
    t = []
    if bool(r.get("trend_up", False)):
        t.append("均线多头")
    elif bool(r.get("trend_down", False)):
        t.append("空头排列")
    if r["r20"] <= -0.08:
        t.append(f"20日回调{r['r20'] * 100:.0f}%")
    elif r["r20"] >= 0.1:
        t.append(f"20日上涨{r['r20'] * 100:.0f}%")
    if r["ma20gap"] < -0.03:
        t.append("低于20日线")
    if r["vr20"] < 0.8:
        t.append("缩量")
    elif r["vr20"] > 1.5:
        t.append("放量")
    if r["vol20"] < 0.02:
        t.append("低波动")
    if r["rsi6"] < 30:
        t.append("RSI超卖")
    elif r["rsi6"] > 70:
        t.append("RSI超买")
    if r["vwapgap"] < -0.005:
        t.append("尾盘弱于均价")
    if r.get("ma60gap", 0) > 0:
        t.append("在60日线上")
    return "、".join(t)


def _format(top: pd.DataFrame, names: dict) -> pd.DataFrame:
    out = []
    for _, r in top.iterrows():
        out.append({"代码": r["code"], "名称": names.get(r["code"], ""),
                    "现价": round(float(r["close"]), 2), "涨幅%": round(float(r["r1"]) * 100, 2),
                    "得分": r["score"], "20日涨幅%": round(float(r["r20"]) * 100, 1),
                    "距20日线%": round(float(r["ma20gap"]) * 100, 1),
                    "换手%": round(float(r["turn"]), 2) if pd.notna(r["turn"]) else None,
                    "特征": _tags(r)})
    res = pd.DataFrame(out)
    if not res.empty:
        res.insert(0, "排名", range(1, len(res) + 1))
    return res


# ----------------------------------------------------------------------------
def pick_live(provider: BaseProvider, cfg: dict, spot: pd.DataFrame | None = None,
              universe: str | None = None, models=("short", "rule", "pattern", "trend", "ml")):
    """实时尾盘选股。返回 ({model: 结果表}, {code: 含实时K线的日线}, {model: 错误信息})。"""
    p = params(cfg)
    universe = universe or p["universe"]
    if spot is None:
        spot = get_spot_safe(provider)   # 失败时退回用缓存的日线收盘数据
    codes = resolve_universe(provider, cfg, universe, spot)
    names = _names(provider, spot)
    if not any(names.get(c) for c in codes[:5]):
        try:
            idx = provider.index_constituents({"zz500": "000905", "hs300": "000300",
                                               "zz1000": "000852"}.get(universe, "000905"))
            names.update(dict(zip(idx["code"], idx["name"])))
        except Exception:  # noqa: BLE001
            pass
    print(f"  选股池 {universe}: {len(codes)} 只，下载/读取日线…", file=sys.stderr, flush=True)
    hist = provider.daily_batch(codes, max_workers=int(cfg["data"]["max_workers"]),
                                progress=_progress)
    today = pd.Timestamp(now_cn().date())
    el = elapsed_fraction()
    sidx = spot.set_index("code") if spot is not None else None
    frames, live_hist = [], {}
    for code, df in hist.items():
        if len(df) < 80:
            continue
        live = df
        if sidx is not None and code in sidx.index:
            live = merge_live_bar(df, sidx.loc[code], today)
            if el < 1 and live.index[-1] == today:   # 盘中成交量/额/换手折算成全天
                for col in ("volume", "amount", "turnover"):
                    if col in live:
                        live.iloc[-1, live.columns.get_loc(col)] /= el
        live_hist[code] = live
        frames.append(stock_features(live, code, with_forward="ml" in models))
    if not frames:
        return {}, {}, {}
    panel = pd.concat(frames)
    panel.index.name = "date"
    panel = panel.reset_index()
    asof = panel["date"].max()                      # 今天（或最近交易日）
    last_dates = panel.groupby("code")["date"].max()
    stale = last_dates[last_dates < asof].index
    if len(stale):
        print(f"  ⚠ {len(stale)} 只股票数据未更新到 {asof:%Y-%m-%d}（停牌或下载失败），已排除",
              file=sys.stderr)
        if len(stale) > len(last_dates) * 0.3:
            raise SystemExit(f"超过 30% 的股票数据不是最新的（{len(stale)}/{len(last_dates)}），"
                             "结果不可靠。请稍后重新运行，或先执行 python3 main.py update -u zz500")
        panel = panel[~panel["code"].isin(stale)]
    risky = [c for c in panel["code"].unique() if re.search(RISK_NAME, str(names.get(c, "")))]
    if risky:
        print(f"  已剔除 ST/退市风险股 {len(risky)} 只", file=sys.stderr)
        panel = panel[~panel["code"].isin(risky)]
    regime = market_regime(panel).get(asof, "flat") if p.get("market_regime", True) else "flat"
    if not reversal_allowed(regime, p):
        print(f"  ⚠ 当前市场状态为 {regime}（等权指数趋势），反转规则已关闭（不计入短线精选，"
              f"反转模型列表为空）。", file=sys.stderr)
    results, errors = {}, {}
    if "ml" in models:
        panel = tradable(panel, p)
        panel = add_ml_columns(panel)
    last = panel[panel["date"] == asof]
    if "short" in models:
        try:
            results["short"], results["_short_info"] = _short_live(panel, last, asof, p, names,
                                                                  "ml" in models, regime=regime)
        except Exception as e:  # noqa: BLE001
            errors["short"] = str(e)
    if "trend" in models:
        base = last if "ml" in models else tradable(last, p)
        sc = base.assign(score=trend_score(base)).dropna(subset=["score"])
        results["trend"] = _format(sc.sort_values("score", ascending=False)
                                   .head(int(p["top_n"])), names)
    if "pattern" in models:
        base = last if "ml" in models else tradable(last, p)
        sc = base.assign(score=pattern_score(base)).dropna(subset=["score"])
        results["pattern"] = _format(sc.sort_values("score", ascending=False)
                                     .head(int(p["top_n"])), names)
    if "rule" in models:
        if not reversal_allowed(regime, p):
            results["rule"] = pd.DataFrame()
        else:
            sc = score_cross_section(last, p) if "ml" not in models else \
                _rule_on(last, exclude_downtrend=p.get("exclude_downtrend", True))
            results["rule"] = _format(sc.sort_values("score", ascending=False)
                                      .head(int(p["top_n"])), names)
    if "ml" in models:
        try:
            sc = ml_score_today(panel, asof, p)
            results["ml"] = _format(sc.sort_values("score", ascending=False)
                                    .head(int(p["top_n"])), names)
        except Exception as e:  # noqa: BLE001
            errors["ml"] = str(e)
    return results, live_hist, errors


def _short_live(panel, last, asof, p, names, with_ml: bool, regime: str = "flat"):
    sp = p["short"]
    base = last if with_ml else tradable(last, p)
    if p.get("exclude_downtrend", True) and "trend_down" in base:
        base = base[~base["trend_down"].fillna(False)]     # 剔除下跌趋势股（不接飞刀）
    x = base.copy()
    x["s_rule"] = _rule_on(x, exclude_downtrend=p.get("exclude_downtrend", True))["score"]
    if not reversal_allowed(regime, p):
        x["s_rule"] = np.nan                              # 当前市场状态下反转规则关闭，不计入
    x["s_pat"] = pattern_score(x)
    x["s_trend"] = trend_score(x)
    x["score"] = short_rank(x, max_vol_pct=float(sp.get("max_vol_pct", 0.8)),
                            max_rsi6=sp.get("max_rsi6", 70))
    x["p_up"] = np.nan
    x["p_big"] = np.nan
    base_up = np.nan
    if with_ml:
        try:
            pr = prob_today(panel, asof, p).set_index("code")
            x["p_up"] = pr["p_up"].reindex(x["code"]).values
            x["p_big"] = pr["p_big"].reindex(x["code"]).values
            base_up = float(pr["base_up"].iloc[0])
        except Exception as e:  # noqa: BLE001
            log.warning("概率模型失败，仅用多模型投票排序: %s", e)
    m5 = float(market_5d(panel).get(asof, np.nan))
    have_p = with_ml and x["p_up"].notna().any()
    pool_p_up = float(x["p_up"].mean()) if have_p else np.nan      # 全池平均上涨概率
    pool_edge = pool_p_up - base_up if have_p else np.nan          # 相对训练窗口基准的偏离
    if with_ml:
        x["p_up_pct"] = x["p_up"].rank(pct=True)   # 在全池内的百分位（非仅候选内）
    valid = x.dropna(subset=["score"])
    # 两侧各留 3 倍候选给风险过滤，防止剔除后配额不足
    pat_buf = valid[valid["s_pat"].notna()].sort_values("s_pat", ascending=False).head(int(sp.get("n_pattern", 3)) * 3)
    trd_buf = valid[valid["s_trend"].notna()].sort_values("s_trend", ascending=False).head(int(sp.get("n_trend", 2)) * 3)
    top = pd.concat([pat_buf, trd_buf]).drop_duplicates(subset=["code"]).sort_values("score", ascending=False)
    edge_min = sp.get("min_pool_edge")
    watch = edge_min is not None and pd.notna(pool_edge) and pool_edge < float(edge_min)
    if with_ml and pd.notna(pool_edge):
        if watch:
            top = top.iloc[0:0]          # 择时闸门（相对）：今天全池上涨概率低于近期基准 → 空仓观望
        elif float(sp.get("min_p_up_pct") or 0) > 0:
            # 概率闸门（相对）：只留上涨概率排在池内前列的票。绝对阈值会随市场基准率漂移，不可靠
            top = top[top["p_up_pct"] >= float(sp["min_p_up_pct"])]
    res = _format(top, names)
    if not res.empty:
        src = []
        for _, r in top.iterrows():
            s = [lab for col, lab in (("s_pat", "回落"), ("s_trend", "趋势")) if pd.notna(r[col])]
            if pd.notna(r["s_rule"]) and r["s_rule"] >= x["s_rule"].quantile(0.8):
                s.append("反转")
            src.append("+".join(s) or "低波低位")
        res["入选依据"] = src
        res.insert(5, f"明日大涨≥{sp['big_move'] * 100:.0f}%概率%", (top["p_big"].values * 100).round(1))
        res.insert(6, "明日上涨概率%", (top["p_up"].values * 100).round(1))
    info = {"market_5d": m5, "ok": pd.notna(m5) and m5 <= sp["market_drop_5d"],
            "pool_p_up": pool_p_up, "base_up": base_up, "pool_edge": pool_edge,
            "watch": bool(watch), "params": sp}
    return res, info


def _next_day_stats(pk: pd.DataFrame, big: float, pct) -> dict:
    return {"出手天数": int(pk["date"].nunique()),
            "次日大涨比例%": pct((pk["ret_close"] >= big).mean()),
            "次日收涨比例%": pct((pk["ret_close"] > 0).mean()),
            "次日收盘平均%": pct(pk["ret_close"].mean()),
            "次日最高平均%": pct(pk["h1"].mean()),
            "次日最高≥3%比例%": pct((pk["h1"] >= 0.03).mean()),
            "次日跌超3%比例%": pct((pk["ret_close"] <= -0.03).mean())}


# (标签, 择时：pool_edge 下限(None=不择时), 概率闸门：池内分位下限, 是否要求满足尾盘回落型)
HOLD_VARIANTS = [
    ("无闸门", None, 0.0, False),
    ("概率前50%", None, 0.5, False),
    ("概率前20%", None, 0.8, False),
    ("概率前10%", None, 0.9, False),
    ("回落型", None, 0.0, True),
    ("回落型+概率前50%", None, 0.5, True),
    ("择时≥-1pt", -0.01, 0.0, False),
    ("择时≥0", 0.0, 0.0, False),
    ("择时≥0+概率前50%", 0.0, 0.5, False),
]


def _hold_stats(pk: pd.DataFrame, pool: pd.DataFrame, k: int, cost: float) -> dict:
    """信号日收盘买入、持有 k 天后收盘卖出；每个信号日一笔往返，成本扣一次。
    资金按 1/k 滚动使用：累计净收益 = 各信号日净收益之和 / k。"""
    col = f"c{k}"
    daily = pk.groupby("date")[col].mean()
    pool_daily = pool.groupby("date")[col].mean().reindex(daily.index)
    net = daily - cost

    def r(v):
        return round(float(v) * 100, 2)

    return {"出手天数": int(len(daily)), "平均毛收益%": r(daily.mean()), "平均净收益%": r(net.mean()),
            "相对股票池超额%": r((daily - pool_daily).mean()), "净收益>0比例%": r((net > 0).mean()),
            "累计净收益%(资金滚动)": r(net.sum() / k)}


def _hold_table(t: pd.DataFrame, sp: dict, cost: float, hold_days=(1, 2, 3)) -> pd.DataFrame:
    """不同持有天数 × 不同闸门/门槛下的净收益，用来判断平均毛收益能否覆盖交易成本。"""
    rows = {}
    for lab, edge, pct_min, need_pat in HOLD_VARIANTS:
        tt = t
        if edge is not None:
            tt = tt[tt["pool_edge"] >= edge]
        if pct_min:
            tt = tt[tt["p_up_pct"] >= pct_min]
        if need_pat:
            tt = tt[tt["s_pat"].notna()]
            pk = tt.dropna(subset=["s_pat"]).sort_values(["date", "s_pat"], ascending=[True, False]) \
                .groupby("date").head(int(sp["top_n"]))
        else:
            pk = _pick_quota_panel(tt, sp)
        if pk.empty:
            continue
        for k in hold_days:
            rows[f"{lab} · 持有{k}天"] = _hold_stats(pk, t, k, cost)
    for k in hold_days:
        rows[f"股票池随机买 · 持有{k}天"] = _hold_stats(t, t, k, cost)
    return pd.DataFrame(rows).T


def _rule_on(x: pd.DataFrame, exclude_downtrend: bool = True) -> pd.DataFrame:
    """对已经过滤过的数据直接计算反转得分。

    exclude_downtrend=True 时，把处于下跌趋势（收盘 < MA20 且 MA20 < MA60）的股票得分置为 NaN，
    让它们从反转名单里剔除——反转模型"越弱越好"的前提是短期超卖后的反弹，而不是一路下跌的飞刀。
    """
    x = x.copy()
    ranks = x.groupby("date")[list(FACTORS)].rank(pct=True)
    x["score"] = ((1 - ranks).mean(axis=1) * 100).round(1)
    if exclude_downtrend and "trend_down" in x:
        x.loc[x["trend_down"].fillna(False).astype(bool), "score"] = np.nan
    return x


# ----------------------------------------------------------------------------
def backtest(provider: BaseProvider, cfg: dict, universe: str | None = None, days: int = 250,
             models=("short", "rule", "pattern", "trend", "ml")):
    """日线回测：以当日收盘价近似 14:30 买入价，每天取得分前 N，统计次日表现。

    ML 模型为滚动（walk-forward）回测：每个测试日只用此前、标签已确定的数据训练。
    返回 (汇总 DataFrame[指标 × 模型], 交易明细, 每日收益 DataFrame)。
    局限：收盘价≠14:30 价格；使用当前指数成分股（幸存者偏差）。
    """
    p = params(cfg)
    universe = universe or p["universe"]
    spot = get_spot_safe(provider)
    codes = resolve_universe(provider, cfg, universe, spot)
    print(f"  回测股票池 {universe}: {len(codes)} 只，最近 {days} 个交易日", file=sys.stderr)
    print("  下载日线（首次较慢，之后读缓存）…", file=sys.stderr, flush=True)
    hist = provider.daily_batch(codes, max_workers=int(cfg["data"]["max_workers"]),
                                progress=_progress)
    frames = [stock_features(df, code, with_forward=True) for code, df in hist.items()
              if len(df) >= 80]
    if not frames:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()
    allf = pd.concat(frames)
    allf.index.name = "date"
    allf = allf.reset_index().dropna(subset=["ret_close"])
    all_dates = sorted(allf["date"].unique())
    pool = tradable(allf, p)
    pool = add_ml_columns(pool) if "ml" in models else pool
    mp = p["ml"]

    test_dates = all_dates[-days:]
    if "ml" in models:
        first = all_dates.index(test_dates[0])
        if first < 42:   # 保证 ML 至少有 40 天训练数据
            test_dates = all_dates[42:]
    test = pool[pool["date"].isin(test_dates)].copy()
    if test.empty:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()

    reg = market_regime(pool)
    scores = {}
    if "rule" in models:
        scores["rule"] = _rule_on(test, exclude_downtrend=p.get("exclude_downtrend", True))["score"]
    if "pattern" in models:
        scores["pattern"] = pattern_score(test)
    if "trend" in models:
        scores["trend"] = trend_score(test)
    if "ml" in models:
        _require_sklearn()
        pred = pd.Series(np.nan, index=test.index)
        didx = {d: i for i, d in enumerate(all_dates)}
        model = None
        print(f"  ML 滚动训练 {len(test_dates)} 个交易日（每 {mp['retrain_every']} 天重训）…",
              file=sys.stderr, flush=True)
        for j, d in enumerate(test_dates):
            i = didx[d]
            if model is None or j % int(mp["retrain_every"]) == 0:
                tr_dates = all_dates[max(0, i - 1 - int(mp["window"])):i - 1]  # 截止 d-2
                model = fit_ml(pool[pool["date"].isin(tr_dates)], mp)
            m = test["date"] == d
            pred[m] = model.predict(test.loc[m, ["k_" + f for f in ML_FEATURES]].values)
        scores["ml"] = pred

    # 反转模型按市场状态分解（未做上涨市抑制，用于验证"上涨市反转不可靠"）
    regime_tbl = None
    if "rule" in scores:
        rr = test.assign(score=scores["rule"]).dropna(subset=["score"])
        rr["市场状态"] = rr["date"].map(reg).map({"up": "上涨市", "down": "下跌市", "flat": "震荡市"})
        pk = rr.sort_values(["date", "score"], ascending=[True, False]).groupby("date") \
            .head(int(p["top_n"]))
        g = pk.groupby("市场状态")
        regime_tbl = pd.DataFrame({
            "样本数": g.size(),
            "次日收盘平均%": g["ret_close"].mean().mul(100).round(2),
            "次日收盘胜率%": g["ret_close"].apply(lambda s: (s > 0).mean() * 100).round(1),
        }).reindex(["上涨市", "震荡市", "下跌市"])
    if p.get("market_regime", True) and "rule" in scores:
        allowed_day = test["date"].map(reg).isin(set(p.get("reversal_regimes") or []))
        scores["rule"] = scores["rule"].where(allowed_day)   # 反转只在允许的市场状态下计入

    bench = test.groupby("date")["ret_close"].mean()
    segs = np.array_split(np.array(sorted(test["date"].unique())), 3)

    def pct(v):
        return round(float(v) * 100, 2)

    summary, curves, trades = {}, {"benchmark": bench}, []
    for m, s in scores.items():
        t = test.assign(score=s).dropna(subset=["score"])
        pk = t.sort_values(["date", "score"], ascending=[True, False]).groupby("date") \
            .head(int(p["top_n"]))
        daily = pk.groupby("date")["ret_close"].mean().reindex(bench.index).fillna(0)
        seg = " | ".join(f"{pct(daily.loc[sd].mean()):+.2f}" for sd in segs)
        summary[MODELS[m]] = {
            "次日开盘平均收益%": pct(pk["ret_open"].mean()),
            "次日最高平均涨幅%": pct(pk["ret_high"].mean()),
            "次日收盘平均收益%": pct(pk["ret_close"].mean()),
            "次日收盘胜率%": pct((pk["ret_close"] > 0).mean()),
            "持有2日平均收益%": pct(pk["ret_2d"].mean()),
            "分段次日均值%(前|中|后)": seg,
            "累计收益%(不计成本)": pct((1 + daily).prod() - 1),
            "累计收益%(扣成本)": pct((1 + daily - p["cost"]).prod() - 1),
        }
        curves[m] = daily - p["cost"]
        trades.append(pk.assign(model=MODELS[m])[["model", "date", "code", "score", "r1", "r20",
                                                  "ret_open", "ret_high", "ret_close",
                                                  "ret_2d"]])
    summary["股票池平均"] = {
        "次日开盘平均收益%": pct(test["ret_open"].mean()),
        "次日最高平均涨幅%": pct(test["ret_high"].mean()),
        "次日收盘平均收益%": pct(test["ret_close"].mean()),
        "次日收盘胜率%": pct((test["ret_close"] > 0).mean()),
        "持有2日平均收益%": pct(test["ret_2d"].mean()),
        "分段次日均值%(前|中|后)": " | ".join(f"{pct(bench.loc[sd].mean()):+.2f}" for sd in segs),
        "累计收益%(不计成本)": pct((1 + bench).prod() - 1),
        "累计收益%(扣成本)": "-",
    }
    # ---- 短线卖法：止盈/止损/最多持有 N 天
    sp = p["short"]
    if all(f"o{k}" in test for k in (1, 2, 3)):
        t = test.dropna(subset=["c3"]).copy()
        if p.get("exclude_downtrend", True) and "trend_down" in t:
            t = t[~t["trend_down"].fillna(False)]     # 剔除下跌趋势股（不接飞刀）
        t["s_rule"] = scores["rule"] if "rule" in scores else np.nan
        if p.get("market_regime", True):
            not_allowed = ~t["date"].map(reg).isin(set(p.get("reversal_regimes") or []))
            t.loc[not_allowed, "s_rule"] = np.nan   # 当前市场状态下反转关闭，不计入
        t["s_pat"] = pattern_score(t)            # 与实盘 _short_live 一致：在剔除空头后的池内计算分位
        t["s_trend"] = scores["trend"] if "trend" in scores else np.nan
        t["s_ml"] = scores["ml"] if "ml" in scores else np.nan
        t["s_short"] = short_rank(t, max_vol_pct=float(sp.get("max_vol_pct", 0.8)),
                                  max_rsi6=sp.get("max_rsi6", 70))
        t["p_up"] = np.nan          # 上涨概率：P(次日收盘 > 0)
        t["p_big"] = np.nan         # 大涨概率：P(次日收盘 ≥ big_move)
        if "ml" in models:
            xs = add_model_signals(pool, exclude_downtrend=p.get("exclude_downtrend", True))
            didx = {d: i for i, d in enumerate(all_dates)}
            up_m = big_m = None
            base_now, base_by_day = np.nan, {}
            big = sp["big_move"]
            print("  概率模型滚动训练（上涨 + 大涨）…", file=sys.stderr, flush=True)
            for j, d in enumerate(sorted(t["date"].unique())):
                i = didx[d]
                if big_m is None or j % int(mp["retrain_every"]) == 0:
                    tr = xs[xs["date"].isin(all_dates[max(0, i - 1 - int(mp["window"])):i - 1])]
                    up_m = fit_prob(tr, mp, (tr["ret_close"] > 0).where(tr["ret_close"].notna()))
                    big_m = fit_prob(tr, mp, (tr["ret_close"] >= big).where(tr["ret_close"].notna()))
                    base_now = _base_rate(tr, p.get("exclude_downtrend", True))
                base_by_day[d] = base_now
                mt, mx = t["date"] == d, xs["date"] == d
                idx = xs.loc[mx, "code"].values
                feat = xs.loc[mx, prob_features()].values
                t.loc[mt, "p_up"] = pd.Series(up_m.predict_proba(feat)[:, 1], index=idx) \
                    .reindex(t.loc[mt, "code"]).values
                t.loc[mt, "p_big"] = pd.Series(big_m.predict_proba(feat)[:, 1], index=idx) \
                    .reindex(t.loc[mt, "code"]).values
            t["s_prob"] = t["p_big"]          # 大涨概率（参考列）
            # 相对择时 / 相对概率闸门所需列（与实盘 _short_live 口径一致）
            t["base_up"] = t["date"].map(base_by_day)
            t["pool_edge"] = t["date"].map(t.groupby("date")["p_up"].mean()) - t["base_up"]
            t["p_up_pct"] = t.groupby("date")["p_up"].rank(pct=True)
            # 校准：预测大涨概率分档 vs 实际大涨比例
            tt = t.dropna(subset=["p_big"])
            bins = pd.qcut(tt["p_big"], 5, duplicates="drop")
            calib = tt.groupby(bins, observed=True).agg(
                预测大涨概率=("p_big", "mean"), 实际大涨比例=("ret_close", lambda s: (s >= big).mean()),
                样本数=("p_big", "size"))
            calib = (calib.assign(预测大涨概率=lambda d: (d["预测大涨概率"] * 100).round(1),
                                  实际大涨比例=lambda d: (d["实际大涨比例"] * 100).round(1))
                     .reset_index(drop=True))
            calib.index = [f"第{i + 1}档(低→高)" for i in range(len(calib))]
            summary["_calib"] = calib
        mk = market_5d(pool)
        t["m5"] = t["date"].map(mk)
        rows = {}
        for col, lab in (("s_short", f"短线精选（{int(sp.get('n_pattern', 3))}回落+{int(sp.get('n_trend', 2))}趋势）"),
                         ("s_prob", "大涨概率模型（参考）"),
                         ("s_pat", "尾盘回落型"), ("s_rule", "反转规则"),
                         ("s_trend", "趋势回踩"), ("s_ml", "ML模型")):
            if col not in t or t[col].isna().all():
                continue
            for gate in (False, True):
                tt = t[t["m5"] <= sp["market_drop_5d"]] if gate else t
                pk = (_pick_quota_panel(tt, sp) if col == "s_short"
                      else tt.dropna(subset=[col]).sort_values(["date", col], ascending=[True, False])
                      .groupby("date").head(int(sp["top_n"])))
                if pk.empty:
                    continue
                rows[lab + ("·大盘急跌后" if gate else "")] = _next_day_stats(pk, sp["big_move"], pct)
        if "ml" in models and t["p_up"].notna().any():
            # 闸门默认关闭；这里用参考值（概率前 50%、择时 ≥0）展示开启后的对照效果
            ref_pct = float(sp.get("min_p_up_pct") or 0.5)
            ref_edge = float(sp["min_pool_edge"]) if sp.get("min_pool_edge") is not None else 0.0
            for gate_name, pool_gate in ((f"短线五只·概率闸门(前{(1 - ref_pct) * 100:.0f}%)", False),
                                         (f"短线五只·概率+择时闸门(≥{ref_edge * 100:+.0f}pt)", True)):
                tt = t
                if pool_gate:
                    tt = tt[tt["pool_edge"] >= ref_edge]   # 相对择时：高于近期基准才出手
                tt = tt[tt["p_up_pct"] >= ref_pct]
                pk = _pick_quota_panel(tt, sp)
                if not pk.empty:
                    rows[gate_name] = _next_day_stats(pk, sp["big_move"], pct)
        rows["股票池随机买"] = _next_day_stats(t, sp["big_move"], pct)
        short_df = pd.DataFrame(rows).T
        short_df.index.name = f"每天前{sp['top_n']}只 · 次日表现（大涨=收盘涨≥{sp['big_move'] * 100:.0f}%）"
        summary["_short"] = short_df
        if "ml" in models and t["p_up"].notna().any():
            hold_df = _hold_table(t, sp, float(p["cost"]))
            hold_df.index.name = (f"持有天数 × 闸门/门槛（每笔往返成本 {p['cost'] * 100:.2f}% 只扣一次；"
                                  f"信号日收盘买入，持有 N 天后收盘卖出）")
            summary["_hold"] = hold_df
    short_tbl = summary.pop("_short", None)
    hold_tbl = summary.pop("_hold", None)
    calib_tbl = summary.pop("_calib", None)
    summary_df = pd.DataFrame(summary)
    summary_df.attrs["short"] = short_tbl
    summary_df.attrs["hold"] = hold_tbl
    summary_df.attrs["calib"] = calib_tbl
    summary_df.attrs["regime"] = regime_tbl
    summary_df.index.name = f"{len(test_dates)}个交易日"
    return summary_df, pd.concat(trades, ignore_index=True), pd.DataFrame(curves)


# ----------------------------------------------------------------------------
def _pick_file(out_dir: str | Path, model: str, day: str) -> Path:
    return Path(out_dir) / "tail_picks" / f"picks_{model}_{day}.csv"


def save_picks(res: pd.DataFrame, out_dir: str | Path, model: str = "rule") -> Path | None:
    if res is None or res.empty:
        return None
    path = _pick_file(out_dir, model, now_cn().strftime("%Y%m%d"))
    path.parent.mkdir(parents=True, exist_ok=True)
    res.to_csv(path, index=False, encoding="utf-8-sig")
    return path


def _list_pick_files(d: Path, model: str) -> list[tuple[pd.Timestamp, Path]]:
    out = []
    for f in d.glob("picks_*.csv"):
        parts = f.stem.split("_")          # picks_rule_20260924 / 旧版 picks_20260924
        m, day = (parts[1], parts[2]) if len(parts) == 3 else ("rule", parts[1])
        if m == model:
            out.append((pd.Timestamp(datetime.strptime(day, "%Y%m%d")), f))
    return sorted(out)


def review(provider: BaseProvider, cfg: dict, spot: pd.DataFrame | None = None,
           max_files: int = 30, model: str = "rule") -> tuple[pd.DataFrame, pd.DataFrame]:
    """复盘历史选股：每期选股在"下一个交易日"的开盘/最高/收盘表现（相对选股价）。"""
    d = Path(cfg["output_dir"]) / "tail_picks"
    today = pd.Timestamp(now_cn().date())
    files = [(day, f) for day, f in _list_pick_files(d, model) if day < today][-max_files:]
    if not files:
        return pd.DataFrame(), pd.DataFrame()
    picks = []
    for day, f in files:
        df = pd.read_csv(f, dtype={"代码": str})
        df["选股日"] = day
        picks.append(df)
    picks = pd.concat(picks, ignore_index=True)
    hist = provider.daily_batch(picks["代码"].unique(),
                                max_workers=int(cfg["data"]["max_workers"]))
    sidx = spot.set_index("code") if spot is not None else None
    hold = max(int(params(cfg)["short"]["hold_days"]), 1)
    hold_col = f"持有{hold}日收盘%"
    rows = []
    for _, r in picks.iterrows():
        code, day = r["代码"], r["选股日"]
        df = hist.get(code)
        if df is None:
            continue
        if sidx is not None and code in sidx.index:
            df = merge_live_bar(df, sidx.loc[code], today)
        after = df[df.index > day]
        if after.empty:
            continue
        nb = after.iloc[0]
        base = float(r["现价"])
        intraday = after.index[0] == today and is_trading_time()
        hold_close = (round((after.iloc[hold - 1]["close"] / base - 1) * 100, 2)
                      if len(after) >= hold else np.nan)       # 持有 hold 日后收盘；还没到期为空
        rows.append({"选股日": day.strftime("%Y-%m-%d"), "代码": code, "名称": r.get("名称", ""),
                     "选股价": base, "得分": r.get("得分"),
                     "次日开盘%": round((nb["open"] / base - 1) * 100, 2),
                     "次日最高%": round((nb["high"] / base - 1) * 100, 2),
                     "次日收盘%": round((nb["close"] / base - 1) * 100, 2),
                     hold_col: hold_close,
                     "状态": "盘中" if intraday else "已收盘"})
    detail = pd.DataFrame(rows)
    if detail.empty:
        return pd.DataFrame(), detail
    g = detail.groupby("选股日")
    summary = pd.DataFrame({
        "只数": g.size(),
        "次日开盘均%": g["次日开盘%"].mean().round(2),
        "次日最高均%": g["次日最高%"].mean().round(2),
        "次日收盘均%": g["次日收盘%"].mean().round(2),
        "收盘上涨占比%": (g["次日收盘%"].apply(lambda s: (s > 0).mean()) * 100).round(0),
        **({f"{hold_col}均": g[hold_col].mean().round(2)} if hold > 1 else {}),
        "状态": g["状态"].first(),
    }).reset_index()
    return summary, detail
