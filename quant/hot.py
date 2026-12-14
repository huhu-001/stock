"""热门强势选股（独立轨道，与稳健低吸的 tail 互补）：

面向全市场主板（遵守 config.yaml 的 ST/科创/创业/北交过滤，不再局限于中证500），
分两张表输出：
  1. 热门强势 · 可参与 Top N（默认 5 只）：
     大资金深度介入（成交额高）+ 今日强势未封死涨停（尾盘/盘中真买得到）+ 日内承接强
     + 站在 20 日线上方且放量活跃。自动保存 picks_hot_YYYYMMDD.csv，接入次日复盘与竞价验证。
  2. 涨停换手梯队（次日观察，不计入尾盘买入复盘）：
     展示当日主板高标与连板梯队，明确区分「换手板 / 分歧回封 / 一字缩量板(难买)」。

风控：
  - 市场情绪冰点（温度 < min_temp，默认 30）时提示空仓观望，避免接力吃核按钮；
  - 市场情绪过热（温度 ≥ 75）时正常输出，但醒目提示次日高位分歧大面风险；
  - 个股短期连涨过猛（20日涨幅 > 60% 或 RSI6 > 82）会降权并标注高位风险。
"""
from __future__ import annotations

import logging
import sys
from datetime import date
from typing import Callable

import numpy as np
import pandas as pd

from . import plan, tail
from .data import BaseProvider, norm_code
from .monitor import merge_live_bar
from .screener import apply_universe_filters, code_allowed
from .timeutil import is_trading_time, now_cn

log = logging.getLogger(__name__)

HOT_DEFAULTS = {
    "top_n": 5,               # 每日输出几只可参与的热门强势股
    "min_amount": 3e8,        # 最低当日成交额（元）：3 亿以上，聚焦大资金主战场
    "min_price": 3.0,         # 剔除低价微盘风险股
    "pct_min": 3.0,           # 当日涨幅下限 %（确认走强）
    "pct_max": 8.8,           # 当日涨幅上限 %（排除已封死涨停买不进的票）
    "min_pos": 0.60,          # 日内收盘位置下限（排除冲高回落长上影）
    "min_vol_ratio": 1.2,     # 相对 20 日均量倍数下限（需有增量资金）
    "min_turnover": 2.0,      # 换手率下限 %（日线有换手时生效）
    "max_turnover": 50.0,     # 换手率上限 %（避免极端死亡换手）
    "max_r5": 0.35,           # 5 日累计涨幅上限（防连续涨停透支末期接盘）
    "require_uptrend": True,  # 收盘 ≥ MA20 且 MA5 ≥ MA20（不做空头反抽）
    "candidate_pool": 45,     # 初筛取前 N 只拉日线精排（全市场覆盖同时保持速度）
    "min_temp": 30,           # 情绪温度 < 此值（冰点/深低迷）空仓观望
    "ladder_n": 10,           # 涨停梯队展示前 N 只（仅作次日观察）
    "hold_days": 1,           # 热门强势偏短线接力，默认按次日（1日）复盘
}


def params(cfg: dict) -> dict:
    return {**HOT_DEFAULTS, **(cfg.get("hot") or {})}


def hot_sentiment_gate(hp: dict, temp_score) -> str | None:
    """情绪温度判断：低于 min_temp 返回 'cold'（建议空仓），≥75 返回 'overheat_warn'，否则 None。"""
    if temp_score is None or (isinstance(temp_score, float) and np.isnan(temp_score)):
        return None
    try:
        t = float(temp_score)
    except (TypeError, ValueError):
        return None
    mn = hp.get("min_temp")
    if mn is not None and t < float(mn):
        return "cold"
    if t >= 75:
        return "overheat_warn"
    return None


def prescreen_spot(spot: pd.DataFrame, cfg: dict, hp: dict | None = None) -> pd.DataFrame:
    """阶段 1：从全市场快照中按主板规则 + 资金/涨幅/承接初筛热门候选池。"""
    if spot is None or spot.empty:
        return pd.DataFrame()
    hp = hp or params(cfg)
    u = {**cfg["universe"], "min_amount": 0}   # 成交额由 hp["min_amount"] 统一控制
    df = apply_universe_filters(spot, u)
    if df.empty:
        return df

    df = df.copy()
    df["code"] = df["code"].astype(str).map(norm_code)
    for c in ("price", "pct_chg", "high", "low", "amount"):
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna(subset=["price", "pct_chg", "high", "low", "amount"])
    df = df[(df["price"] >= float(hp["min_price"]))
            & (df["amount"] >= float(hp["min_amount"]))
            & df["pct_chg"].between(float(hp["pct_min"]), float(hp["pct_max"]))]
    if df.empty:
        return df

    rng = (df["high"] - df["low"]).replace(0, np.nan)
    df["pos"] = ((df["price"] - df["low"]) / rng).clip(0, 1)
    df = df[df["pos"] >= float(hp["min_pos"])]
    if df.empty:
        return df

    df["_pre"] = (0.55 * df["amount"].rank(pct=True)
                  + 0.35 * df["pct_chg"].rank(pct=True)
                  + 0.10 * df["pos"].rank(pct=True))
    pool_n = max(int(hp.get("candidate_pool", 45)), int(hp.get("top_n", 5)) * 3)
    return df.sort_values("_pre", ascending=False).head(pool_n).drop(columns=["_pre"]).reset_index(drop=True)


def _rsi6(close: pd.Series) -> float:
    d = close.diff()
    up = d.clip(lower=0).ewm(alpha=1 / 6, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / 6, adjust=False).mean().replace(0, np.nan)
    v = float((100 - 100 / (1 + up / dn)).iloc[-1])
    return v if np.isfinite(v) else np.nan


def rank_hot(cand: pd.DataFrame, hist: dict[str, pd.DataFrame], hp: dict,
             asof: date | None = None, hot_sectors: set[str] | None = None,
             industry_map: dict[str, str] | None = None,
             scale_intraday: bool = True) -> pd.DataFrame:
    """阶段 2：结合日线做趋势/放量/换手/连涨精排，输出热门强势打分表。"""
    if cand is None or cand.empty:
        return pd.DataFrame()
    today = pd.Timestamp(asof or now_cn().date())
    frac = tail.elapsed_fraction() if (scale_intraday and is_trading_time()) else 1.0
    hot_sectors = hot_sectors or set()
    industry_map = industry_map or {}

    rows = []
    for _, r in cand.iterrows():
        code = norm_code(r["code"])
        df = hist.get(code)
        if df is None or len(df) < 22:
            continue
        merged = merge_live_bar(df, r, today)
        if len(merged) < 22:
            continue

        c = merged["close"].astype(float)
        v = merged["volume"].astype(float)
        h = merged["high"].astype(float)
        close = float(c.iloc[-1])
        ma5 = float(c.rolling(5).mean().iloc[-1])
        ma10 = float(c.rolling(10).mean().iloc[-1])
        ma20 = float(c.rolling(20).mean().iloc[-1])
        ma60 = float(c.rolling(60).mean().iloc[-1]) if len(c) >= 60 else np.nan

        if hp.get("require_uptrend", True) and not (close >= ma20 and ma5 >= ma20):
            continue

        avg_vol20 = float(v.iloc[-21:-1].mean())
        today_vol = float(v.iloc[-1]) / frac if (merged.index[-1] == today and frac < 1.0) else float(v.iloc[-1])
        vol_ratio = today_vol / avg_vol20 if avg_vol20 > 0 else np.nan
        if pd.notna(vol_ratio) and vol_ratio < float(hp["min_vol_ratio"]):
            continue

        r5 = float(c.iloc[-1] / c.iloc[-6] - 1) if len(c) >= 6 else np.nan
        r20 = float(c.iloc[-1] / c.iloc[-21] - 1) if len(c) >= 21 else np.nan
        if pd.notna(r5) and r5 > float(hp["max_r5"]):
            continue

        turn = np.nan
        if "turnover" in merged.columns and pd.notna(merged["turnover"].iloc[-1]):
            turn = float(merged["turnover"].iloc[-1])
        elif "turnover" in r.index and pd.notna(r["turnover"]):
            turn = float(r["turnover"])
        if pd.notna(turn):
            if turn < float(hp["min_turnover"]) or turn > float(hp["max_turnover"]):
                continue

        rsi6 = _rsi6(c)
        prev_hi20 = float(h.iloc[-21:-1].max())
        break20 = close >= prev_hi20 * 0.99
        trend_up = (ma5 > ma10 > ma20) and (pd.isna(ma60) or close > ma60)
        sec = industry_map.get(code, "")
        in_hot_sec = bool(sec and sec in hot_sectors)

        lv = plan.levels(code, close, merged)
        tags, risks = [], []
        if in_hot_sec:
            tags.append(f"主线:{sec}")
        if trend_up:
            tags.append("多头排列")
        if break20:
            tags.append("20日新高")
        if pd.notna(vol_ratio) and vol_ratio >= 2.0:
            tags.append(f"放量{vol_ratio:.1f}x")
        if pd.notna(turn) and turn >= 25:
            risks.append(f"高换手({turn:.0f}%)")
        if pd.notna(r20) and r20 > 0.60:
            risks.append(f"20日已涨{r20 * 100:.0f}%")
        if pd.notna(rsi6) and rsi6 > 82:
            risks.append(f"RSI超买({rsi6:.0f})")

        rows.append({
            "代码": code,
            "名称": str(r.get("name", "")),
            "现价": round(close, 2),
            "涨幅%": round(float(r["pct_chg"]), 2),
            "成交额(亿)": round(float(r["amount"]) / 1e8, 2),
            "换手%": round(turn, 1) if pd.notna(turn) else np.nan,
            "量比20": round(vol_ratio, 2) if pd.notna(vol_ratio) else np.nan,
            "日内位置": round(float(r["pos"]), 2),
            "5日涨幅%": round(r5 * 100, 1) if pd.notna(r5) else np.nan,
            "20日涨幅%": round(r20 * 100, 1) if pd.notna(r20) else np.nan,
            "RSI6": round(rsi6, 0) if pd.notna(rsi6) else np.nan,
            "明日参考止盈": lv["明日参考止盈"],
            "严格止损": lv["严格止损"],
            "参考买入区间": lv["参考买入区间"],
            "特征": "、".join(tags) if tags else "强势放量",
            "风险提示": "、".join(risks) if risks else "-",
            "_in_hot": in_hot_sec,
            "_r5": r5,
            "_r20": r20,
            "_rsi6": rsi6,
        })

    if not rows:
        return pd.DataFrame()

    out = pd.DataFrame(rows)
    q_amt = out["成交额(亿)"].rank(pct=True)
    q_pct = out["涨幅%"].rank(pct=True)
    q_vol = out["量比20"].fillna(1.5).clip(0, 6).rank(pct=True)
    q_pos = out["日内位置"].rank(pct=True)
    # 5日动量在 +12% 附近得分最高，太弱或已连暴涨过猛适当降权
    q_mom = (1 - (out["_r5"].fillna(0.10) - 0.12).abs() / 0.25).clip(0, 1)

    score = (0.35 * q_amt + 0.25 * q_pct + 0.20 * q_vol + 0.10 * q_pos + 0.10 * q_mom) * 100
    score = score + out["_in_hot"].astype(float) * 5.0
    overheated = (out["_r20"].fillna(0) > 0.60) | (out["_rsi6"].fillna(0) > 82)
    score = score - overheated.astype(float) * 8.0
    out["得分"] = score.clip(0, 100).round(1)

    out = out.sort_values(["得分", "成交额(亿)"], ascending=[False, False]).reset_index(drop=True)
    out = out.head(int(hp["top_n"])).copy()
    out.insert(0, "排名", range(1, len(out) + 1))
    cols = ["排名", "代码", "名称", "现价", "涨幅%", "得分", "成交额(亿)", "换手%", "量比20",
            "明日参考止盈", "严格止损", "参考买入区间", "5日涨幅%", "20日涨幅%", "特征", "风险提示"]
    return out[cols]


def zt_ladder(zt_pool: pd.DataFrame | None, cfg: dict, hp: dict | None = None) -> pd.DataFrame:
    """阶段 3：主板涨停换手梯队（仅作次日竞价/分歧观察，不计入尾盘买入复盘）。"""
    if zt_pool is None or zt_pool.empty:
        return pd.DataFrame()
    hp = hp or params(cfg)
    df = zt_pool.copy()
    if "代码" not in df.columns:
        return pd.DataFrame()
    df["代码"] = df["代码"].astype(str).map(norm_code)
    u = cfg["universe"]
    df = df[df["代码"].map(lambda c: code_allowed(c, u))]
    if "名称" in df.columns:
        df = df[~df["名称"].astype(str).str.contains("ST|退", regex=True)]
    if df.empty:
        return pd.DataFrame()

    for col in ("最新价", "成交额", "换手率", "连板数", "炸板次数"):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    df["成交额(亿)"] = (df["成交额"] / 1e8).round(2) if "成交额" in df.columns else np.nan
    df["连板"] = df["连板数"].fillna(1).astype(int) if "连板数" in df.columns else 1
    df["炸板"] = df["炸板次数"].fillna(0).astype(int) if "炸板次数" in df.columns else 0
    df["换手%"] = df["换手率"].round(1) if "换手率" in df.columns else np.nan

    def _kind(r):
        tv = r["换手%"]
        if pd.notna(tv) and tv < 2.5:
            return "一字/缩量板(难买)"
        if r["炸板"] > 0:
            return "分歧回封"
        return "换手板"

    df["板型"] = df.apply(_kind, axis=1)
    sort_cols = [c for c in ("连板", "成交额(亿)") if c in df.columns]
    df = df.sort_values(sort_cols, ascending=[False] * len(sort_cols)).head(int(hp.get("ladder_n", 10)))

    keep = {"代码": "代码", "名称": "名称", "最新价": "涨停价", "连板": "连板",
            "成交额(亿)": "成交额(亿)", "换手%": "换手%", "炸板": "炸板",
            "所属行业": "板块", "板型": "板型"}
    cols = [k for k in keep if k in df.columns]
    out = df[cols].rename(columns={k: keep[k] for k in cols}).reset_index(drop=True)
    return out


def pick_hot(provider: BaseProvider, cfg: dict, spot: pd.DataFrame | None = None,
             hot_sectors: set[str] | None = None, industry_map: dict[str, str] | None = None,
             progress: Callable[[int, int], None] | None = None,
             hp_override: dict | None = None) -> tuple[pd.DataFrame, dict[str, pd.DataFrame], int]:
    """端到端选出今日热门强势 Top N，返回 (结果表, 日线字典, 初筛候选数)。"""
    hp = {**params(cfg), **(hp_override or {})}
    if spot is None:
        spot = provider.spot()
    cand = prescreen_spot(spot, cfg, hp)
    if cand.empty:
        return pd.DataFrame(), {}, 0
    codes = cand["code"].tolist()
    print(f"  全市场主板初筛命中 {len(codes)} 只强势候选，下载/读取日线精排…",
          file=sys.stderr, flush=True)
    hist = provider.daily_batch(codes, max_workers=int(cfg["data"]["max_workers"]),
                                progress=progress)
    res = rank_hot(cand, hist, hp, hot_sectors=hot_sectors, industry_map=industry_map)
    return res, hist, len(codes)
