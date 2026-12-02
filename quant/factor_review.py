"""因子命中率复盘：把 data/archive 里每天的 insight.csv（综合评估候选股及其特征）串起来，
用次日的实际涨跌检验各经验因子的方向是否正确，用于校准 insight.score_row 的权重。

这些因子都是「当天快照」数据，此前无法回测；只有等每日归档积累几周后才能这样检验。
方法：对每个因子，比较「命中该信号」的候选股与「未命中」的候选股在次日的平均表现，
看差值的方向是否与打分方向一致。

局限：
- 样本只来自每天进入综合评估的候选股（非全市场），数量少、且已被模型过滤过，存在选择偏差。
- 以选股日收盘价为基准算次日收益，未考虑 14:30 实际成交价与收盘价的差异。
- 因子之间不独立（同一只股可能同时命中多个信号），差值只是单变量的粗检验。
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from .data import BaseProvider, norm_code


# ------------------------------------------------------------------ 工具
def _num(df: pd.DataFrame, col: str) -> pd.Series:
    if col not in df.columns:
        return pd.Series(np.nan, index=df.index)
    return pd.to_numeric(df[col], errors="coerce")


def _eq(df: pd.DataFrame, col: str, val: str) -> pd.Series:
    if col not in df.columns:
        return pd.Series(False, index=df.index)
    return df[col].astype(str).str.strip().eq(val)


def _startswith(df: pd.DataFrame, col: str, prefix: str) -> pd.Series:
    if col not in df.columns:
        return pd.Series(False, index=df.index)
    return df[col].astype(str).str.startswith(prefix)


def _bool(df: pd.DataFrame, col: str) -> pd.Series:
    if col not in df.columns:
        return pd.Series(False, index=df.index)
    s = df[col]
    if pd.api.types.is_bool_dtype(s):
        return s.fillna(False).astype(bool)
    return s.astype(str).str.strip().str.lower().isin(["true", "1", "1.0", "yes"])


# ------------------------------------------------------------------ 因子定义
# 与 insight.score_row 的加减分一一对应。方向 +1=加分项（期望次日正收益），-1=扣分项。
FACTORS: list[tuple[str, int, str]] = [
    ("尾盘急拉", -1, "尾盘形态 == 尾盘急拉"),
    ("放量尾盘跳水", -1, "尾盘形态 以 放量尾盘跳水 开头"),
    ("尾盘跳水", -1, "尾盘形态 == 尾盘跳水"),
    ("尾盘站稳均价线", +1, "尾盘站上均价线比例≥0.6 且 收盘相对均价%≥0"),
    ("大单主动买入为主", +1, "大单主动买占比≥0.6"),
    ("大单主动卖出为主", -1, "大单主动买占比≤0.4"),
    ("主力净流入", +1, "主力净占比%≥5"),
    ("主力大幅净流出", -1, "主力净占比%≤-8"),
    ("超大单+主力共振", +1, "超大单净流入>0 且 主力净占比%>0"),
    ("融资余额增超5%", +1, "融资余额变化%≥5"),
    ("融券余量增超20%", -1, "融券余量变化%≥20"),
    ("异常放量", -1, "量比≥3"),
    ("缩量整理", +1, "量价形态 == 缩量整理"),
    ("放量下跌", -1, "量价形态 == 放量下跌"),
    ("60日低位", +1, "位置 == 低位"),
    ("60日高位", -1, "位置 == 高位"),
    ("机构游资共振", +1, "机构游资共振 == True"),
    ("一家独大", -1, "一家独大 == True"),
    ("龙虎榜净买超5000万", +1, "龙虎榜净买额(万)>5000"),
    ("量化席位", -1, "量化席位 == True"),
    ("机构净卖出", -1, "机构净额(万)<-1000"),
    ("在主线板块", +1, "在主线板块 == True"),
    ("近期回购", +1, "回购 == True"),
    ("均线多头", +1, "趋势 == 多头"),
    ("空头排列", -1, "趋势 == 空头"),
    ("20日跌超20%", -1, "20日涨幅%≤-20"),
]


def _condition(df: pd.DataFrame, name: str) -> pd.Series:
    if name == "尾盘急拉":
        return _eq(df, "尾盘形态", "尾盘急拉")
    if name == "放量尾盘跳水":
        return _startswith(df, "尾盘形态", "放量尾盘跳水")
    if name == "尾盘跳水":
        return _eq(df, "尾盘形态", "尾盘跳水")
    if name == "尾盘站稳均价线":
        return (_num(df, "尾盘站上均价线比例") >= 0.6) & (_num(df, "收盘相对均价%") >= 0)
    if name == "大单主动买入为主":
        return _num(df, "大单主动买占比") >= 0.6
    if name == "大单主动卖出为主":
        return _num(df, "大单主动买占比") <= 0.4
    if name == "主力净流入":
        return _num(df, "主力净占比%") >= 5
    if name == "主力大幅净流出":
        return _num(df, "主力净占比%") <= -8
    if name == "超大单+主力共振":
        return (_num(df, "超大单净流入(万)") > 0) & (_num(df, "主力净占比%") > 0)
    if name == "融资余额增超5%":
        return _num(df, "融资余额变化%") >= 5
    if name == "融券余量增超20%":
        return _num(df, "融券余量变化%") >= 20
    if name == "异常放量":
        return _num(df, "量比") >= 3
    if name == "缩量整理":
        return _eq(df, "量价形态", "缩量整理")
    if name == "放量下跌":
        return _eq(df, "量价形态", "放量下跌")
    if name == "60日低位":
        return _eq(df, "位置", "低位")
    if name == "60日高位":
        return _eq(df, "位置", "高位")
    if name == "机构游资共振":
        return _bool(df, "机构游资共振")
    if name == "一家独大":
        return _bool(df, "一家独大")
    if name == "龙虎榜净买超5000万":
        return _num(df, "龙虎榜净买额(万)") > 5000
    if name == "量化席位":
        return _bool(df, "量化席位")
    if name == "机构净卖出":
        return _num(df, "机构净额(万)") < -1000
    if name == "在主线板块":
        return _bool(df, "在主线板块")
    if name == "近期回购":
        return _bool(df, "回购")
    if name == "均线多头":
        return _eq(df, "趋势", "多头")
    if name == "空头排列":
        return _eq(df, "趋势", "空头")
    if name == "20日跌超20%":
        return _num(df, "20日涨幅%") <= -20
    raise KeyError(name)


# ------------------------------------------------------------------ 主流程
def _forward(df: pd.DataFrame) -> pd.DataFrame:
    c, o, h = df["close"], df["open"], df["high"]
    return pd.DataFrame({
        "ret_open": o.shift(-1) / c - 1,
        "ret_high": h.shift(-1) / c - 1,
        "ret_close": c.shift(-1) / c - 1,
    }, index=df.index)


def factor_review(provider: BaseProvider, archive_dir: Path, days: int | None = None,
                  min_n: int = 3) -> tuple[pd.DataFrame, pd.DataFrame]:
    """扫描 archive_dir/*/insight.csv，检验各因子次日命中率。返回 (汇总表, 命中明细)。"""
    days_dir = sorted(p for p in archive_dir.glob("2*") if p.is_dir())
    if days is not None:
        days_dir = days_dir[-days:]
    rows = []
    for d in days_dir:
        f = d / "insight.csv"
        if not f.exists():
            continue
        df = pd.read_csv(f, dtype={"代码": str}, encoding="utf-8-sig")
        if df.empty:
            continue
        df["日期"] = pd.to_datetime(d.name, format="%Y%m%d")
        rows.append(df)
    if not rows:
        return pd.DataFrame(), pd.DataFrame()
    all_rows = pd.concat(rows, ignore_index=True)
    all_rows["代码"] = all_rows["代码"].map(norm_code)

    print(f"  读取 {len(days_dir)} 个归档日，共 {len(all_rows)} 条候选记录；下载日线…",
          file=sys.stderr, flush=True)
    hist = provider.daily_batch(all_rows["代码"].unique())
    if not hist:
        return pd.DataFrame(), pd.DataFrame()

    fwd = []
    for code, df in hist.items():
        if df is None or len(df) < 2:
            continue
        f = _forward(df)
        f["代码"] = code
        f["日期"] = f.index
        fwd.append(f.reset_index(drop=True))
    fwd = pd.concat(fwd, ignore_index=True)
    m = all_rows.merge(fwd, on=["代码", "日期"], how="inner")
    valid = m[m["ret_close"].notna()].copy()
    print(f"  成功匹配次日收益 {len(valid)} / {len(all_rows)} 条。", file=sys.stderr, flush=True)
    if valid.empty:
        return pd.DataFrame(), pd.DataFrame()

    base_close = valid["ret_close"].mean() * 100
    base_win = (valid["ret_close"] > 0).mean() * 100
    summary_rows, detail_rows = [], []
    for name, direction, desc in FACTORS:
        try:
            mask = _condition(valid, name)
        except Exception:  # noqa: BLE001
            mask = pd.Series(False, index=valid.index)
        hit = valid[mask]
        miss = valid[~mask]
        n = int(hit.shape[0])
        if n == 0:
            summary_rows.append({"因子": name, "方向": "加分" if direction > 0 else "扣分",
                                 "条件": desc, "命中数": 0, "覆盖天数": 0})
            continue
        hit_c, miss_c = hit["ret_close"], miss["ret_close"]
        edge = (hit_c.mean() - miss_c.mean()) * 100
        consistent = (edge > 0) if direction > 0 else (edge < 0)
        summary_rows.append({
            "因子": name, "方向": "加分" if direction > 0 else "扣分", "条件": desc,
            "命中数": n, "覆盖天数": int(hit["日期"].nunique()),
            "命中次日收盘均%": round(hit_c.mean() * 100, 2),
            "未命中次日收盘均%": round(miss_c.mean() * 100, 2),
            "差值%": round(edge, 2),
            "命中次日最高均%": round(hit["ret_high"].mean() * 100, 2),
            "命中收涨占比%": round((hit_c > 0).mean() * 100, 1),
            "方向一致": "符合" if consistent else "相反",
        })
        hit = hit.assign(因子=name)
        detail_rows.append(hit[["日期", "代码", "名称", "因子", "ret_close", "ret_high"]]
                           .rename(columns={"ret_close": "次日收盘%", "ret_high": "次日最高%"}))

    summary = pd.DataFrame(summary_rows)
    detail = pd.concat(detail_rows, ignore_index=True) if detail_rows else pd.DataFrame()
    summary.attrs["base_close"] = base_close
    summary.attrs["base_win"] = base_win
    summary.attrs["n_days"] = len(days_dir)
    summary.attrs["n_valid"] = len(valid)
    if not summary.empty:
        summary = summary.sort_values(["命中数", "差值%"], ascending=[False, False])
    return summary, detail
