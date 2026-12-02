from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from quant.factor_review import FACTORS, factor_review  # noqa: E402


class _FakeProvider:
    def __init__(self, bars: dict[str, pd.DataFrame]):
        self._bars = bars

    def daily_batch(self, codes):
        return {c: self._bars[c] for c in codes if c in self._bars}


def _bars(close_seq):
    dates = pd.to_datetime(["2026-10-19", "2026-10-20", "2026-10-21", "2026-10-22"])
    c = np.asarray(close_seq, dtype=float)
    return pd.DataFrame({"open": c, "high": c * 1.01, "low": c * 0.99, "close": c}, index=dates)


def _insight_rows(day: str) -> pd.DataFrame:
    g_up = 1.05   # 命中加分项的两只：次日 +5%
    g_dn = 0.95   # 命中扣分项的两只：次日 -5%
    rows = []
    for code, g in (("600001", g_up), ("600002", g_up), ("600003", g_dn), ("600004", g_dn)):
        rows.append({
            "代码": code, "名称": f"测试{code}", "现价": 10.0, "涨幅%": 0.0, "模型分": 50,
            "来源模型": "rule", "趋势": "多头" if g == g_up else "空头",
            "20日涨幅%": 0.0, "量比": 1.0, "位置": "低位",
            "量价形态": "缩量整理" if g == g_up else "",
            "尾盘形态": "尾盘平稳", "大单主动买占比": 0.5,
            "主力净占比%": 6.0 if g == g_up else -10.0,
            "超大单净流入(万)": 100.0 if g == g_up else -100.0,
            "融资余额变化%": 10.0 if g == g_up else 0.0,
            "融券余量变化%": 0.0,
            "龙虎榜净买额(万)": 0.0,
            "综合分": 50, "加分项": "", "扣分项": "", "剔除": False,
        })
    df = pd.DataFrame(rows)
    df["日期"] = day  # unused by reader, dropped on load
    return df


def test_factor_review_directions(tmp_path):
    arch = tmp_path / "archive"
    for day in ("20261020", "20261021"):
        d = arch / day
        d.mkdir(parents=True)
        _insight_rows(day).drop(columns=["日期"]).to_csv(d / "insight.csv", index=False,
                                                         encoding="utf-8-sig")
    bars = {
        "600001": _bars([10, 10.5, 11.025, 11.576]),
        "600002": _bars([10, 10.5, 11.025, 11.576]),
        "600003": _bars([10, 9.5, 9.025, 8.574]),
        "600004": _bars([10, 9.5, 9.025, 8.574]),
    }
    summary, detail = factor_review(_FakeProvider(bars), arch, min_n=2)
    assert len(summary) == len(FACTORS)
    row = summary.set_index("因子")
    # 加分项：融资余额增超5% → 次日 +5%，方向符合
    rz = row.loc["融资余额增超5%"]
    assert rz["命中数"] == 4 and abs(rz["差值%"] - 10.0) < 0.1 and rz["方向一致"] == "符合"
    # 扣分项：主力大幅净流出 → 次日 -5%，方向符合（差值为负）
    mf = row.loc["主力大幅净流出"]
    assert mf["命中数"] == 4 and abs(mf["差值%"] + 10.0) < 0.1 and mf["方向一致"] == "符合"
    # 文本因子：缩量整理 命中 4 只、差值正
    sl = row.loc["缩量整理"]
    assert sl["命中数"] == 4 and sl["差值%"] > 0
    # 缺失列：量化席位 未出现在 insight.csv，应优雅降级为 0 命中
    assert row.loc["量化席位"]["命中数"] == 0
    assert summary.attrs["n_valid"] == 8


def test_factor_review_empty_archive(tmp_path):
    arch = tmp_path / "archive"
    arch.mkdir()
    summary, detail = factor_review(_FakeProvider({}), arch)
    assert summary.empty and detail.empty
