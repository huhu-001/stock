import numpy as np
import pandas as pd
import pytest

from quant.hot_predict import COST, FEATURES, evaluate, panel, picks


def history():
    rng = np.random.default_rng(123)
    frames = []
    for i in range(8):
        close = 30 * (1 + rng.uniform(-.07, .07, 230)).cumprod()
        frames.append(pd.DataFrame(dict(code=str(i), date=pd.bdate_range("2025-01-01", periods=230),
                                        open=close*.99, high=close*1.01, low=close*.98, close=close,
                                        volume=10000, amount=2e8)))
    return pd.concat(frames, ignore_index=True)


def test_t_plus_one():
    bars = history()
    data, _ = panel(bars)
    row = data.loc[80]
    assert row.net == pytest.approx(bars.close[82] / bars.open[81] - 1 - COST)
    bars.loc[81, "open"] = bars.close[80] * 1.10
    bars.loc[90, "close"] = bars.close[89] * .9
    changed, _ = panel(bars)
    assert np.isnan(changed.loc[80, "net"])
    assert np.isnan(changed.loc[88, "net"])
    pd.testing.assert_frame_equal(data.loc[:80, FEATURES], changed.loc[:80, FEATURES])
    suspended, _ = panel(bars.drop(81))
    assert np.isnan(suspended.loc[80, "next_return"])
    assert np.isnan(suspended.loc[80, "net"])


def test_holdout_isolation():
    data, dates = panel(history())
    report, details, live = evaluate(data, dates)
    assert len(live) == 10
    assert details.groupby("目标").size().eq(200).all()
    assert details.day.max() == len(dates) - 3
    assert live.net.isna().all()
    data.loc[data.day >= details.day.min(), ["net", "next_return"]] = .08
    other, signals, _ = evaluate(data, dates)
    pd.testing.assert_frame_equal(report[report.阶段 == "验证"], other[other.阶段 == "验证"])
    pd.testing.assert_frame_equal(details[["code", "模型"]], signals[["code", "模型"]])


def test_ranking_per_day():
    data, _ = panel(history())
    top = picks(data, data.r1)
    assert top.groupby("day").size().eq(5).all()
    assert top.groupby("day").r1.apply(lambda r: r.is_monotonic_decreasing).all()
