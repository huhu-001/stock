import numpy as np
import pandas as pd
import pytest

from quant.overnight import COST, FACTORS, panel, select, fit, quality


def bars():
    days = pd.bdate_range("2026-01-05", periods=50)
    stamps = [day + pd.Timedelta(minutes=start + n * 15)
              for day in days for start in (570, 780) for n in range(1, 9)]
    c = np.random.default_rng(123).uniform(9.8, 10.2, len(stamps))
    return pd.DataFrame(dict(day=stamps, code="000001", open=c, high=c+.1,
                             low=c-.1, close=c, volume=2000000))


def test_exit_prefers_positive_expectancy():
    early = {"胜率": 0.49, "平均净收益": -0.0006, "最差单笔": -0.08}
    later = {"胜率": 0.47, "平均净收益": 0.005, "最差单笔": -0.09}
    assert quality(later) > quality(early)


def test_signal_cutoff_and_execution():
    x = bars()
    data, dates = panel(x)
    i = 35 * 16
    partial, _ = panel(x.iloc[:i+14])
    pd.testing.assert_series_equal(data.loc[35, FACTORS], partial.loc[35, FACTORS])
    assert pd.isna(partial.loc[35, "net09:45"])
    assert data.loc[35, "net09:45"] == pytest.approx(x.close[i+16]/x.close[i+14]-1-COST)
    x.loc[i+14, "close"] = 12
    changed, _ = panel(x)
    assert pd.isna(changed.loc[35, "net09:45"])
    pd.testing.assert_series_equal(data.loc[35, FACTORS], changed.loc[35, FACTORS])


def test_missing_day_and_weak_breadth():
    x = bars()
    other = x.assign(code="000002")
    data, _ = panel(pd.concat([x.drop(index=range(36*16, 37*16)), other]))
    row = data[(data.code == "000001") & (data.idx == 35)].iloc[0]
    assert pd.isna(row["net10:30"])
    model = fit(data, "10:30")
    assert select(model, data.assign(breadth=.20)).empty


def test_swing_fill_after_trigger():
    x = bars()
    i = 35 * 16
    x.loc[i+14:i+63, "close"] = 10.
    x.loc[i+16, "close"] = 10.3
    x.loc[i+17, "close"] = 10.1
    row = panel(x, swing=True)[0].loc[35]
    assert row["net3日止盈2%"] == pytest.approx(.01-COST)
    assert row["net3日止盈4%"] == pytest.approx(-COST)


def test_swing_expiry():
    x = bars()
    i = 35 * 16
    x.loc[i+14:i+63, "close"] = 10.
    for n in (1, 2, 3):
        x.loc[i+16*n+13, "close"] = 10 + n*.05
    row = panel(x, swing=True)[0].loc[35]
    for n in (1, 2, 3):
        assert row[f"net{n}日止盈2%"] == pytest.approx(n*.005-COST)
