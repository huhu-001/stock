import numpy as np
import pandas as pd
import pytest

from quant.overnight import COST, panel
from quant.rally import RULE, attach_returns


def bars():
    days = pd.bdate_range("2026-01-05", periods=50)
    stamps = [day + pd.Timedelta(minutes=start + n * 15)
              for day in days for start in (570, 780) for n in range(1, 9)]
    c = np.random.default_rng(123).uniform(9.8, 10.2, len(stamps))
    return pd.DataFrame(dict(day=stamps, code="000001", open=c, high=c+.1,
                             low=c-.1, close=c, volume=2000000))


def test_rally_fill_after_trigger():
    x = bars()
    i = 35 * 16
    x.loc[i+14:i+63, "close"] = 10.
    x.loc[i+16, "close"] = 10.3
    x.loc[i+17, "close"] = 10.1
    d, _ = panel(x)
    row = attach_returns(d).loc[35]
    assert row["net" + RULE] == pytest.approx(.01 - COST)


def test_rally_ignores_stop_and_expires():
    x = bars()
    i = 35 * 16
    x.loc[i+14:i+63, "close"] = 10.
    x.loc[i+16:i+28, "close"] = 9.6
    x.loc[i+29, "close"] = 9.7
    d, _ = panel(x)
    row = attach_returns(d).loc[35]
    assert row["net" + RULE] == pytest.approx(9.7 / 10 - 1 - COST)
    assert row["net1日固定"] == pytest.approx(9.7 / 10 - 1 - COST)
