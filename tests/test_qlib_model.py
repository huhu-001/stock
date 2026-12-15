import pandas as pd
import pytest

from quant.qlib_model import split_history


def sample_history():
    dates = pd.bdate_range("2026-01-01", periods=40)
    return pd.DataFrame({"day": range(40), "date": dates, "pnl": .01})


def test_qlib_training_validation_and_prediction_are_separated():
    data = sample_history()
    dates = pd.bdate_range("2026-01-01", periods=47)
    sample = pd.DataFrame({"day": [46], "date": [dates[46]]})
    train, valid = split_history(data, sample, gap=6)
    assert valid.day.nunique() == 10
    assert train.day.max() + 6 < valid.day.min()
    assert valid.date.max() < sample.date.min()


def test_qlib_split_rejects_leaking_or_incomplete_history():
    data = sample_history()
    with pytest.raises(ValueError):
        split_history(data, data.iloc[[30]], gap=6)
    with pytest.raises(ValueError):
        split_history(data.iloc[:10], data.iloc[[39]], gap=6)
