import pandas as pd
import pytest

from quant.qlib_model import rank_live, split_history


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


def test_qlib_models_write_separate_current_top_fives():
    sample = pd.DataFrame({"day": 1, "code": [f"{n:06d}" for n in range(10)]})
    lightgbm = pd.Series(range(10), index=sample.index)
    ensemble = pd.Series(range(10, 0, -1), index=sample.index)
    result = rank_live(sample, {"Qlib LightGBM": lightgbm, "DoubleEnsemble": ensemble})
    assert result.groupby("模型").size().to_dict() == {"DoubleEnsemble": 5, "Qlib LightGBM": 5}
    assert set(result[result.模型 == "Qlib LightGBM"].code) == set(sample.tail(5).code)
    assert set(result[result.模型 == "DoubleEnsemble"].code) == set(sample.head(5).code)
