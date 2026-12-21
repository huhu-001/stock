import pandas as pd
import pytest

from quant.qlib_model import beats_pool, probability_list, rank_live, split_history


def sample_history():
    dates = pd.bdate_range("2026-01-01", periods=40)
    return pd.DataFrame({"day": range(40), "date": dates, "next_up": 1.})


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


def test_qlib_models_write_separate_current_top_tens():
    sample = pd.DataFrame({"day": 1, "code": [f"{n:06d}" for n in range(10)],
                           "r1": .01, "volume_ratio": 1.2, "position": .7,
                           "ma_gap": .02})
    lightgbm = pd.Series([.51 + n*.04 for n in range(10)], index=sample.index)
    ensemble = pd.Series([.87 - n*.04 for n in range(10)], index=sample.index)
    result = rank_live(sample, {"Qlib LightGBM": lightgbm, "DoubleEnsemble": ensemble})
    assert result.groupby("模型").size().to_dict() == {"DoubleEnsemble": 10, "Qlib LightGBM": 10}
    assert result[result.模型 == "Qlib LightGBM"].code.iloc[0] == sample.code.iloc[-1]
    assert result[result.模型 == "DoubleEnsemble"].code.iloc[0] == sample.code.iloc[0]


def test_qlib_rank_keeps_a_down_day_when_its_score_is_highest():
    sample = pd.DataFrame({
        "day": [1, 1, 1], "code": ["000001", "000002", "000003"],
        "r1": [-.02, .05, .01], "volume_ratio": [.4, 2.0, 1.2],
        "position": [.2, .9, .7], "ma_gap": [-.03, .04, .02],
    })
    score = pd.Series([.9, .2, .3], index=sample.index)
    result = rank_live(sample, {"Qlib LightGBM": score})
    assert result.code.iloc[0] == "000001"


def test_qlib_probability_list_puts_the_highest_average_first():
    sample = pd.DataFrame({
        "day": [1, 1, 1], "code": ["000001", "000002", "000003"],
        "r1": [.01, -.02, .03], "r5": [.02, -.01, .04],
        "volume_ratio": [1.1, .8, 1.4], "position": [.6, .3, .7],
        "gap": [0., -.01, .01], "ma_gap": [.01, -.02, .02],
    })
    scores = {
        "Qlib LightGBM": pd.Series([.40, .70, .55], index=sample.index),
        "DoubleEnsemble": pd.Series([.50, .62, .80], index=sample.index),
    }
    result = probability_list(sample, scores, count=2)
    assert result.code.tolist() == ["000002", "000003"]
    assert result.预测概率.min() > .45
    assert result.综合分.is_monotonic_decreasing


def test_qlib_probability_list_does_not_rank_by_risk_alone():
    sample = pd.DataFrame({
        "day": [1, 1], "code": ["000001", "000002"],
        "r1": [.08, .01], "r5": [-.12, .01],
        "volume_ratio": [1.1, 1.0], "position": [.6, .6],
        "gap": [0., 0.], "ma_gap": [.01, .01], "volatility": [.02, .02],
    })
    scores = {
        "Qlib LightGBM": pd.Series([.80, .40], index=sample.index),
        "DoubleEnsemble": pd.Series([.80, .40], index=sample.index),
    }
    result = probability_list(sample, scores, count=2)
    assert result.code.tolist() == ["000002", "000001"]
    assert result.综合分.iloc[0] > result.综合分.iloc[1]


def test_qlib_list_requires_both_models_to_beat_the_pool():
    rows = []
    for phase in ("验证", "测试"):
        for name, selected in (("Qlib LightGBM", 50), ("DoubleEnsemble", 48)):
            rows.append({"阶段": phase, "模型": name, "入选收盘上涨%": selected, "全体收盘上涨%": 45})
    assert beats_pool(pd.DataFrame(rows))
    rows[0]["入选收盘上涨%"] = 45
    assert not beats_pool(pd.DataFrame(rows))
