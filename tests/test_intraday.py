import numpy as np
import pandas as pd
import pytest

from quant import intraday as model
from quant.hot_predict import COST, panel
from quant.intraday_report import execution_summary, trade_gate_passed


def test_trade_gate_requires_positive_results_in_both_held_out_periods():
    good = {"净均值%": .2, "净胜率%": 51}
    assert trade_gate_passed({"验证": good, "测试": good})
    assert not trade_gate_passed({"验证": good, "测试": {"净均值%": -.5, "净胜率%": 55}})
    assert not trade_gate_passed({"验证": good, "测试": {"净均值%": .1, "净胜率%": 50}})
    assert not trade_gate_passed({"验证": good})
    assert not trade_gate_passed({"验证": good, "测试": {"净均值%": float("nan"), "净胜率%": 60}})


def test_execution_summary_names_an_empty_sample_instead_of_printing_nan():
    text = execution_summary({})
    assert "无有效样本" in text
    assert "nan" not in text
    filled = execution_summary({"买入": 276, "净胜率%": 40.942, "净均值%": -0.376, "平均回撤%": -3.421})
    assert "276 笔" in filled
    assert "40.9%" in filled
    assert "nan" not in filled


def example():
    dates = pd.bdate_range("2025-01-01", periods=7)
    bars = pd.DataFrame(dict(code="001201", date=dates, open=10., close=10.,
                             low=9.9, high=10.1, volume=100))
    f = pd.DataFrame(dict(code=["001201"], day=[0], cap=[10.2]))
    return f, bars, dates


def test_buy_peak_is_not_a_sale_and_touch_is_not_a_fill():
    f, bars, dates = example()
    bars.loc[1, "high"] = 11
    bars.loc[2, "high"] = 10.20
    bars.loc[3, ["open", "high", "low"]] = [10.3, 10.4, 9.3]
    path = model.paths(f, bars, dates)
    row = path.iloc[0]
    assert row.buy_peak == pytest.approx(.10)
    assert row.peak1 == pytest.approx(.02)
    assert row.exit_day == 2 and row.exit_price == pytest.approx(10.30)
    assert row.pnl == pytest.approx(.03-COST)
    assert row.draw == pytest.approx(-.01)
    assert model.stats(path)["次日达2%"] == 100


def test_entry_limit_halt_and_limit_down():
    f, bars, dates = example()
    bars.loc[1, ["open", "high"]] = [10.2, 10.4]
    assert model.paths(f.copy(), bars, dates).entry.isna().all()
    bars.loc[1, "open"] = 10
    halted = model.paths(f.copy(), bars.drop(2), dates)
    assert halted.peak1.isna().all() and model.stats(halted)["未估值"] == 1
    bars.loc[6, ["low", "close"]] = 9
    result = model.paths(f.copy(), bars, dates).iloc[0]
    assert result.blocked and result.pnl == pytest.approx(-.1-COST)
    assert result.peak5 == pytest.approx(.01)


def test_qlib_label_uses_only_the_next_close():
    # 第二天收盘没高于信号价时，第三天大涨也不改标签。
    closes = np.array([[99.0, 110.0]])
    assert model.next_close_up(closes, [100]).tolist() == [0.]
    closes[0, 0] = 100.1
    assert model.next_close_up(closes, [100]).tolist() == [1.]
    assert np.isnan(model.next_close_up([[np.nan, 110.0]], [100])[0])


def test_qlib_inputs_use_explicit_volume_and_trend_fields():
    assert "volume_ratio" in model.QLIB_FEATURES
    assert "volume5" in model.QLIB_FEATURES
    assert "volatility" not in model.QLIB_FEATURES
    assert "breadth" in model.QLIB_FEATURES


def test_three_model_borda_merge_rewards_consensus():
    sample = pd.DataFrame({"day": [1]*6, "code": list("abcdef"),
                           "close": [10.]*6, "score": [6, 5, 4, 3, 2, 1]})
    a = model.picks(sample, pd.Series([6, 5, 4, 3, 2, 1]), count=3)
    b = model.picks(sample, pd.Series([5, 6, 4, 2, 3, 1]), count=3)
    c = model.picks(sample, pd.Series([5, 4, 6, 3, 2, 1]), count=3)
    merged = model.merge_top_lists(sample, {"现有推荐": a, "LightGBM": b,
                                            "DoubleEnsemble": c}, count=3)
    assert merged.iloc[0].code == "a"
    assert merged.iloc[0].模型数 == 3
    assert len(merged) == 3


def test_exit_replay_gap_take_profit_and_conservative_double_touch():
    dates = pd.bdate_range("2025-01-01", periods=5)
    rows = pd.DataFrame({"code": ["A", "B"], "date": [dates[0]]*2,
                         "close": [10., 10.]})
    bars = pd.DataFrame([
        ["A", dates[1], 10., 10.1, 9.9, 10.],
        ["A", dates[2], 10., 10.5, 9.9, 10.4],
        ["B", dates[1], 10., 10.1, 9.9, 10.],
        ["B", dates[2], 10., 10.5, 9.6, 10.1],
    ], columns=["code", "date", "open", "high", "low", "close"])
    stats, trades = model.exit_replay(rows, bars, dates)
    assert stats["买入"] == 2
    assert trades.set_index("代码").loc["A", "退出原因"] == "止盈"
    assert trades.set_index("代码").loc["B", "退出原因"] == "同日双触发按止损"
    assert trades.set_index("代码").loc["B", "净收益"] < 0


def test_walk_forward_and_feature_cutoff(monkeypatch):
    rng = np.random.default_rng(10)
    dates = pd.bdate_range("2025-01-01", periods=245)
    frames = []
    for i in range(12):
        c = 20 * (1+rng.uniform(-.02, .02, len(dates))).cumprod()
        frames.append(pd.DataFrame(dict(code=str(i), date=dates, open=c*.995, low=c*.98, high=c*1.02,
                                        close=c, volume=rng.integers(1000, 2000, len(c)), amount=2e8)))
    bars = pd.concat(frames, ignore_index=True)

    def build(x):
        base, d = panel(x)
        return model.prepare(x, base, d)

    full = build(bars)
    partial = build(bars[bars.date <= dates[200]])
    cols = model.INPUTS + model.FACTORS + ["code", "date", "breadth", "cap"]
    pd.testing.assert_frame_equal(full[full.day <= 200][cols].reset_index(drop=True),
                                  partial[cols].reset_index(drop=True))
    rank = model.rank_rules

    def check(train, sample, rules, count=5):
        assert train.day.max()+model.GAP <= sample.day.min()
        return rank(train, sample, rules, count)

    monkeypatch.setattr(model, "rank_rules", check)
    report, history, live, winner = model.evaluate(full, dates)
    assert winner in model.RULES and live.规则.eq(model.EXTRA).all()
    assert len(live) == 5 and live.pnl.isna().all()
    assert history.groupby(["day", "规则"]).size().max() == 5
    test = report[report.阶段 == "测试"]
    assert set(test.规则) == set(model.RULES + [model.POOL, model.EXTRA])
    full.loc[full.date >= test.开始.iloc[0], ["utility", "hit"]] = 0.
    _, changed, _, other = model.evaluate(full, dates)
    assert winner == other
    pd.testing.assert_frame_equal(history[["规则", "date", "code"]], changed[["规则", "date", "code"]])
