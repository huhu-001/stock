import numpy as np
import pandas as pd
import pytest

from quant.hot_predict import COST, FEATURES, chosen_book, evaluate, panel, picks, prefer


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
    tested = report[(report.阶段 == "测试") & (report.目标 == "强势")]
    assert set(tested.模型) == {"逻辑回归", "放量波动", "短线反转", "追涨"}
    assert details.day.max() == len(dates) - 3
    assert live.net.isna().all()
    data.loc[data.day >= details.day.min(), ["net", "next_return"]] = .08
    other, signals, _ = evaluate(data, dates)
    pd.testing.assert_frame_equal(report[report.阶段 == "验证"], other[other.阶段 == "验证"])
    pd.testing.assert_frame_equal(details[["code", "模型"]], signals[["code", "模型"]])


def test_book_follows_validation_average_net():
    report = pd.DataFrame([
        {"阶段": "验证", "目标": "强势", "模型": "逻辑回归", "平均净收益%": 1.05, "净胜率%": 47.9},
        {"阶段": "验证", "目标": "强势", "模型": "放量波动", "平均净收益%": 1.09, "净胜率%": 52.0},
        {"阶段": "验证", "目标": "盈利", "模型": "逻辑回归", "平均净收益%": -0.78, "净胜率%": 41.7},
        {"阶段": "测试", "目标": "强势", "模型": "逻辑回归", "平均净收益%": 1.62, "净胜率%": 51.0},
        {"阶段": "测试", "目标": "强势", "模型": "放量波动", "平均净收益%": 1.02, "净胜率%": 48.5},
        {"阶段": "测试", "目标": "盈利", "模型": "逻辑回归", "平均净收益%": 1.77, "净胜率%": 51.1},
    ])
    book = chosen_book(report)
    assert (book.目标, book.模型) == ("强势", "放量波动")


def test_prefer_average_net_over_rare_hits():
    chase = {"平均净收益%": -1.12, "净胜率%": 40.1, "涨超5%占比": 11.0}
    logit = {"平均净收益%": -0.81, "净胜率%": 42.7, "涨超5%占比": 10.0}
    assert prefer(logit) > prefer(chase)


def test_limit_day_excluded():
    bars = history()
    code = bars.code.iloc[0]
    part = bars[bars.code == code]
    prev, idx = part.index[79], part.index[80]
    day = bars.loc[idx, "date"]
    bars.loc[idx, "close"] = bars.loc[prev, "close"] * 1.10
    data, _ = panel(bars)
    assert not ((data.code == code) & (data.date == day)).any()


def test_ranking_per_day():
    data, _ = panel(history())
    top = picks(data, data.r1)
    assert top.groupby("day").size().eq(5).all()
    assert top.groupby("day").r1.apply(lambda r: r.is_monotonic_decreasing).all()


def test_all_model_live_returns_top_ten_with_test_win_rate_and_risk_labels():
    from quant.hot_predict import all_model_live
    data, dates = panel(history())
    report, _, _ = evaluate(data, dates)
    ranked = all_model_live(data, dates, report, count=10)
    assert set(ranked.模型) == {"逻辑回归", "放量波动", "短线反转", "追涨"}
    assert set(ranked.目标) == {"强势", "盈利"}
    assert ranked.groupby(["目标", "模型"]).size().le(10).all()
    assert ranked["测试净胜率%"].notna().all()
    assert set(ranked.风险) <= {"低", "中", "高"}


def test_identical_target_lists_are_counted_once():
    from quant.hot_predict import merge_rankings, unique_model_lists
    data = pd.DataFrame({
        "code": ["a", "b", "a", "b"],
        "目标": ["强势", "强势", "盈利", "盈利"],
        "模型": ["短线反转"] * 4,
        "排名": [1, 2, 1, 2],
        "close": [10] * 4,
    })
    once = unique_model_lists(data)
    assert len(once) == 2
    merged = merge_rankings(once, ["目标", "模型"], count=2)
    assert merged.iloc[0].code == "a"
    assert merged.iloc[0].合并分 == 10


def test_rank_merge_rewards_consensus_and_limits_to_ten():
    from quant.hot_predict import merge_rankings
    data = pd.DataFrame({
        "code": ["a", "b", "c", "a", "b", "d"],
        "模型": ["m1"]*3 + ["m2"]*3,
        "排名": [1, 2, 3, 2, 1, 3],
        "close": [10]*6,
    })
    merged = merge_rankings(data, ["模型"], count=2)
    assert merged.code.tolist() == ["a", "b"]
    assert merged.支持条件数.tolist() == [2, 2]


def test_limit_loss_counted_in_model_selection():
    from quant.hot_predict import metrics
    bars = history()
    bars.loc[82, "close"] = bars.close[81] * .9
    data, _ = panel(bars)
    trade = data.loc[[80]]
    assert trade.net.isna().all()
    stats = metrics(trade)
    assert stats["收盘近跌停"] == 1
    assert stats["可估值"] == 1
    assert stats["平均净收益%"] == pytest.approx(100 * (bars.close[82] / bars.open[81] - 1 - COST))


def test_strength_replay_does_not_use_future_prices():
    from quant.hot_predict import compare_strength, continuation
    data, dates = panel(history())
    start = len(dates) - 63
    before = continuation(data, start, start + 2)
    assert len(before) and before.r1.gt(0).all()
    data.loc[data.day >= start - 1, "next_return"] = .1
    after = continuation(data, start, start + 2)
    pd.testing.assert_frame_equal(before[["code", "score"]], after[["code", "score"]])
    summary, trades = compare_strength(data, dates)
    assert trades[trades.阶段 == "近段"].day.max() == len(dates) - 4
    assert summary[summary.阶段 == "昨日回放"]["平均净收益%"].isna().all()
    assert trades.groupby(["day", "模型"]).size().le(5).all()


def test_observation_list_can_veto_but_not_reselect():
    from quant.hot_predict import observation_list
    report = pd.DataFrame(dict(阶段=["验证", "验证", "测试", "测试"], 目标="强势",
                               模型=["放量波动", "追涨"] * 2, 买后缺估值=0))
    report["平均净收益%"] = [1., .5, -.5, 2.]
    report["净胜率%"] = 50.
    live = pd.DataFrame(dict(目标=["强势", "强势"], 模型=["放量波动", "追涨"], 排名=[1, 1]))
    assert observation_list(report, live).empty
    report.loc[2, "平均净收益%"] = .1
    assert observation_list(report, live).模型.tolist() == ["放量波动"]
    report.loc[2, "买后缺估值"] = 1
    assert observation_list(report, live).empty
