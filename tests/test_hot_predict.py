import numpy as np
import pandas as pd
import pytest

from quant.hot_predict import (COST, MODEL_FEATURES, add_sentiment, attach_raw, chosen_book,
                               evaluate, limit_up_price, merge_rankings, panel, picks, prefer)


def history():
    rng = np.random.default_rng(123)
    frames = []
    for i in range(8):
        close = 30 * (1 + rng.uniform(-.07, .07, 230)).cumprod()
        frames.append(pd.DataFrame(dict(code=str(i), date=pd.bdate_range("2025-01-01", periods=230),
                                        open=close*.99, high=close*1.01, low=close*.98, close=close,
                                        volume=10000, amount=2e8)))
    return pd.concat(frames, ignore_index=True)


def test_macd_uses_only_current_and_past_bars():
    bars = history()
    data, _ = panel(bars)
    assert data[["macd_dif", "macd_dea", "macd_hist"]].notna().all().all()
    assert "kdj_j" not in data.columns
    bars.loc[81, "close"] = bars.close[81] * 1.05
    changed, _ = panel(bars)
    cols = ["macd_dif", "macd_dea", "macd_hist"]
    pd.testing.assert_frame_equal(data.loc[:80, cols], changed.loc[:80, cols])


def test_macd_is_price_scale_invariant():
    bars = history()
    scaled = bars.copy()
    for col in ("open", "high", "low", "close"):
        scaled[col] = scaled[col] * 10.0
    a, _ = panel(bars)
    b, _ = panel(scaled)
    cols = ["macd_dif", "macd_dea", "macd_hist"]
    pd.testing.assert_frame_equal(a[cols].reset_index(drop=True), b[cols].reset_index(drop=True))


def test_next_trading_day_skips_cn_holidays():
    from datetime import date
    from quant.timeutil import next_trading_day
    assert next_trading_day(date(2026, 12, 30), 1) == date(2026, 12, 31)
    assert next_trading_day(date(2026, 12, 30), 2) == date(2027, 1, 4)
    assert next_trading_day(date(2026, 9, 30), 1) == date(2026, 10, 8)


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
    pd.testing.assert_frame_equal(data.loc[:80, MODEL_FEATURES], changed.loc[:80, MODEL_FEATURES])
    suspended, _ = panel(bars.drop(81))
    assert np.isnan(suspended.loc[80, "next_return"])
    assert np.isnan(suspended.loc[80, "net"])


def short_history():
    rng = np.random.default_rng(321)
    frames = []
    for i in range(8):
        close = 30 * (1 + rng.uniform(-.07, .07, 160)).cumprod()
        frames.append(pd.DataFrame(dict(code=str(i), date=pd.bdate_range("2025-01-01", periods=160),
                                        open=close*.99, high=close*1.01, low=close*.98, close=close,
                                        volume=10000, amount=2e8)))
    return pd.concat(frames, ignore_index=True)


def test_evaluate_runs_without_205_day_gate():
    data, dates = panel(short_history())
    assert len(dates) < 205
    report, details, live = evaluate(data, dates)
    assert len(live) == 20
    assert details.groupby("目标").size().eq(200).all()
    assert set(report.阶段) >= {"验证", "测试"}


def test_holdout_isolation():
    data, dates = panel(history())
    report, details, live = evaluate(data, dates)
    assert len(live) == 20
    assert details.groupby("目标").size().eq(200).all()
    tested = report[(report.阶段 == "测试") & (report.目标 == "风控盈利")]
    assert set(tested.模型) == {"岭回归", "树模型", "低波缩量", "短线反转", "归一化MACD", "上行弹性"}
    assert set(report[report.目标 == "集成"].模型) == {"验证优选合并", "验证优选合并(前十)"}
    assert details.day.max() == len(dates) - 3
    assert live.net.isna().all()
    data.loc[data.day >= details.day.min(), ["net", "next_return", "marked_net"]] = .08
    other, signals, _ = evaluate(data, dates)
    pd.testing.assert_frame_equal(report[report.阶段 == "验证"], other[other.阶段 == "验证"])
    pd.testing.assert_frame_equal(details[["code", "模型"]], signals[["code", "模型"]])


def test_book_follows_validation_average_net():
    report = pd.DataFrame([
        {"阶段": "验证", "目标": "风控盈利", "模型": "岭回归", "平均净收益%": 1.05, "净胜率%": 47.9, "收盘近跌停": 0},
        {"阶段": "验证", "目标": "风控盈利", "模型": "低波缩量", "平均净收益%": 1.09, "净胜率%": 52.0, "收盘近跌停": 0},
        {"阶段": "验证", "目标": "盈利", "模型": "岭回归", "平均净收益%": -0.78, "净胜率%": 41.7, "收盘近跌停": 2},
        {"阶段": "测试", "目标": "风控盈利", "模型": "岭回归", "平均净收益%": 1.62, "净胜率%": 51.0, "收盘近跌停": 0},
        {"阶段": "测试", "目标": "风控盈利", "模型": "低波缩量", "平均净收益%": 1.02, "净胜率%": 48.5, "收盘近跌停": 0},
        {"阶段": "测试", "目标": "盈利", "模型": "岭回归", "平均净收益%": 1.77, "净胜率%": 51.1, "收盘近跌停": 1},
    ])
    book = chosen_book(report)
    assert (book.目标, book.模型) == ("风控盈利", "低波缩量")


def test_prefer_average_net_over_rare_hits():
    chase = {"平均净收益%": -1.12, "净胜率%": 40.1, "收盘近跌停": 9}
    ridge = {"平均净收益%": -0.81, "净胜率%": 42.7, "收盘近跌停": 0}
    assert prefer(ridge) > prefer(chase)


def test_upside_elasticity_favors_range_activity_and_positive_closes():
    from quant.hot_predict import upside_elasticity
    frame = pd.DataFrame({
        "day": [1, 1, 1],
        "volatility": [.01, .03, .02],
        "range": [.02, .08, .04],
        "volume_ratio": [.8, 2.0, 1.2],
        "r1": [-.01, .04, .01],
        "position": [.2, .9, .6],
    })
    score = upside_elasticity(frame)
    assert score.iloc[1] > score.iloc[2] > score.iloc[0]


def test_select_ensemble_models_filters_by_pool_return_and_crash_rate():
    from quant.hot_predict import select_ensemble_models
    pool = {"平均净收益%": -0.70, "可估值": 10000, "收盘近跌停": 100}  # 1% crash rate
    valid = {
        ("风控盈利", "岭回归"): {"平均净收益%": -0.20, "可估值": 200, "收盘近跌停": 0, "买后缺估值": 0},
        ("风控盈利", "归一化MACD"): {"平均净收益%": -0.21, "可估值": 200, "收盘近跌停": 20, "买后缺估值": 0},
        ("风控盈利", "短线反转"): {"平均净收益%": -0.90, "可估值": 200, "收盘近跌停": 0, "买后缺估值": 0},
    }
    selected = select_ensemble_models(valid, pool)
    assert selected == [("风控盈利", "岭回归")]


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
    assert set(ranked.模型) == {"岭回归", "树模型", "低波缩量", "短线反转", "归一化MACD", "上行弹性"}
    assert set(ranked.目标) == {"风控盈利", "盈利", "收涨"}
    assert set(ranked[ranked.目标 == "收涨"].模型) == {"岭回归", "树模型"}
    assert ranked.groupby(["目标", "模型"]).size().le(10).all()
    assert ranked["测试净胜率%"].notna().all()
    assert set(ranked.风险) <= {"低", "中", "高"}
    assert not ranked.attrs["ensemble_top"].empty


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


def test_open_skip_price_rounds_up_to_the_first_unbuyable_tick():
    from quant.hot_predict import SKIP_OPEN, open_skip_price
    close = 10.83
    skip = open_skip_price(close)
    assert skip == pytest.approx(11.90)
    assert skip / close - 1 >= SKIP_OPEN
    assert (skip - 0.01) / close - 1 < SKIP_OPEN
    assert open_skip_price(12.43) == pytest.approx(13.65)


def test_merge_table_sorts_by_equal_weight_score_not_win_rate_alone():
    from quant.hot_predict import sort_stable
    frame = pd.DataFrame({
        "code": ["000001", "000002", "000003"],
        "name": ["低胜率高综合分", "同胜率低综合分", "同胜率高综合分"],
        "r1": [.02, .03, .01],
        "r5": [.03, .04, .02],
        "支持条件数": [3, 1, 1],
        "合并分": [20, 10, 9],
        "支持条件平均测试净胜率%": [44.5, 48.7, 48.7],
        "风险": ["中", "高", "高"],
    })
    ordered = sort_stable(frame, "合并分", swing=False)
    assert ordered.code.tolist()[0] == "000001"
    assert ordered["支持条件平均测试净胜率%"].iloc[0] < ordered["支持条件平均测试净胜率%"].max()


def test_equal_weight_rank_does_not_put_low_risk_first_by_itself():
    from quant.hot_predict import sort_stable
    frame = pd.DataFrame({
        "code": ["000001", "000002"],
        "name": ["低风险弱分", "中风险高分"],
        "r1": [-.08, .02],
        "r5": [-.08, .03],
        "支持条件数": [1, 3],
        "合并分": [9, 20],
        "支持条件平均测试净胜率%": [44.5, 48.0],
        "风险": ["低", "中"],
    })
    ordered = sort_stable(frame, "合并分", swing=False)
    assert ordered.code.tolist() == ["000002", "000001"]
    assert ordered.综合分.iloc[0] > ordered.综合分.iloc[1]


def test_small_daily_move_is_not_a_ranking_basis():
    from quant.hot_predict import sort_stable
    frame = pd.DataFrame({
        "code": ["000001", "000002"],
        "name": ["当天几乎没动", "当天波动更大"],
        "r1": [-.019, .08],
        "r5": [.02, .03],
        "支持条件数": [1, 3],
        "合并分": [10, 20],
        "支持条件平均测试净胜率%": [44.5, 48.0],
        "风险": ["中", "中"],
    })
    ordered = sort_stable(frame, "合并分", swing=False)
    assert ordered.code.tolist() == ["000002", "000001"]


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
    report = pd.DataFrame(dict(阶段=["验证", "验证", "测试", "测试"], 目标="风控盈利",
                               模型=["低波缩量", "短线反转"] * 2, 买后缺估值=0, 收盘近跌停=0))
    report["平均净收益%"] = [1., .5, -.5, 2.]
    report["净胜率%"] = 50.
    live = pd.DataFrame(dict(目标=["风控盈利", "风控盈利"], 模型=["低波缩量", "短线反转"], 排名=[1, 1]))
    assert observation_list(report, live).empty
    report.loc[2, "平均净收益%"] = .1
    assert observation_list(report, live).模型.tolist() == ["低波缩量"]
    report.loc[2, "买后缺估值"] = 1
    assert observation_list(report, live).empty


def test_write_page_hides_buy_orders_when_gate_failed(tmp_path):
    from quant.hot_predict import all_model_live, compare_strength, write_page
    bars = history().assign(name=lambda d: "股" + d.code)
    data, dates = panel(bars)
    report, _, live = evaluate(data, dates)
    ranked = all_model_live(data, dates, report, count=5)
    comp, _ = compare_strength(data, dates)
    page = tmp_path / "out.html"
    write_page(page, live.iloc[:0], report, data, dates, comp, all_ranked=ranked)
    html = page.read_text(encoding="utf-8")
    assert "未过门槛 · 仅观察" in html
    assert "开盘买；开盘达到" not in html


def test_sentiment_uses_limit_price_and_changes_stock_scores():
    from quant.overnight import FACTORS
    assert "limit_up" not in FACTORS
    assert "r1_limit" not in FACTORS
    assert limit_up_price([10.0])[0] == 11.0
    assert limit_up_price([10.0], 1.05)[0] == 10.5
    frame = pd.DataFrame({
        "day": [0, 0, 0],
        "name": ["甲", "乙", "丙"],
        "close": [10.96, 10.50, 11.00],
        "high": [10.96, 11.00, 11.00],
        "r1": [.096, -.05, .10],
        "volume_ratio": [1.2, 2.0, 1.5],
        "raw_close": [10.96, 10.50, 11.00],
        "raw_high": [10.96, 11.00, 11.00],
        "raw_prev": [10.0, 10.0, 10.0],
    })
    add_sentiment(frame, pd.Series([10.0, 10.0, 10.0]))
    assert frame.limit_up.tolist() == [1 / 3, 1 / 3, 1 / 3]
    assert frame.broken.tolist() == [.5, .5, .5]
    assert frame.r1_limit.nunique() == 3
    assert frame.volume_broken.nunique() == 3


def test_historical_limit_uses_raw_previous_close():
    frame = pd.DataFrame({
        "day": [0, 0],
        "name": ["甲", "乙"],
        "close": [5.50, 5.48],
        "high": [5.50, 5.50],
        "r1": [.10, .096],
        "volume_ratio": [1.0, 2.0],
        "raw_close": [11.00, 10.96],
        "raw_high": [11.00, 10.96],
        "raw_prev": [10.00, 10.00],
    })
    add_sentiment(frame, pd.Series([5.00, 5.00]))
    assert frame.limit_up.tolist() == [.5, .5]
    assert frame.broken.tolist() == [0.0, 0.0]
    ex = frame.iloc[[0]].copy()
    ex["r1"] = .01
    ex["raw_close"] = 9.0
    ex["raw_high"] = 9.0
    ex["raw_prev"] = 10.0
    ex["close"] = 5.05
    add_sentiment(ex, pd.Series([5.00]))
    assert np.isnan(ex.limit_up.iloc[0])
    assert np.isnan(ex.broken.iloc[0])


def test_sentiment_does_not_fall_back_to_adjusted_prices():
    frame = pd.DataFrame({
        "day": [0], "close": [11.0], "high": [11.0], "r1": [.10],
        "volume_ratio": [1.0], "raw_close": [np.nan], "raw_high": [np.nan],
        "raw_prev": [np.nan],
    })
    add_sentiment(frame, pd.Series([10.0]))
    assert not frame.limit_data_valid.iloc[0]
    assert np.isnan(frame.limit_up.iloc[0])
    assert np.isnan(frame.broken.iloc[0])


def test_attach_raw_joins_dates_and_calculates_previous_close(tmp_path):
    raw_dates = pd.to_datetime(["2026-01-02", "2026-01-05"])
    bars_dates = pd.to_datetime(["2026-01-02", "2026-01-05", "2026-01-06"])
    bars = pd.DataFrame({"code": ["000001"] * 3, "date": bars_dates, "close": [5.0, 5.5, 5.4]})
    pd.DataFrame({"date": raw_dates, "high": [10.0, 11.0], "close": [10.0, 11.0]}).to_csv(
        tmp_path / "000001_raw.csv", index=False)
    pd.DataFrame({"date": [raw_dates[-1], bars_dates[-1]], "high": [11.1, 10.9],
                  "close": [11.05, 10.8]}).to_csv(tmp_path / "000001_none.csv", index=False)
    joined = attach_raw(bars, tmp_path)
    assert joined.raw_prev.iloc[0] != joined.raw_prev.iloc[0]
    assert joined.raw_prev.iloc[1] == 10.0
    assert joined.raw_high.tolist() == [10.0, 11.1, 10.9]


def test_broken_rate_is_zero_with_valid_data_but_no_limit_touches():
    frame = pd.DataFrame({
        "day": [0], "close": [10.5], "high": [10.6], "r1": [.05],
        "volume_ratio": [1.0], "raw_close": [10.5], "raw_high": [10.6],
        "raw_prev": [10.0],
    })
    add_sentiment(frame, pd.Series([10.0]))
    assert frame.limit_data_valid.iloc[0]
    assert frame.broken.iloc[0] == 0


def test_merged_rankings_include_merged_position():
    frame = pd.DataFrame({
        "code": ["a", "b", "b", "c"],
        "模型": ["x", "x", "y", "y"],
        "排名": [1, 2, 1, 2],
        "close": [10] * 4,
    })
    merged = merge_rankings(frame, ["模型"])
    assert merged.code.tolist() == ["b", "a", "c"]
    assert merged.排名.tolist() == [1, 2, 3]


def test_research_only_top_one():
    from scripts.track_r20 import select_one
    data = pd.DataFrame({"排名": range(1, 11), "code": [f"{i:06d}" for i in range(10)],
                         "name": "测试", "风险": "中", "close": 10.,
                         "r20": [-.8, .6, .6] + [0.] * 7})
    data["date"] = "2026-12-23"
    data["提示"] = "不应导出"
    selected = select_one(data)
    assert selected.code.tolist() == ["000001"]
    assert selected.原榜位置.tolist() == [2]
    assert "提示" not in selected
    assert data.排名.tolist() == list(range(1, 11))
    data.loc[0, "r20"] = float("nan")
    assert select_one(data).empty
