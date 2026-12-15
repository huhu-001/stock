import numpy as np
import pandas as pd
import pytest

from quant import resonance as rs


def bars():
    rng = np.random.default_rng(50)
    dates = pd.bdate_range("2025-01-01", periods=200)
    data = []
    for i in range(8):
        c = 20 * np.cumprod(1+rng.uniform(-.035, .035, len(dates)))
        data.append(pd.DataFrame(dict(code=str(i), date=dates, close=c, open=c*.996,
                                      high=c*1.02, low=c*.98, volume=rng.integers(100, 900, len(c)),
                                      amount=2e8)))
    return pd.concat(data, ignore_index=True)


def test_past_features_and_ranking_unchanged():
    x = bars()
    data, _ = rs.panel(x)
    old, _ = rs.panel(x[x.date <= x.loc[180, "date"]])
    full = data[data.day <= 180].reset_index(drop=True)
    pd.testing.assert_frame_equal(full[rs.INPUTS+["候选"]], old[rs.INPUTS+["候选"]])
    def ranked(frame):
        return rs.rank(frame[frame.day < 175], frame[frame.day == 180])
    a,b = ranked(full),ranked(old)
    assert len(a) == 5
    pd.testing.assert_frame_equal(a[["code","得分"]], b[["code","得分"]])


def test_t1_and_loss_marked():
    x = bars()
    price = x.loc[100, "close"]
    x.loc[101, ["open", "close"]] = price
    x.loc[102, ["close", "low"]] = price * .9
    df,_ = rs.panel(x)
    row = df[(df.code == "0") & (df.day == 100)].iloc[0]
    assert row.净2 == pytest.approx(-.10-rs.COST)
    assert pd.isna(df.iloc[-1].最深浮亏)
    df,_ = rs.panel(x.drop(101))
    assert df.loc[(df.code == "0") & (df.day == 100), "净2"].isna().all()


def test_purge_and_no_signals(monkeypatch):
    data, dates = rs.panel(bars())
    actual = rs.rank
    def check(train, sample):
        if not sample.empty:
            assert train.day.max()+rs.WINDOW < sample.day.min()
        return actual(train, sample)
    monkeypatch.setattr(rs, "rank", check)
    data["候选"] = data.day == len(dates)-rs.WINDOW-rs.TEST
    report, held, live = rs.evaluate(data, dates)
    assert live.empty and len(held) == 5
    assert report.loc["模型前五","信号"] == 5


def test_limit_prices_and_locked_exit():
    orders = pd.DataFrame({"次日有量": [True, True, True, False],
                           "次日开盘": [10., 9.6, 10., 9.7], "限价": [9.8]*4,
                           "次日最低": [9.79, 9.5, 9.8, 9.5], "次日收盘": [10.]*4,
                           "第2日收盘": [9., 10., 10., 10.]})
    filled = rs.simulate(orders)
    assert filled.模拟买价.iloc[:2].tolist() == [9.8, 9.6]
    assert filled.净收益.iloc[2:].isna().all()
    assert filled.退出受限.iloc[0]
    assert filled.净收益.iloc[0] == pytest.approx(9/9.8-1-rs.COST)


def test_single_winner_cannot_unlock_picks():
    pnl = [-.001]*39 + [.16]
    sample = pd.DataFrame({"净收益": pnl, "净2": pnl, "模拟买价": 10.,
                           "退出受限": False, "date": pd.bdate_range("2025-01-01", periods=40)})
    result = pd.DataFrame([rs.execution_stats(sample)], index=["前段"])
    assert result.at["前段", "净均值%"] > 0
    assert any("最大盈利" in s for s in rs.check_windows(result))


def test_replay_respects_training_cutoff(monkeypatch):
    x = pd.DataFrame({"day": range(270), "候选": True})
    def fake_rank(train, sample):
        assert train.day.max()+rs.WINDOW <= sample.day.min()
        return sample.assign(date=sample.day, 次日开盘=10., 限价=9.8, 次日最低=9.7,
                             次日有量=True, 次日收盘=9.8, 第2日收盘=9.7, 净2=-.03)
    monkeypatch.setattr(rs, "risk_rank", fake_rank)
    summary, orders, live, problems = rs.replay(x, pd.bdate_range("2025-01-01", periods=270))
    assert len(orders) == 120 and summary.有效.eq(60).all()
    assert problems and live.empty

