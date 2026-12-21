from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from quant import indicators as ind  # noqa: E402
from quant import strategies as S  # noqa: E402
from quant.config import load_config  # noqa: E402
from quant.data import MockProvider, norm_code  # noqa: E402
from quant.monitor import Monitor, merge_live_bar  # noqa: E402
from quant.notifier import Notifier  # noqa: E402
from quant.report import build_report  # noqa: E402
from quant.screener import apply_universe_filters, screen_multi_factor, screen_technical  # noqa: E402


def make_df(close):
    close = np.asarray(close, dtype=float)
    idx = pd.bdate_range("2025-01-01", periods=len(close))
    df = pd.DataFrame({"open": close, "high": close * 1.01, "low": close * 0.99, "close": close,
                       "volume": 1e5, "amount": close * 1e7}, index=idx)
    df.index.name = "date"
    return df


@pytest.fixture
def cfg(tmp_path):
    c = load_config()
    c["output_dir"] = str(tmp_path)
    return c


# ---------------- indicators ----------------
def test_norm_code():
    assert norm_code("sh600519") == "600519"
    assert norm_code(1) == "000001"
    assert norm_code("000001.SZ") == "000001"


def test_sma_ema_macd():
    s = pd.Series(np.arange(1, 51, dtype=float))
    assert ind.sma(s, 5).iloc[-1] == pytest.approx(48.0)
    assert ind.sma(s, 5).isna().sum() == 4
    dif, dea, hist = ind.macd(s)
    assert (hist == 2 * (dif - dea)).all()
    assert dif.iloc[-1] > 0  # 单边上涨 DIF 为正


def test_rsi_bounds():
    rng = np.random.default_rng(0)
    s = pd.Series(100 + rng.normal(0, 1, 300).cumsum())
    r = ind.rsi(s).dropna()
    assert r.between(0, 100).all()
    assert ind.rsi(pd.Series(np.arange(1, 40, dtype=float))).iloc[-1] == 100


def test_bollinger_order():
    rng = np.random.default_rng(1)
    s = pd.Series(50 + rng.normal(0, 1, 100).cumsum())
    mid, up, low = ind.bollinger(s)
    ok = mid.notna()
    assert (up[ok] >= mid[ok]).all() and (mid[ok] >= low[ok]).all()


def test_cross():
    a = pd.Series([1, 2, 3, 2, 1.0])
    b = pd.Series([2, 2, 2, 2, 2.0])
    assert ind.cross_up(a, b).tolist() == [False, False, True, False, False]
    assert ind.cross_down(a, b).tolist() == [False, False, False, False, True]


# ---------------- strategies ----------------
def test_ma_cross_signal():
    close = [10] * 30 + list(np.linspace(10, 8, 15)) + list(np.linspace(8, 12, 15))
    st = S.MACrossStrategy(fast=5, slow=20, volume_confirm=False)
    res = st.run(make_df(close))
    assert (res["signal"] == 1).sum() >= 1
    assert (res["signal"] == -1).sum() >= 1
    assert st.state(res.iloc[-1]) == "均线多头"


def test_macd_signal():
    close = list(np.linspace(20, 10, 60)) + list(np.linspace(10, 16, 30))
    res = S.MACDStrategy().run(make_df(close))
    buys = res[res["signal"] == 1]
    assert len(buys) >= 1 and "金叉" in buys["reason"].iloc[0]


def test_mean_reversion_signal():
    close = [20.0] * 40 + [19.5, 19, 18, 17, 16, 15.5, 15.3] + [17.5, 18, 18.5]
    rng = np.random.default_rng(2)
    close = np.array(close) + np.r_[rng.normal(0, 0.05, 40), np.zeros(10)]
    res = S.MeanReversionStrategy().run(make_df(close))
    assert (res["signal"] == 1).any()


def test_short_history_returns_empty():
    assert S.MACDStrategy().run(make_df([10] * 10)).empty


def test_multi_factor_ranking():
    spot = MockProvider().spot()
    scored = S.MultiFactorStrategy().score(spot)
    assert (scored["pe"] > 0).all()
    assert scored["score"].is_monotonic_decreasing
    assert scored["rank"].iloc[0] == 1


# ---------------- screener / monitor / report ----------------
def test_universe_filters(cfg):
    spot = MockProvider().spot()
    out = apply_universe_filters(spot, cfg["universe"])
    assert not out["name"].str.contains("ST").any()
    assert (out["amount"] >= cfg["universe"]["min_amount"]).all()


def test_screen_technical(cfg):
    res, hist = screen_technical(MockProvider(), cfg, ["ma_cross", "macd"], "hs300", lookback=10)
    assert len(hist) > 0
    if not res.empty:
        assert set(res["信号"]) == {"买入"}
        assert {"代码", "策略", "共振数"} <= set(res.columns)


def test_screen_multi_factor(cfg):
    res = screen_multi_factor(MockProvider(), cfg, top=10)
    assert len(res) == 10 and "综合得分" in res.columns


def test_merge_live_bar():
    df = make_df([10, 11, 12])
    today = df.index[-1] + pd.offsets.BDay(1)
    q = pd.Series({"price": 13.0, "open": 12.1, "high": 13.2, "low": 12.0, "volume": 5e4})
    out = merge_live_bar(df, q, today)
    assert len(out) == 4 and out["close"].iloc[-1] == 13.0
    out2 = merge_live_bar(out, pd.Series({**q, "price": 13.5}), today)
    assert len(out2) == 4 and out2["close"].iloc[-1] == 13.5


def test_monitor_tick_and_dedupe(cfg):
    cfg["watchlist"] = [{"code": "600519", "pct_up": -100}]   # 必然触发的价格提醒
    n = Notifier({"console": False, "macos": False}, Path(cfg["output_dir"]) / "alerts.log")
    m = Monitor(MockProvider(), cfg, n)
    m.prepare()
    board = m.tick()
    assert len(board) == 1
    lines = (Path(cfg["output_dir"]) / "alerts.log").read_text(encoding="utf-8").splitlines()
    m.tick()  # 同一天不重复提醒
    lines2 = (Path(cfg["output_dir"]) / "alerts.log").read_text(encoding="utf-8").splitlines()
    assert len(lines) >= 1 and len(lines) == len(lines2)


def test_report(cfg, tmp_path):
    res, hist = screen_technical(MockProvider(), cfg, ["macd"], "watchlist", lookback=200,
                                 direction="both")
    p = build_report("测试", res, hist, ["macd", "mean_reversion"], tmp_path / "r.html", cfg=cfg)
    text = p.read_text(encoding="utf-8")
    assert "plotly.min.js" in text and (tmp_path / "plotly.min.js").exists()


def test_akshare_provider_mapping(tmp_path, monkeypatch):
    """用伪造的 akshare 返回值验证列名映射与缓存（不联网）。"""
    import types
    fake = types.SimpleNamespace()
    dates = pd.bdate_range(end=pd.Timestamp.today().normalize(), periods=300)
    fake.stock_zh_a_hist = lambda **kw: pd.DataFrame({
        "日期": dates.strftime("%Y-%m-%d"), "股票代码": kw["symbol"], "开盘": 10.0, "收盘": 10.5,
        "最高": 11.0, "最低": 9.5, "成交量": 1000, "成交额": 1e6, "振幅": 1.0, "涨跌幅": 0.5,
        "涨跌额": 0.05, "换手率": 1.2})
    fake.stock_zh_a_spot_em = lambda: pd.DataFrame({
        "序号": [1], "代码": ["600519"], "名称": ["贵州茅台"], "最新价": ["1500.1"], "涨跌幅": [1.2],
        "今开": [1490], "最高": [1510], "最低": [1480], "昨收": [1482], "成交量": [1e4],
        "成交额": [1.5e9], "换手率": [0.3], "市盈率-动态": [25.1], "市净率": [8.2],
        "总市值": [1.9e12], "流通市值": [1.9e12], "60日涨跌幅": [3.3], "年初至今涨跌幅": [5.5]})
    monkeypatch.setitem(sys.modules, "akshare", fake)
    from quant.data import AKShareProvider
    p = AKShareProvider(cache_dir=str(tmp_path), history_days=400)
    d = p.daily("600519")
    assert list(d.columns) == ["open", "close", "high", "low", "volume", "amount", "pct_chg",
                               "turnover"]
    assert (tmp_path / "daily" / "600519_qfq.csv").exists()
    fake.stock_zh_a_hist = lambda **kw: (_ for _ in ()).throw(RuntimeError("should use cache"))
    assert len(p.daily("600519")) == 300
    s = p.spot()
    assert s.loc[0, "price"] == pytest.approx(1500.1) and s.loc[0, "pe"] == 25.1


# ---------------- 尾盘选股（反转模型） ----------------
from quant import tail  # noqa: E402


def _feat_df(close, turnover=3.0):
    df = make_df(close)
    df["turnover"] = turnover
    return df


def test_reversal_scoring_prefers_weak_stock():
    rng = np.random.default_rng(3)
    base = 10 + rng.normal(0, 0.05, 100).cumsum()
    strong = _feat_df(np.r_[base, np.linspace(base[-1], base[-1] * 1.25, 20)], turnover=8)
    mild = _feat_df(np.r_[base, np.full(20, base[-1])], turnover=1)     # 横盘缩量（弱但未破位）
    falling = _feat_df(np.r_[base, np.linspace(base[-1], base[-1] * 0.85, 20)], turnover=1)
    rows = []
    for code, df in [("600001", strong), ("600002", mild), ("600003", falling)]:
        f = tail.stock_features(df, code).iloc[[-1]]
        rows.append(f)
    feat = pd.concat(rows)
    feat["date"] = feat.index
    sc = tail.score_cross_section(feat, {**tail.DEFAULTS, "min_amount_pct": 0})
    sc = sc.set_index("code")["score"]
    assert sc["600002"] > sc["600001"]     # 横盘缩量比强势股得分高（反转偏好弱/冷清）
    assert pd.isna(sc["600003"])           # 下跌趋势的飞刀被剔除


def test_limit_up_excluded():
    close = list(np.linspace(10, 12, 90)) + [13.2]
    f = tail.stock_features(_feat_df(close), "600000")
    assert bool(f["limit"].iloc[-1])


def test_params_ignore_legacy_keys():
    p = tail.params({"tail": {"pct_min": 2, "top_n": 5, "ml": {"window": 60}}})
    assert p["top_n"] == 5 and "pct_min" not in p
    assert p["ml"]["window"] == 60 and p["ml"]["max_depth"] == 3


def test_elapsed_fraction():
    from quant.timeutil import CN_TZ
    from datetime import datetime
    assert tail.elapsed_fraction(datetime(2026, 9, 24, 14, 30, tzinfo=CN_TZ)) == pytest.approx(210 / 240)
    assert tail.elapsed_fraction(datetime(2026, 9, 24, 10, 30, tzinfo=CN_TZ)) == pytest.approx(60 / 240)
    assert tail.elapsed_fraction(datetime(2026, 9, 26, 14, 30, tzinfo=CN_TZ)) == 1.0  # 周六


def test_tail_backtest_both_models(cfg):
    summary, trades, curve = tail.backtest(MockProvider(), cfg, "hs300", days=120)
    assert {"反转规则", "ML模型", "股票池平均"} <= set(summary.columns)
    assert trades.groupby(["model", "date"]).size().max() <= 10
    assert {"rule", "ml", "benchmark"} <= set(curve.columns)


def test_ml_no_lookahead(cfg):
    """训练集不能包含 asof 当天及前一天（其标签依赖今天收盘）。"""
    p = tail.params(cfg)
    prov = MockProvider()
    frames = [tail.stock_features(prov.daily(c), c, with_forward=True)
              for c in prov.stock_list()["code"][:30]]
    panel = pd.concat(frames)
    panel.index.name = "date"
    panel = tail.add_ml_columns(tail.tradable(panel.reset_index(), p))
    asof = panel["date"].max()
    seen = {}
    orig = tail.fit_ml
    tail.fit_ml = lambda train, mp: (seen.setdefault("d", train["date"].max()), orig(train, mp))[1]
    try:
        out = tail.ml_score_today(panel, asof, p)
    finally:
        tail.fit_ml = orig
    dates = sorted(panel["date"].unique())
    assert seen["d"] == dates[-3]
    assert out["score"].between(0, 100).all()


def test_tail_pick_both_models_and_review(cfg):
    cfg["universe"]["min_amount"] = 0
    cfg["tail"]["market_regime"] = False   # 关闭市场状态抑制，测试选股/复盘链路本身
    results, hist, errors = tail.pick_live(MockProvider(), cfg, universe="hs300")
    assert not errors
    for m in ("rule", "ml"):
        assert len(results[m]) == 10 and results[m]["得分"].is_monotonic_decreasing
    d = Path(cfg["output_dir"]) / "tail_picks"
    d.mkdir(parents=True)
    day = (pd.Timestamp.today() - pd.offsets.BDay(2)).strftime("%Y%m%d")
    results["ml"].to_csv(d / f"picks_ml_{day}.csv", index=False, encoding="utf-8-sig")
    results["rule"].to_csv(d / f"picks_{day}.csv", index=False, encoding="utf-8-sig")  # 旧版文件名
    for m in ("rule", "ml"):
        summary, detail = tail.review(MockProvider(), cfg, model=m)
        assert len(summary) == 1 and len(detail) == 10


def test_fallback_sources_and_units(tmp_path, monkeypatch):
    """东方财富失败时自动换腾讯/新浪，并统一单位（成交量=手、换手率=%）。"""
    import types
    dates = pd.bdate_range(end=pd.Timestamp.today().normalize(), periods=300)
    calls = []

    def em(**kw):
        calls.append("em")
        raise ConnectionError("RemoteDisconnected")

    def tx(**kw):   # 腾讯：volume=股，turnover=小数，带 date 列和日期索引
        calls.append(("tx", kw["symbol"]))
        df = pd.DataFrame({"date": dates.date, "open": 10.0, "close": 10.5, "high": 11.0,
                           "low": 9.8, "volume": 1e6, "turnover": 0.012,
                           "amount": 1e6 * 10.4})
        df.index = pd.to_datetime(df["date"])
        return df

    def sina(**kw):
        calls.append("sina")
        return pd.DataFrame()

    fake = types.SimpleNamespace(stock_zh_a_hist=em, stock_zh_a_hist_tx=tx, stock_zh_a_daily=sina)
    monkeypatch.setitem(sys.modules, "akshare", fake)
    from quant.data import AKShareProvider
    p = AKShareProvider(cache_dir=str(tmp_path), history_days=400, retries=1)
    d = p.daily("600519")
    assert ("tx", "sh600519") in calls
    assert d["volume"].iloc[-1] == pytest.approx(1e4)       # 1e6 股 = 1e4 手
    assert d["turnover"].iloc[-1] == pytest.approx(1.2)     # 0.012 → 1.2%
    vwap = d["amount"] / (d["volume"] * 100)
    assert vwap.iloc[-1] == pytest.approx(10.4)
    assert "腾讯" in p.source_report()
    # 深市代码前缀
    p.daily("000001")
    assert ("tx", "sz000001") in calls


def test_daily_appends_snapshot_when_kline_lags(tmp_path, monkeypatch):
    """收盘后日线接口仍停在上一交易日时，用全市场快照补上最近收盘。"""
    import types
    from datetime import datetime
    from zoneinfo import ZoneInfo

    friday = pd.Timestamp("2026-12-18")
    close = datetime(2026, 12, 21, 15, 10, tzinfo=ZoneInfo("Asia/Shanghai"))
    monkeypatch.setattr("quant.timeutil.last_close_time", lambda dt=None: close)
    monkeypatch.setattr("quant.data.last_close_time", lambda dt=None: close)
    dates = pd.bdate_range(end=friday, periods=300)

    def tx(**kw):
        df = pd.DataFrame({"date": dates.date, "open": 10.0, "close": 11.70, "high": 11.80,
                           "low": 11.70, "volume": 1e6, "turnover": 0.0074, "amount": 1e6 * 11.70})
        df.index = pd.to_datetime(df["date"])
        return df

    def em(**kw):
        raise ConnectionError("RemoteDisconnected")

    fake = types.SimpleNamespace(stock_zh_a_hist=em, stock_zh_a_hist_tx=tx, stock_zh_a_daily=tx)
    monkeypatch.setitem(sys.modules, "akshare", fake)
    from quant.data import AKShareProvider
    provider = AKShareProvider(cache_dir=str(tmp_path), history_days=400, retries=1, sources=["tencent"])
    provider.spot = lambda: pd.DataFrame([{
        "code": "000001", "name": "平安银行", "price": 11.77, "pct_chg": 0.598,
        "open": 11.73, "high": 11.85, "low": 11.70, "prev_close": 11.70,
        "volume": 1077668.12, "amount": 1270585915.0,
    }])
    bars = provider.daily("000001")
    assert bars.index[-1] == pd.Timestamp("2026-12-21")
    assert bars.close.iloc[-1] == pytest.approx(11.77)
    assert bars.volume.iloc[-1] == pytest.approx(1077668.12)
    again = provider.daily("000001")
    assert again.index[-1] == pd.Timestamp("2026-12-21")


def test_all_sources_fail_raises(tmp_path, monkeypatch):
    import types

    def bad(**kw):
        raise ConnectionError("down")
    fake = types.SimpleNamespace(stock_zh_a_hist=bad, stock_zh_a_hist_tx=bad, stock_zh_a_daily=bad)
    monkeypatch.setitem(sys.modules, "akshare", fake)
    from quant.data import AKShareProvider
    p = AKShareProvider(cache_dir=str(tmp_path), retries=1)
    with pytest.raises(RuntimeError):
        p.daily("600000")


def test_pattern_conditions():
    rows = []
    for i in range(50):
        rows.append({"date": pd.Timestamp("2026-10-12"), "code": f"{600000 + i}",
                     "pos": i / 50, "r1": (i % 10 - 5) / 100, "turn": (i % 7) + 1.0,
                     "vol20": 0.02 + (i % 5) / 100})
    x = pd.DataFrame(rows)
    s = tail.pattern_score(x)
    ok = x[s.notna()]
    q = x.rank(pct=True, numeric_only=True)
    assert len(ok) > 0
    assert (q.loc[ok.index, "pos"] <= 0.4).all()
    assert (ok["pos"] >= tail.PATTERN["pos_min"]).all()
    assert ((q.loc[ok.index, "r1"] > 0.2) & (q.loc[ok.index, "r1"] <= 0.6)).all()
    assert s.dropna().between(0, 100).all()


def test_tail_three_models(cfg):
    cfg["universe"]["min_amount"] = 0
    results, hist, errors = tail.pick_live(MockProvider(), cfg, universe="hs300")
    assert {"short", "rule", "pattern", "trend", "ml"} <= set(results) and not errors
    assert len(results["pattern"]) <= 10
    summary, trades, curve = tail.backtest(MockProvider(), cfg, "hs300", days=120)
    assert "尾盘回落型" in summary.columns and "pattern" in curve.columns


def test_code_filter_excludes_cyb_and_hk():
    from quant.screener import code_allowed
    u = {"exclude_bj": True, "exclude_cyb": True, "exclude_kcb": False}
    assert code_allowed("600519", u) and code_allowed("000001", u) and code_allowed("688981", u)
    assert not code_allowed("300750", u) and not code_allowed("301001", u)   # 创业板
    assert not code_allowed("00700", u) and not code_allowed("hk00700", u)   # 港股
    assert not code_allowed("830799", u) and not code_allowed("900901", u)   # 北交所 / B 股


def test_resolve_universe_applies_code_filter(cfg):
    from quant.screener import resolve_universe
    cfg["universe"]["exclude_cyb"] = True
    codes = resolve_universe(MockProvider(), cfg, "600519,300750,000858", None)
    assert codes == ["600519", "000858"]


def test_trend_score_requires_uptrend():
    x = pd.DataFrame({"date": pd.Timestamp("2026-10-21"), "trend_up": [True, False, True, True, True],
                      "r1": [-0.01, -0.01, 0.03, -0.01, -0.01],
                      "pos": [0.22, 0.22, 0.22, 0.7, 0.02]})
    s = tail.trend_score(x)
    assert s.notna().tolist() == [True, False, False, False, False]   # 贴死最低点 pos=0.02 不选
    assert s.iloc[0] == pytest.approx(100.0)   # 回落适中（pos≈0.22）满分


def test_pullback_score_prefers_moderate_close():
    pos = pd.Series([0.02, 0.22, 0.10, 0.38])
    s = tail.pullback_score(pos)
    assert s.iloc[1] == pytest.approx(100.0)
    assert s.iloc[1] > s.iloc[2] > s.iloc[0]   # 适中 > 偏低 > 贴死最低


def test_low_price_excluded_from_tradable():
    close = list(np.linspace(1.6, 1.8, 90))
    f = tail.stock_features(make_df(close), "600157")
    f["date"] = f.index
    f["turn"] = 2.0
    assert tail.tradable(f, {**tail.DEFAULTS, "min_amount_pct": 0}).empty


def test_delisting_flags():
    from quant import insight
    assert insight.event_flags("600001", None, None, None, None, name="*ST某某", price=5)
    assert insight.event_flags("600157", None, None, None, None, name="永泰能源", price=1.42)
    assert not insight.event_flags("600519", None, None, None, None, name="贵州茅台", price=1500)


def test_exit_returns_rules():
    t = pd.DataFrame({
        "o1": [0.0, 0.02, -0.04, 0.0], "h1": [0.016, 0.03, 0.0, 0.005], "l1": [-0.01, 0.0, -0.05, -0.01],
        "c1": [0.01, 0.02, -0.04, 0.0],
        "o2": [0] * 4, "h2": [0] * 4, "l2": [0] * 4, "c2": [0] * 4,
        "o3": [0] * 4, "h3": [0.0, 0, 0, 0.003], "l3": [0] * 4, "c3": [0.0, 0, 0, 0.002]})
    r = tail.exit_returns(t, 0.015, -0.03, 3)
    assert r[0] == pytest.approx(0.015)      # 盘中冲到止盈
    assert r[1] == pytest.approx(0.02)       # 高开直接越过止盈，按开盘价
    assert r[2] == pytest.approx(-0.04)      # 低开越过止损，按开盘价
    assert r[3] == pytest.approx(0.002)      # 到期按第 3 天收盘


def test_short_live_and_backtest(cfg):
    cfg["universe"]["min_amount"] = 0
    results, hist, errors = tail.pick_live(MockProvider(), cfg, universe="hs300")
    s = results["short"]
    assert len(s) >= 1 and {"明日大涨≥3%概率%", "明日上涨概率%", "入选依据"} <= set(s.columns)
    assert s["明日大涨≥3%概率%"].between(0, 100).all() and s["得分"].is_monotonic_decreasing
    info = results["_short_info"]
    assert "market_5d" in info and isinstance(info["ok"], bool)
    summary, trades, curve = tail.backtest(MockProvider(), cfg, "hs300", days=120)
    st = summary.attrs["short"]
    assert "短线精选（3回落+2趋势）" in st.index and "股票池随机买" in st.index
    assert summary.attrs["calib"] is not None
    assert s["明日上涨概率%"].between(0, 100).all()
    hold = summary.attrs["hold"]
    assert hold is not None and "无闸门 · 持有2天" in hold.index and "股票池随机买 · 持有3天" in hold.index
    assert {"平均毛收益%", "平均净收益%", "相对股票池超额%"} <= set(hold.columns)


def test_relative_timing_gate_empties_picks(cfg):
    """择时闸门开启（要求全池概率比基准高出很多）→ 空仓观望；默认关闭时不拦截。"""
    cfg["universe"]["min_amount"] = 0
    base, _, _ = tail.pick_live(MockProvider(), cfg, universe="hs300")
    assert base["_short_info"]["watch"] is False and not base["short"].empty
    cfg["tail"]["short"] = {**(cfg["tail"].get("short") or {}), "min_pool_edge": 0.5}
    gated, _, _ = tail.pick_live(MockProvider(), cfg, universe="hs300")
    assert gated["_short_info"]["watch"] is True and gated["short"].empty


def test_hold_stats_charges_cost_once_per_trade():
    pk = pd.DataFrame({"date": pd.to_datetime(["2026-01-05", "2026-01-06"]),
                       "c2": [0.02, 0.04]})
    pool = pd.DataFrame({"date": pk["date"], "c2": [0.01, 0.01]})
    r = tail._hold_stats(pk, pool, 2, 0.0015)
    assert r["平均毛收益%"] == pytest.approx(3.0) and r["平均净收益%"] == pytest.approx(2.85)
    assert r["相对股票池超额%"] == pytest.approx(2.0)
    assert r["累计净收益%(资金滚动)"] == pytest.approx((0.06 - 0.003) / 2 * 100)   # 两笔各扣一次成本，资金 1/2 滚动


def test_plan_levels_and_table():
    from quant import plan
    df = make_df(list(np.linspace(10, 11, 40)))
    lv = plan.levels("600156", 10.0, df)
    lo, hi = map(float, lv["参考买入区间"].split("-"))
    tp1, tp2 = map(float, lv["明日参考止盈"].split("~"))
    assert lo < 10 < hi and 10.2 <= tp1 <= tp2 <= 11.0 and 9.5 <= float(lv["严格止损"]) < 10
    short = pd.DataFrame({"排名": [1], "代码": ["600156"], "名称": ["华升股份"], "现价": [10.0],
                          "明日大涨≥3%概率%": [27.0], "入选依据": ["回落+趋势"]})
    full = pd.DataFrame({"代码": ["600156"], "所属行业": ["纺织"], "主力净占比%": [6.0], "量比": [1.8],
                         "换手%": [5.2], "在主线板块": [True]})
    t = plan.build_table(short, full, {"600156": df}, "明日大涨≥3%概率%")
    r = t.iloc[0]
    assert r["板块"] == "纺织"
    assert "大涨概率27%" in r["核心逻辑"] and "主力净流入" in r["核心逻辑"] and "板块今日走强" in r["核心逻辑"]


def test_merge_live_bar_estimates_missing_turnover():
    from quant.monitor import merge_live_bar
    df = make_df([10.0, 10.2, 10.5])
    df["volume"] = [1000.0, 2000.0, 2000.0]
    df["turnover"] = [1.0, 2.0, 2.0]
    today = df.index[-1] + pd.Timedelta(days=1)
    # 模拟新浪快照（无 turnover 列）：volume 翻倍 → turnover 应推算为 4.0
    quote = pd.Series({"open": 10.5, "high": 10.8, "low": 10.4, "price": 10.6,
                       "volume": 4000.0, "amount": 4.24e6, "pct_chg": 0.95})
    merged = merge_live_bar(df, quote, today)
    assert merged.index[-1] == today
    assert merged.at[today, "turnover"] == pytest.approx(4.0)
    # 若快照本身带 turnover，则以快照为准
    quote_with_turn = pd.concat([quote, pd.Series({"turnover": 3.5})])
    assert merge_live_bar(df, quote_with_turn, today).at[today, "turnover"] == pytest.approx(3.5)


def test_short_rank_drops_high_vol_and_ignores_ml():
    d = pd.Timestamp("2026-12-04")
    x = pd.DataFrame({
        "date": [d] * 5,
        "s_pat": [80.0, 70.0, np.nan, np.nan, 90.0],
        "s_trend": [np.nan, 60.0, 82.0, np.nan, np.nan],
        "s_rule": [np.nan] * 5,
        "s_ml": [10.0, 90.0, 50.0, 100.0, 99.0],
        "pos": [0.2, 0.3, 0.2, 0.5, 0.1],
        "vol20": [0.01, 0.02, 0.025, 0.03, 0.09],   # 最后一只波动率最高（前 20%）应被剔除
        "rsi6": [50.0, 80.0, 40.0, 45.0, 55.0],     # 第 2 只 RSI 超买应被剔除
    })
    s1 = tail.short_rank(x, max_vol_pct=0.8, max_rsi6=70)
    assert pd.isna(s1.iloc[4])          # 高波动剔除，即便命中回落也不入选
    assert pd.isna(s1.iloc[1])          # RSI6 超买不入选
    assert pd.isna(s1.iloc[3])          # 回落和趋势都未命中 → 不入选
    assert s1.iloc[0] == pytest.approx(80.0)
    assert s1.iloc[2] == pytest.approx(82.0)   # 命中趋势回踩也保留（用于 3+2 配额）
    # 改 s_ml 不应影响 short_rank
    x2 = x.assign(s_ml=[99.0, 1.0, 1.0, 1.0, 1.0])
    assert s1.equals(tail.short_rank(x2, max_vol_pct=0.8, max_rsi6=70))


def test_sentiment_watch_reason_overheat():
    sp = {"max_temp": 75}
    assert tail.sentiment_watch_reason(sp, 80.4) == "overheat"
    assert tail.sentiment_watch_reason(sp, 67.0) is None
    assert tail.sentiment_watch_reason({"max_temp": None}, 90) is None
    assert tail.sentiment_watch_reason(sp, None) is None


def test_select_quota_3_pattern_2_trend_and_fallback():
    sp = {"top_n": 5, "n_pattern": 3, "n_trend": 2}
    # 4 只回落 + 3 只趋势：严格取前 3 回落 + 前 2 趋势，按得分降序
    df = pd.DataFrame({
        "代码": ["P1", "P2", "P3", "P4", "T1", "T2", "T3"],
        "得分": [80.0, 79.0, 75.0, 74.0, 84.0, 82.0, 70.0],
        "入选依据": ["回落", "回落", "回落", "回落", "趋势", "趋势", "趋势"],
    })
    out = tail.select_quota(df, sp)
    assert list(out["代码"]) == ["T1", "T2", "P1", "P2", "P3"]
    assert list(out["排名"]) == [1, 2, 3, 4, 5]
    assert out["得分"].is_monotonic_decreasing
    # 趋势只有 1 只时，由第 4 只回落顺延补齐至 5 只
    df_short = df[df["代码"].isin(["P1", "P2", "P3", "P4", "T1"])]
    out2 = tail.select_quota(df_short, sp)
    assert set(out2["代码"]) == {"P1", "P2", "P3", "P4", "T1"}
    assert len(out2) == 5
    # 回测按日配额函数口径一致
    d = pd.Timestamp("2026-12-07")
    panel = pd.DataFrame({
        "date": [d] * 7,
        "code": ["P1", "P2", "P3", "P4", "T1", "T2", "T3"],
        "s_pat": [80.0, 79.0, 75.0, 74.0, np.nan, np.nan, np.nan],
        "s_trend": [np.nan, np.nan, np.nan, np.nan, 84.0, 82.0, 70.0],
        "s_short": [80.0, 79.0, 75.0, 74.0, 84.0, 82.0, 70.0],
    })
    pk = tail._pick_quota_panel(panel, sp)
    assert set(pk["code"]) == {"P1", "P2", "P3", "T1", "T2"}


def test_hot_prescreen_filters_board_limit_and_pos(cfg):
    from quant import hot
    spot = pd.DataFrame([
        {"code": "000158", "name": "常山北明", "price": 20.0, "pct_chg": 5.7, "open": 19.0,
         "high": 20.2, "low": 18.8, "prev_close": 18.92, "volume": 5e6, "amount": 10e9},
        {"code": "600797", "name": "浙大网新", "price": 8.94, "pct_chg": 9.96, "open": 8.94,
         "high": 8.94, "low": 8.94, "prev_close": 8.13, "volume": 2e5, "amount": 1.6e8},   # 涨停一字剔除
        {"code": "300750", "name": "宁德时代", "price": 200.0, "pct_chg": 5.0, "open": 191.0,
         "high": 201.0, "low": 190.0, "prev_close": 190.5, "volume": 1e6, "amount": 8e9},  # 创业板剔除
        {"code": "600001", "name": "冲高回落", "price": 10.3, "pct_chg": 4.0, "open": 10.0,
         "high": 10.9, "low": 9.9, "prev_close": 9.9, "volume": 1e6, "amount": 1e9},       # pos=0.4 < 0.6 剔除
        {"code": "600002", "name": "小成交", "price": 10.5, "pct_chg": 5.0, "open": 10.0,
         "high": 10.6, "low": 10.0, "prev_close": 10.0, "volume": 1e5, "amount": 1e8},     # 额<3亿剔除
    ])
    cand = hot.prescreen_spot(spot, cfg)
    assert list(cand["code"]) == ["000158"]


def test_hot_rank_uptrend_volume_and_scoring(cfg):
    from quant import hot
    dates = pd.bdate_range("2026-10-01", periods=65)
    # 强势多头放量股 vs 空头反抽股
    up_close = np.linspace(10.0, 14.0, 65)
    dn_close = np.linspace(20.0, 12.0, 65)
    def mk_df(closes, vol=1000.0, turn=8.0):
        return pd.DataFrame({
            "open": closes * 0.99, "high": closes * 1.02, "low": closes * 0.98,
            "close": closes, "volume": np.full(len(closes), vol),
            "amount": closes * vol * 100, "pct_chg": pd.Series(closes).pct_change().fillna(0).values * 100,
            "turnover": np.full(len(closes), turn),
        }, index=dates)

    hist = {"000158": mk_df(up_close, vol=1000.0, turn=10.0),
            "600010": mk_df(dn_close, vol=1000.0, turn=10.0)}
    cand = pd.DataFrame([
        {"code": "000158", "name": "强势龙头", "price": 14.8, "pct_chg": 5.7, "open": 14.1,
         "high": 14.9, "low": 14.0, "prev_close": 14.0, "volume": 2500.0, "amount": 5e9,
         "turnover": 15.0, "pos": 0.89},
        {"code": "600010", "name": "空头反抽", "price": 12.6, "pct_chg": 5.0, "open": 12.1,
         "high": 12.7, "low": 12.0, "prev_close": 12.0, "volume": 2500.0, "amount": 5e9,
         "turnover": 15.0, "pos": 0.86},
    ])
    out = hot.rank_hot(cand, hist, hot.params(cfg), asof=dates[-1].date(),
                       hot_sectors={"软件"}, industry_map={"000158": "软件"},
                       scale_intraday=False)
    assert list(out["代码"]) == ["000158"]
    assert out["得分"].iloc[0] > 0 and "主线:软件" in out["特征"].iloc[0]


def test_hot_zt_ladder_and_sentiment_gate(cfg):
    from quant import hot
    zt = pd.DataFrame([
        {"代码": "000721", "名称": "西安饮食", "最新价": 10.05, "成交额": 1.6e9, "换手率": 31.5, "连板数": 6, "炸板次数": 8, "所属行业": "餐饮"},
        {"代码": "600797", "名称": "浙大网新", "最新价": 8.94, "成交额": 1.6e8, "换手率": 1.7, "连板数": 3, "炸板次数": 0, "所属行业": "IT"},
        {"代码": "300001", "名称": "特锐德", "最新价": 25.0, "成交额": 2e9, "换手率": 15.0, "连板数": 2, "炸板次数": 0, "所属行业": "电网"},
    ])
    lad = hot.zt_ladder(zt, cfg)
    assert list(lad["代码"]) == ["000721", "600797"]   # 剔除创业板 300001
    assert lad["板型"].tolist() == ["分歧回封", "一字/缩量板(难买)"]
    hp = hot.params(cfg)
    assert hot.hot_sentiment_gate(hp, 22.0) == "cold"
    assert hot.hot_sentiment_gate(hp, 65.0) is None
    assert hot.hot_sentiment_gate(hp, 80.0) == "overheat_warn"


