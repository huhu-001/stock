from datetime import datetime, timedelta, timezone

import pandas as pd
import requests

from quant import news
from quant.intraday_report import news_block


NOW = datetime(2026, 12, 15, 18, tzinfo=timezone(timedelta(hours=8)))


def candidates():
    return pd.DataFrame({"code": ["000001", "000002", "000003"], "name": ["甲公司", "乙公司", "丙公司"],
                         "日期": [NOW.date()]*3, "date": pd.Timestamp("2026-12-15"), "breadth": .5,
                         "排名": [1, 2, 3], "r1": .02, "r5": [.1, .06, .03], "volume_ratio": 1.5})


def item(title, ts="2026-12-15 16:00:00", code="000001", source="公司公告"):
    return code, ts, source, title, "", "https://example.com/"


def test_no_future_or_stale_news():
    records = [item("今日"), item("今日"), item("未来", "2026-12-15 18:00:01"),
               item("无时间", "2026-12-15"), item("过期", "2026-12-08 17:59:59"),
               item("旧报道", "2026-12-11 10:00:00", source="报社")]
    assert [a["标题"] for a in news.select(records, NOW)] == ["今日"]


def test_event_citations_and_report(monkeypatch, tmp_path):
    evidence = news.select([item("甲公司收到立案调查通知"), item("乙公司开会", code="000002")], NOW)
    monkeypatch.setattr(news, "collect", lambda _: (NOW, evidence, []))
    monkeypatch.setattr(news, "local_model", lambda *_: {
        "风格": "防守", "市场依据": "<script>不可信</script>", "事件": [
            {"代码": "000001", "影响": "风险", "编号": 1},
            {"代码": "000002", "影响": "风险", "编号": 1},
            {"代码": "000002", "影响": "利好", "编号": 2},
            {"代码": "000003", "影响": "利好", "编号": 500}]})
    before = candidates()
    result = news.analyze(before, .32)
    assert list(result["事件"]) == ["000001"]
    ranked = news.rerank(before, result)
    assert ranked.code.iloc[-1] == "000001" and ranked.调整.iloc[-1] == -5
    assert before.排名.tolist() == [1, 2, 3]
    block = news_block((ranked, result, tmp_path/"test.json"), "20261215")
    assert "<script>" not in block and "#item1" in block


def test_fallback_and_historical_skip(monkeypatch, tmp_path):
    monkeypatch.setattr(news, "now_cn", lambda: NOW)
    assert news.review_live(tmp_path, None, None, pd.Timestamp("2026-12-14"), news.MODEL) is None
    monkeypatch.setattr(news, "collect", lambda _: (NOW, news.select([item("公告")], NOW), []))
    def offline(*args):
        raise requests.Timeout()
    monkeypatch.setattr(news, "local_model", offline)
    result = news.analyze(candidates(), .48)
    assert "未完成" in result["状态"]
    assert news.rerank(candidates(), result).code.tolist() == candidates().code.tolist()
