"""单日尾盘报告。"""
from html import escape

from .data import market_prefix

STYLE = """
body{margin:0 auto;padding:32px 5%;max-width:1120px;color:#192929;font:15px/1.65 system-ui,sans-serif;font-variant-numeric:tabular-nums}
header{display:flex;justify-content:space-between;border-bottom:3px solid #193f38;padding-bottom:12px;color:#236258}h1{font-size:28px;margin:24px 0 4px}p{margin:6px 0 20px;color:#536064}table{width:100%;border-collapse:collapse}th,td{text-align:right;padding:11px 8px;border-bottom:1px solid #dce5e3}th{font-size:13px;background:#edf5f3;color:#405d58}td:first-child,th:first-child,td:nth-child(2),th:nth-child(2){text-align:left}td:first-child{color:#667477}small{display:block;color:#63737b}strong{font-size:17px}.up{color:#ba3039}.down{color:#097653}svg{vertical-align:middle}h2{font-size:18px;margin:24px 0 8px}aside{border-left:3px solid #c48120;padding:6px 15px;margin:18px 0;background:#fff9ee}footer{font-size:13px;color:#526064;border-top:1px solid #ccd7d6;padding-top:14px}
a{color:#175ba5;text-underline-offset:4px}a:hover{color:#073265}.zone{white-space:nowrap;font-weight:600}svg{max-width:100%}
@media(max-width:1020px){body{padding:18px 4%;font-size:14px}h1{font-size:23px}table,tbody{display:block}thead{display:none}tr{display:grid;grid-template-columns:1fr 1fr 1fr 1fr;border-top:1px solid #ccc;padding:10px 0}td{border:0;padding:2px;text-align:left}td:first-child{display:none}td:nth-child(2){grid-column:1/3;grid-row:1}td:last-child{grid-column:3/5;grid-row:1}td:before{display:block;font-size:12px;color:#536064}td:nth-child(3):before{content:"14:30 价格"}td:nth-child(4):before{content:"今日涨幅"}td:nth-child(5):before{content:"5 日涨幅"}td:nth-child(6):before{content:"20 日量比"}}
@media(max-width:1020px){td.zone{grid-column:span 2;margin-top:6px}td.zone.up:before{content:"止盈参考 / 元"}td.zone.down:before{content:"止损参考 / 元"}}
"""


def spark(values):
    low = min(values)
    span = max(values) - low or 1
    points = " ".join(f"{7*i},{39-36*(v-low)/span:.1f}" for i, v in enumerate(values))
    return (f'<svg viewBox="-2 0 137 42" width="137" height="42" role="img">'
            f'<title>{" / ".join(f"{v:.2f}" for v in values)}</title>'
            f'<polyline points="{points}" fill="none" stroke="#2866bd" stroke-width="2"/></svg>')


def change(value):
    color = "up" if value > 0 else "down"
    return f'<td class="{color}">{value:+.2%}</td>'


def write_daily(path, daily, bars, dates, report, rule):
    test = report[(report.阶段 == "测试") & (report.卖点 == rule)].iloc[0]
    valid = report[(report.阶段 == "验证") & (report.卖点 == rule)
                   & (report.模型 == test.模型)].iloc[0]
    target = .02 if "止盈2%" in rule else .04 if "止盈4%" in rule else None
    rows = []
    for rank, (_, row) in enumerate(daily.iterrows(), 1):
        code, price = row.code, row["14:30"]
        url = f"https://quote.eastmoney.com/{market_prefix(code)}{code}.html"
        history = bars[bars.code == code].sort_values("day")
        values = history.groupby(history.day.dt.date).close.last().tail(20)
        take = f"{price*(1+target):.2f}" if target else "到期退出"
        stop = f"{price*.97:.2f}" if target else "无"
        rows.append(f"""<tr><td>{rank:02}</td><td><strong><a href="{url}" target="_blank"
rel="noopener noreferrer">{escape(row['name'])}</a></strong><small>{code}</small></td>
<td>{price:.2f}</td>{change(row.r1)}{change(row.r5)}<td>{row.volume_ratio:.2f}×</td>
<td class="zone up">{take}</td><td class="zone down">{stop}</td><td>{spark(values)}</td></tr>""")
    cleared = valid["平均净收益"] > 0
    note = (f"止盈 +{target:.0%}，止损 −3%。表中按 14:30 价格估算，实际以成交价重算。"
            "次日起每 15 分钟检查，触发后按下一根线收盘价模拟卖出，跳空可能扩大损失。"
            if target else "本期采用固定时间退出。")
    if not cleared:
        note = "验证期扣完成本后单笔均值为负，这组没有通过检验，名单只作对照。" + note
    title = (f"{dates[-1]:%m 月 %d 日} · {rule} · {len(rows)} 只" if rows else "今日空仓观察")
    path.write_text(f"""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title><style>{STYLE}</style></head><body>
<header><b>HOT　/　A 股尾盘研究</b><span>{dates[-1]:%Y.%m.%d} 14:30</span></header>
<h1>{title}</h1><p>14:30 选股　·　14:45 模拟买入　·　规则 {escape(rule)}，由验证期选出</p>
<table><thead><tr><th>排名</th><th>股票</th><th>14:30 价格</th><th>今日涨幅</th><th>5 日涨幅</th>
<th>同期量比</th><th>止盈参考 / 元</th><th>止损参考 / 元</th><th>近 20 日走势</th></tr></thead>
<tbody>{''.join(rows)}</tbody></table><aside>{note}</aside>
<h2>{escape(str(test.模型))} · 验证期优先</h2>
<p>验证期胜率 {valid.胜率:.2%}，平均净收益 {valid.平均净收益:+.2%}。
同规则测试期 {dates[-23]:%m/%d} 至 {dates[-4]:%m/%d}，可结算 {test.结算} 笔，
净胜率 {test.胜率:.2%}，平均净收益 {test.平均净收益:+.2%}。
测试期更高的胜率不作为选择依据，也不代表个股上涨概率。</p>
<footer>新浪未复权行情。折线末点为当日 14:30 价格，此前为每日收盘价。量比采用近 20 日同期均量。
模拟往返成本 0.2%，未成交记录不计胜率。仅供研究。</footer></body></html>""", encoding="utf-8")
