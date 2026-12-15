"""技术共振观察名单与历史风险对照。"""
from html import escape

from .data import market_prefix
from .swing_report import spark


def write_page(path, live, bars, dates, report, test, window, summary, problems):
    cards = []
    for rank, (_, row) in enumerate(live.iterrows(), 1):
        url = f"https://quote.eastmoney.com/{market_prefix(row.code)}{row.code}.html"
        prices = bars[bars.code == row.code].sort_values("date").close.tail(20)
        cards.append(f"""<article>
<div class="stock"><b>0{rank}</b><div><a href="{url}" target="_blank" rel="noopener">{escape(row.名称)}</a>
<small>{row.code} · {escape(row.行业)}</small></div></div>
<div><strong>{row.收盘:.2f} 元</strong><small>当日 {row.涨幅:+.2%}　量比 {row.量比:.2f}</small></div>
<div>{row.依据}<small>模拟限价 {row.限价:.2f} 元　大单主动买占比 {row.大单买占比}</small></div>
<div>{spark(prices)}</div>
<details><summary>查看均线、MACD、KDJ</summary>
MA5 / 10 / 20　{row.MA5:.2f} / {row.MA10:.2f} / {row.MA20:.2f}　
DIF / DEA　{row.DIF:.3f} / {row.DEA:.3f}　
K / D / J　{row.K:.1f} / {row.D:.1f} / {row.J:.1f}</details></article>""")
    warning = "，".join(problems) if problems else "两段历史检查通过，仍需用新行情验证。"
    limit_table = summary.to_html(border=0, formatters={
        k: ("{:.3f}".format if k.endswith("%") else "{:.0f}".format) for k in summary
    }, na_rep="—")
    table = report.to_html(border=0, formatters={col: ("{:.0f}".format if col in ("信号", "有效")
                                                      else "{:.2f}".format) for col in report.columns},
                           na_rep="—")
    path.write_text(f"""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>技术共振 · {dates[-1]:%Y-%m-%d}</title>
<style>body{{max-width:1060px;margin:auto;padding:28px 5%;font:15px/1.7 system-ui;color:#193032;
font-variant-numeric:tabular-nums}}header,.stock{{display:flex;gap:15px;align-items:center}}
header{{justify-content:space-between;color:#116a61;border-bottom:3px solid;padding-bottom:12px}}
h1{{font-size:26px;margin-bottom:5px}}h2{{font-size:19px}}small{{display:block;color:#577072}}
article{{display:grid;grid-template-columns:1.1fr 1.1fr 1.9fr 137px;align-items:center;gap:8px;
border-bottom:1px solid #d8e4e1;padding:16px 0}}a{{color:#145a88;font-size:18px;font-weight:650}}
details{{grid-column:1/-1;color:#496368;font-size:13px}}summary{{cursor:pointer}}b{{color:#10877a}}
aside{{background:#fff4df;border-left:3px solid #b27625;padding:10px 14px}}
section{{overflow:auto}}table{{width:100%;border-collapse:collapse}}td,th{{white-space:nowrap;
text-align:right;padding:9px;border-bottom:1px solid #dae6e3}}thead,tbody tr:last-child{{background:#eaf5f2}}
footer{{font-size:13px;color:#536970;margin-top:14px}}
@media(max-width:800px){{article{{grid-template-columns:1fr 1fr}}article>div:nth-child(3){{grid-column:1/-1}}
article>div:nth-child(4){{grid-column:2;grid-row:1}}article>div:nth-child(2){{grid-column:1/-1}}}}</style>
</head><body><header><b>技术共振　/　沪深主板</b><span>{dates[-1]:%Y.%m.%d} 收盘</span></header>
<h1>{'空仓观察' if live.empty else f'模拟观察 · {len(live)} 只'}</h1>
<aside>{warning}</aside>{''.join(cards)}
<h2>调整版 · 限价模拟</h2>
<p>按净收益预测与下行风险排序。前段 {dates[-2*test-2*window-1]:%m/%d} 至 {dates[-test-2*window-2]:%m/%d}，
近段 {dates[-test-window]:%m/%d} 至 {dates[-window-1]:%m/%d}。两段均已用于研究，仍缺独立验证。</p>
<section>{limit_table}</section>
<p>模拟在次日开盘前设置信号收盘价的 98% 为上限，向下取整至分。最低价严格低于限价才计成交，
取开盘价和限价中较低者。买入后下一交易日按收盘估值。往返成本 0.2%，加倍为 0.4%。
同名单开盘买按全部可估值信号计算。均值区间按有成交的信号日整组重抽样 10000 次，取 2.5% 和 97.5% 分位，
未校正跨日相关性或参数选择。表中为限价策略历史模拟，空仓规则仅用于当期名单。</p>
<h2>原版开盘买对照 · {dates[-test-window]:%Y-%m-%d} 至 {dates[-window-1]:%Y-%m-%d}</h2>
<section>{table}</section><footer>次日收涨比较两个收盘价。其他指标以次日开盘模拟买入，开盘涨幅达到 9.8% 或行情不完整的记录不纳入交易估值。
可卖日盈利占比为第 2 至 5 日收盘扣除 0.2% 成本后为正的比例。平均最深浮亏按每笔买入后五日内最低价计算。
观察期不规定卖出日，跌停按市价估值。信号可重叠，不代表账户收益。行业及大单只供当日核对，不计分。当前主板股票池存在幸存者偏差。</footer></body></html>""",
                    encoding="utf-8")

