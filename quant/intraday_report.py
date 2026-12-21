"""同一份盘后行情的盘中机会、持仓风险及逐笔回放。"""
from html import escape

import numpy as np
import pandas as pd

from .data import market_prefix
from .intraday import (EXTRA, GAP, MERGED, POOL, QLIB_FEATURES, evaluate,
                       exit_replay, prepare)
from .qlib_model import DOUBLE, QLIB_MODEL
from .swing_report import spark


def execution_summary(test_exec):
    """Format held-out execution stats. Empty samples must not print nan."""
    test_exec = test_exec or {}
    try:
        buys = int(test_exec.get("买入", 0) or 0)
        win = float(test_exec.get("净胜率%", np.nan))
        mean = float(test_exec.get("净均值%", np.nan))
        draw = float(test_exec.get("平均回撤%", np.nan))
    except (TypeError, ValueError):
        buys, win, mean, draw = 0, np.nan, np.nan, np.nan
    if buys <= 0 or not all(np.isfinite(value) for value in (win, mean, draw)):
        return "三模型合并策略测试期无有效样本，胜率、均值和浮亏不作统计。"
    return (f"三模型合并策略测试期在此规则下模拟买入 {buys} 笔，净胜率 "
            f"{win:.1f}%，单笔净均值 {mean:+.2f}%，"
            f"平均最深浮亏 {draw:.2f}%。这是历史模拟统计，无法保证下一笔结果。")


def trade_gate_passed(execution):
    """Enable entry prices only when both held-out periods clear the basic gate."""
    for phase in ("验证", "测试"):
        metrics = (execution or {}).get(phase)
        if not metrics:
            return False
        try:
            net_mean = float(metrics["净均值%"])
            net_win_rate = float(metrics["净胜率%"])
        except (KeyError, TypeError, ValueError):
            return False
        if not np.isfinite(net_mean) or not np.isfinite(net_win_rate):
            return False
        if net_mean <= 0 or net_win_rate <= 50:
            return False
    return True


def comparison(summary, winner, phase):
    rows = []
    for _, r in summary[summary.阶段 == phase].iterrows():
        label = r.规则 + (" · 原选" if r.规则 == winner else " · 追加" if r.规则 == EXTRA else "")
        values = "".join(f"<td>{r[field]:.1f}%</td>" for field in
                         ("当日达2%", "次日达2%", "三日达2%", "五日达2%", "浮亏达5%占比", "模拟净胜率%"))
        rows.append(f"<tr><td>{label}</td><td>{r.开盘成交}</td>{values}<td>{r['单笔净均值%']:+.2f}%</td></tr>")
    return f"""<section><table><thead><tr><th>规则</th><th>模拟买入</th><th>当日达 2%</th><th>次日达 2%</th>
<th>三日内达 2%</th><th>五日内达 2%</th><th>浮亏达 5%</th><th>净胜率</th><th>单笔净均值</th></tr></thead>
<tbody>{''.join(rows)}</tbody></table></section>"""


def model_watch_table(model_live, bars, direction_report=None):
    if model_live is None:
        return ""
    if model_live.empty:
        return """<h2>Qlib 收盘上涨模型</h2><p>这次没有算出 Qlib 上涨概率名单。</p>"""
    from .hot_predict import sort_stable
    ordered = sort_stable(model_live, "预测概率").head(10)
    rows = []
    for rank, (_, row) in enumerate(ordered.iterrows(), 1):
        url = f"https://quote.eastmoney.com/{market_prefix(row.code)}{row.code}.html"
        series = bars[bars.code == row.code].sort_values("date").close.tail(20)
        rows.append(f"""<tr><td>{rank}</td>
<td><a href="{url}" target="_blank" rel="noopener">{escape(row['name'])}</a><small>{row.code}</small></td>
<td>{row.close:.2f}</td><td>{row.r1:+.2%}</td><td>{row['预测概率']:.1%}</td>
<td>{row.风险}</td><td>{spark(list(series))}</td></tr>""")
    test_rows = (direction_report[direction_report.阶段 == "测试"]
                 if direction_report is not None and not direction_report.empty else pd.DataFrame())
    evidence = "测试期没有可对照的收盘结果。"
    if not test_rows.empty and "入选收盘上涨%" in test_rows:
        values = [f"{r.模型}前五收盘上涨 {r['入选收盘上涨%']:.1f}%，全体 {r['全体收盘上涨%']:.1f}%"
                  for _, r in test_rows.iterrows() if pd.notna(r["入选收盘上涨%"])]
        evidence = "；".join(values) if values else evidence
    return f"""<h2>Qlib 收盘上涨模型</h2><p>LightGBM 与 DoubleEnsemble 先按平均上涨概率选出前十，再按风险、涨跌幅和预测概率等权综合分排列。
不要求当天收涨，也不使用 0.5 分数线。
输入包含近 1/3/5/20 日涨幅、当日量比、日内收盘位置、跳空、20 日高点突破、成交额、相对市场涨幅、MA5/MA20、近 5 日量比和市场上涨家数。
测试期 {evidence}。表中的预测概率是两个模型的平均值，不是已经校准过的单股保证。</p>
<section><table><thead><tr><th>排名</th><th>股票</th><th>收盘</th><th>今日涨幅</th>
<th>预测概率</th><th>风险</th><th>近 20 日</th></tr></thead>
<tbody>{''.join(rows)}</tbody></table></section>"""


def write_page(path, summary, live, winner, bars, dates, legacy, reviewed=None,
               model_live=None, execution=None):
    test = summary[summary.阶段 == "测试"].set_index("规则")
    valid = summary[summary.阶段 == "验证"].iloc[0]
    chosen, study, pool = test.loc[winner], test.loc[EXTRA], test.loc[POOL]
    ex = execution or {}
    valid_exec, test_exec = ex.get("验证", {}), ex.get("测试", {})
    trade_gate = trade_gate_passed(ex)
    cards = []
    for _, r in live.iterrows():
        url = f"https://quote.eastmoney.com/{market_prefix(r.code)}{r.code}.html"
        series = bars[bars.code == r.code].sort_values("date").close.tail(20)
        if trade_gate:
            low = round(float(r.close) * .97 + 1e-8, 2)
            high = round(float(r.close) * 1.03 + 1e-8, 2)
            entry_cell = f"{low:.2f}–{high:.2f}<small>成交价 P：止盈 ≥ 1.04P，止损 ≤ 0.97P</small>"
        else:
            entry_cell = "暂不生成买入区间<small>仅作观察</small>"
        cards.append(f"""<tr><td><a href="{url}" target="_blank" rel="noopener">{escape(r['name'])}</a>
<small>{r.code} · {int(r.get('模型数', 1))}/3 模型同选</small></td><td>{r.close:.2f}</td><td>{r.r1:+.2%}</td><td>{r.r5:+.2%}</td>
<td>{r.volume_ratio:.2f}</td><td>{entry_cell}</td><td>{spark(list(series))}</td></tr>""")
    matrix = []
    for label, period, count in [("买入日 · 不可卖", "当日", "开盘成交"), ("首个可卖日", "次日", "次日有效"),
                                 ("前 3 个可卖日", "三日", "三日有效"), ("前 5 个可卖日", "五日", "完整路径")]:
        cols = [period + x for x in ("高于买价%", "达1%", "达2%")]
        vals = "".join(f"<td>{study[c]:.2f}%</td>" for c in cols)
        matrix.append(f"<tr><td>{label}</td><td>{study[count]}</td>{vals}<td>{pool[cols[-1]]:.2f}%</td></tr>")
    stamp = dates[-1].strftime("%Y%m%d")
    extra = news_block(reviewed, stamp) if reviewed else ""
    model_tables = ""
    heading = "消息复核后前五" if reviewed else "市场分组实验前五"
    if MERGED in set(live.get("规则", [])):
        heading = "三模型合并前五"
    execution_html = f"""<h2>执行规则与历史留出回放</h2>
<p>次日开盘相对报告收盘价在 −3% 至 +3%（含）才买。低于区间视为异常跳空不接，高于区间不追。
买入后第 1 至第 3 个交易日内，止盈 +4%，止损 −3%，触发后退出；都未触发则第 3 日收盘退出。
若同一天最高价和最低价同时触及止盈止损，回放按先止损处理。费用按往返 0.2%。</p>
<p>{execution_summary(test_exec)}</p>"""
    if not trade_gate:
        execution_html += """<aside>买入门槛未通过：验证段和测试段必须同时达到净均值为正、净胜率高于 50%。
当前结果未达到，因此名单仅供观察，报告不生成买入价带。</aside>"""
    execution_html += """<p>次日收盘后运行命令
<code>.venv-qlib/bin/python main.py hot_predict --refresh --qlib</code>。
若要启用盘后新闻复核，再加 <code>--news</code>。脚本完成后打开同目录的
<code>output/hot_predict/盘中观察_YYYYMMDD.html</code>。</p>"""
    path.write_text(f"""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>盘中观察 · {dates[-1]:%Y-%m-%d}</title>
<style>
body{{font:15px/1.65 system-ui,sans-serif;color:#173334;max-width:1080px;margin:auto;padding:28px 4%;
font-variant-numeric:tabular-nums}}header{{display:flex;justify-content:space-between;border-bottom:3px solid #13685e;
padding-bottom:12px;color:#126157}}a{{color:#185a92;text-underline-offset:4px}}h1{{font-size:25px;margin:24px 0 4px}}
h2{{font-size:19px;margin:24px 0 6px}}aside{{padding:12px 16px;background:#fff4df;border-left:4px solid #bf742a}}
p,footer,small{{color:#506468}}small{{display:block}}section{{overflow:auto}}table{{width:100%;border-collapse:collapse;
white-space:nowrap}}td,th{{padding:9px 12px;border-bottom:1px solid #dfebe7;text-align:right}}td:first-child,th:first-child{{text-align:left}}
th{{background:#edf5f3;font-size:13px}}svg{{vertical-align:middle}}summary{{cursor:pointer;color:#176453}}
details,footer{{margin-top:18px}}footer{{border-top:1px solid #c0d4cb;padding-top:14px;font-size:13px}}
</style></head><body>
<header><strong>HOT　/　沪深主板</strong><span>{dates[-1]:%Y.%m.%d} 收盘</span></header>
<h1>盘中上涨机会 · {'次日开盘计划' if trade_gate else '仅供观察'}</h1>
<aside>原先选出的「{winner}」在测试期单笔净均值 {chosen['单笔净均值%']:+.2f}%，同期候选池 {pool['单笔净均值%']:+.2f}%。
下表「市场分组」是看过首轮结果后增加的实验，单笔净均值 {study['单笔净均值%']:+.2f}%，尚未独立验证。</aside>
{extra}
<h2>下个交易日 · {heading}</h2>
<p>近五日平均上涨家数占比 {live.breadth.iloc[0]:.1%}。名单在收盘后固定。{('只在次日开盘满足下方价格带时按开盘价模拟买入，未满足不补选。' if trade_gate else '当前回测未达到买入门槛，名单仅作观察，不作为买入信号。')}股票名可查看东方财富行情。</p>
<section><table><thead><tr><th>观察股</th><th>信号收盘 / 元</th><th>今日</th><th>近 5 日</th><th>量比</th><th>{'开盘可买范围 / 元' if trade_gate else '交易状态'}</th><th>近 20 日</th></tr></thead>
<tbody>{''.join(cards)}</tbody></table></section>
{model_tables}
{execution_html}
<h2>原量化规则 · 盘中最高价相对买入价涨了多少</h2>
<p>测试信号日 {study.开始:%Y-%m-%d} 至 {study.结束:%Y-%m-%d}。市场分组共 {study.信号} 个信号，模拟买入 {study.开盘成交} 笔。
各期限按该段行情完整的笔数计算。三日、五日统计从首个可卖日起累计，排除买入日。</p>
<section><table><thead><tr><th>观察时段</th><th>有效笔数</th><th>高于买入价</th><th>达到 1%</th><th>达到 2%</th>
<th>同期候选池达 2%</th></tr></thead><tbody>{''.join(matrix)}</tbody></table></section>
<p>模拟持仓平均最深浮亏 {study['平均最深浮亏%']:.2f}%，最差单笔 {study['最差单笔%']:.2f}%。有 {study.近跌停} 笔到期近跌停按收盘估值，
{study.未估值} 笔缺失估值未计入净收益。未卖出前可能先出现大幅回撤。</p>
<h2>测试期 · 60 个信号日</h2>
{comparison(summary, winner, "测试")}
<details><summary>验证期 · {valid.开始:%Y-%m-%d} 至 {valid.结束:%Y-%m-%d}，40 个信号日</summary>
{comparison(summary, winner, "验证")}</details>
<details open><summary>模拟成交和选模方法</summary>
<p>原量价机会回放曾使用信号收盘价的 102% 作为开盘上限。此报告新增的实际执行规则改为开盘相对信号收盘 −3% 至 +3%，并回测止盈止损。
原盘中触达统计仍为事后最高价事件。另有旧版卖出模拟，从买入后首个交易日起挂买价上方 2% 的限价，向上取整至分。
日内最高严格超过限价才按限价与开盘价中较高者成交，未成交则第 5 个可卖日收盘估值。扣往返成本 0.2%。
若无法判断日内高低顺序，按先到低点估计浮亏。日线无法确保实际成交。</p>
<p>首轮五种规则只按验证期综合分选一项。综合分奖励在 1、3、5 个可卖日内涨到 1% 和 2%，扣除深度浮亏惩罚，计入模拟净收益。
市场分组另用 23 个量价因子，按上涨家数占比匹配历史权重。参照
<a href="https://github.com/microsoft/qlib/blob/main/qlib/contrib/data/loader.py">Qlib Alpha158</a> 的公开公式，历史回放未使用大模型或新闻。
使用当前主板股票池与前复权日线，有幸存者偏差。信号可重叠，未模拟资金占用。</p></details>
<footer><a href="盘中对比_{stamp}.csv">全部统计</a>　<a href="盘中明细_{stamp}.csv">逐笔回放</a>　
<a href="盘中观察_{stamp}.csv">原量化名单</a>　<a href="{escape(legacy.name)}">原收盘模型报告</a></footer></body></html>""", encoding="utf-8")


def publish(out, bars, base, dates, legacy, news=False, model="qwen3.5:latest", use_qlib=False):
    stamp = dates[-1].strftime("%Y%m%d")
    watch_csv = out / f"盘中观察_{stamp}.csv"
    if not use_qlib and watch_csv.exists():
        existing = pd.read_csv(watch_csv)
        if "规则" in existing.columns and (existing["规则"] == MERGED).any():
            page = out / f"盘中观察_{stamp}.html"
            print(f"未加 --qlib，保留已有三模型合并盘中报告 {page}")
            return page
    prepared = prepare(bars, base, dates)
    summary, history, live, winner = evaluate(prepared, dates,
                                             watch_count=10 if news else 5,
                                             qlib_dir=out / "qlib_runs" if use_qlib else None)
    direction_report = history.attrs.get("qlib_direction", pd.DataFrame())
    execution, strategy_trades = {}, {}
    if use_qlib:
        execution["Qlib收盘上涨回测"] = direction_report
        for phase in ("验证", "测试"):
            selected = history[(history.阶段 == phase) & (history.规则 == MERGED)]
            execution[phase], strategy_trades[phase] = exit_replay(selected, bars, dates)
    model_live = None
    if use_qlib:
        from .qlib_model import predict, probability_list
        last = len(dates) - 1
        train = prepared[prepared.day < last-GAP]
        sample = prepared[prepared.day == last]
        scores = predict(train, sample, QLIB_FEATURES, out / "qlib_runs", GAP)
        model_live = probability_list(sample, scores)
    reviewed = None
    if news:
        from .news import review_live
        reviewed = review_live(out, bars, live, dates[-1], model)
    live = live.head(5)
    keys = dict(date="信号日", code="代码", name="名称", close="收盘", r1="涨幅", r5="五日涨幅",
                volume_ratio="量比", cap="开盘上限不含", breadth="五日市场上涨占比")
    future = dict(entry="模拟买价", target="模拟目标", buy_peak="当日最高涨幅", peak1="次日最高涨幅",
                  peak3="三日最高涨幅", peak5="五日最高涨幅", exit_day="第几个可卖日",
                  exit_price="退出估值", draw="最深浮亏", blocked="近跌停", pnl="净收益")
    cols = ["规则", "排名", *keys]
    if "模型数" in live.columns:
        cols += ["模型数", "合并票分"]
    files = {"盘中对比": summary, "盘中观察": live[cols].rename(columns=keys),
             "盘中明细": history[["阶段", *cols, *future]].rename(columns={**keys, **future})}
    if model_live is not None:
        model_cols = ["排名", *keys, "预测概率", QLIB_MODEL, DOUBLE, "风险"]
        files["Qlib模型观察"] = (model_live[model_cols].rename(columns=keys)
                               if not model_live.empty else pd.DataFrame(columns=[
                                   "排名", "信号日", "代码", "名称", "收盘", "涨幅",
                                   "五日涨幅", "量比", "开盘上限不含", "五日市场上涨占比",
                                   "预测概率", QLIB_MODEL, DOUBLE, "风险"]))
    if execution:
        files["合并模型执行回测"] = pd.DataFrame([
            {"阶段": phase, "规则": "开盘跳空[-3%,+3%] / 止盈4% / 止损3% / 最多3日", **metrics}
            for phase, metrics in execution.items()
            if phase in ("验证", "测试")
        ])
        if isinstance(direction_report, pd.DataFrame) and not direction_report.empty:
            files["Qlib收盘上涨回测"] = direction_report
        trades = pd.concat([t.assign(阶段=phase) for phase, t in strategy_trades.items()
                            if not t.empty], ignore_index=True) if any(
                                not t.empty for t in strategy_trades.values()) else pd.DataFrame()
        if not trades.empty:
            files["合并模型逐笔执行"] = trades
    for name, frame in files.items():
        frame.to_csv(out / f"{name}_{stamp}.csv", encoding="utf-8-sig", index=False)
    page = out / f"盘中观察_{stamp}.html"
    write_page(page, summary, live, winner, bars, dates, legacy,
               model_live=model_live, execution=execution)
    test = summary[(summary.阶段 == "测试") & (summary.规则 == EXTRA)].iloc[0]
    print(f"盘中观察 · 追加实验，首个可卖日曾涨 2% 占 {test['次日达2%']:.1f}%，"
          f"模拟单笔净均值 {test['单笔净均值%']:+.2f}%，仅供跟踪。")
    print(page)
    if reviewed:
        combined = out / f"消息观察_{stamp}.html"
        write_page(combined, summary, reviewed[0].head(5), winner, bars, dates, legacy,
                   reviewed, model_live, execution)
        print(combined)
    return page


def news_block(reviewed, stamp):
    ranked, info, snapshot = reviewed
    links = []
    for item in info["资料"]:
        num = item["编号"]
        sent = "提交模型" if num in info["送审编号"] else "存档"
        links.append(f'<li id="item{num}">{escape(item["时间"])} · {escape(item["代码"])} · '
                     f'{escape(item["来源"])} · {sent}　<a href="{escape(item["链接"])}" '
                     f'target="_blank" rel="noopener">{escape(item["标题"])}</a></li>')
    changes = []
    for _, r in ranked.iterrows():
        ref = f' <a href="#item{r.依据编号}">#{r.依据编号}</a>' if r.依据编号 else ""
        changes.append(f"<tr><td>{escape(r['name'])}</td><td>{r.原排名}</td><td>{r.排名}</td>"
                       f"<td>{r.调整:+d}</td><td>{escape(r.消息)}{ref}</td></tr>")
    unavailable = "、".join(info["数据缺失"])
    status = escape(info["状态"])
    status += " · " + (escape(info["风格"]) if status == "已复核" else "保留量化原排名")
    return f"""<h2>消息复核 · {status}</h2>
<p>截至 {escape(info['时点'])}，采集 {len(links)} 条，选取 {len(info["送审编号"])} 条。模型为本机 {escape(info['模型'])}。
{escape(info['市场依据'])} {('来源异常 ' + escape(unavailable)) if unavailable else ''}</p>
<aside>行情回放仅适用于原量化规则。消息调整从本期开始记录，尚无历史业绩。未取得消息不代表没有风险。</aside>
<details open><summary>原量化前十与复核后顺序</summary>
<section><table><thead><tr><th>股票</th><th>原排名</th><th>复核排名</th><th>调整分</th><th>事件</th></tr></thead>
<tbody>{''.join(changes)}</tbody></table></section>
<p>原名次减调整分后越小越靠前，同分保留原顺序。防守时五日涨幅超过 8% 或量比超过 2 扣 2 分。
进取时当日涨幅为正且不超过 4%、五日涨幅不超过 8%、量比大于 1 且不超过 2 加 1 分。通过标题核对的利好加 2 分、风险扣 3 分，风险优先。</p></details>
<details><summary>查阅消息来源与时间</summary><p>东方财富公司公告近七天、个股新闻近三天、财联社当日快讯。
检索只覆盖部分报道，财联社链接指向电报列表。模型读取标题和摘要。</p><ol>{''.join(links)}</ol>
<a href="{snapshot.name}">本次消息快照</a>　<a href="消息复核_{stamp}.csv">全部复核排名</a>　
<a href="盘中观察_{stamp}.html">未调整的量化前五</a></details>"""
