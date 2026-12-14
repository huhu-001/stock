"""尾盘多日持有，按验证期选择退出规则及分类器。"""
from html import escape

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

from .overnight import COST, FACTORS, fit, market_prefix, select, stats

RULES = ("固定", "止盈2%", "止盈4%")


def add_returns(d, prev, times):
    g = d.groupby("code")
    entry = d["14:45"]
    valid = entry.gt(0) & entry.lt(prev * 1.098)
    # 首次触发后的下一根收盘成交。若该根无法卖出，保留未结算状态。
    pending = {rule: pd.Series(False, index=d.index) for rule in RULES[1:]}
    completed = {rule: pd.Series(np.nan, index=d.index) for rule in pending}
    for horizon in (1, 2, 3):
        future = g[times + ["idx"]].shift(-horizon)
        base = g["15:00"].shift(1 - horizon)
        valid = valid & future.idx.eq(d.idx + horizon) & base.gt(0)
        for t in times:
            price = future[t]
            valid = valid & price.gt(0)
            gross = price / entry - 1
            net = (gross - COST).where(valid & price.gt(base * .902))
            for rule, threshold in zip(pending, (.02, .04)):
                filled = pending[rule] & completed[rule].isna()
                completed[rule] = completed[rule].mask(filled, net)
                # 不跳过停牌或封跌停，避免用后续反弹价替代未成交价。
                completed[rule] = completed[rule].mask(filled & net.isna(), -np.inf)
                pending[rule] |= (gross >= threshold) | (gross <= -.03)
            if t == "14:30":
                d[f"net{horizon}日固定"] = net
                for rule, result in completed.items():
                    d[f"net{horizon}日{rule}"] = result.fillna(net).replace(-np.inf, np.nan)


def train(rows, rule, method):
    if method == "回归":
        return fit(rows, rule)
    key = "net" + rule
    data = rows.dropna(subset=[key])
    model = HistGradientBoostingClassifier(max_iter=45, max_leaf_nodes=7,
                                           min_samples_leaf=100, random_state=42,
                                           early_stopping=False)
    return model.fit(data[FACTORS], data[key] > 0)


def evaluate(d, dates):
    end = len(dates) - 1
    if end < 100 or d.empty or d.idx.max() != end:
        raise SystemExit("分钟线历史不足或当日无有效行情")
    first = end - 22
    start = first - 23
    early = d[d.idx < start - 3]
    valid = d[d.idx.between(start, first - 4)]
    test = d[d.idx.between(first, end - 3)]
    if min(test.date.nunique(), valid.date.nunique()) != 20:
        raise SystemExit("验证或测试期行情不完整")
    history = d[d.idx < first - 3]
    results, comparisons, trades = [], [], []
    for days in (1, 2, 3):
        choices = []
        for style in RULES:
            rule = f"{days}日{style}"
            for method in ("回归", "梯度提升"):
                picks = select(train(early, rule, method), valid)
                record = dict(阶段="验证", 模型=method, **stats(picks, rule))
                results.append(record)
                if record["结算"] >= 30:
                    choices.append(record)
        if not choices:
            raise SystemExit("有效验证交易不足 30 笔")
        best = max(choices, key=quality)
        comparisons.append(best)
    winner = max(comparisons, key=quality)
    for best in comparisons + [dict(卖点="09:45", 模型="回归")]:
        rule, method = best["卖点"], best["模型"]
        held = select(train(history, rule, method), test)
        results.append(dict(阶段="测试", 模型=method, **stats(held, rule)))
        trades.append(held.assign(策略=rule, 净收益=held["net" + rule]))
    models, live = {}, []
    for best in comparisons:
        rule = best["卖点"]
        results.append(dict(阶段="基准", 模型="同期候选", **stats(test[test.breadth >= .25], rule)))
        models[rule] = train(d[d.idx < end - 3], rule, best["模型"])
        live.append(select(models[rule], d[d.idx == end]).assign(策略=rule))
    return pd.DataFrame(results), pd.concat(trades), pd.concat(live), models, winner["卖点"]


def quality(row):
    return (row["平均净收益"] > 0, row["胜率"], row["平均净收益"], row["最差单笔"])


def run_swing(d, dates, pool, folder, bars):
    report, trades, picks, models, rule = evaluate(d, dates)
    folder.mkdir(parents=True, exist_ok=True)
    stamp = dates[-1].strftime("%Y%m%d")
    joblib.dump(dict(models=models, features=FACTORS, rule=rule, asof=stamp),
                folder / f"model_{stamp}.joblib")
    picks["name"] = picks.code.map(pool)
    daily = picks[picks.策略.str.startswith("1日")]
    picks = picks[["date", "code", "name", "14:30", "r1", "score", "策略"]]
    trades = trades[["date", "code", "14:30", "14:45", "策略", "score", "净收益"]]
    for prefix, table in [("report", report), ("trades", trades), ("picks", picks)]:
        table.to_csv(folder / f"{prefix}_{stamp}.csv", index=False, encoding="utf-8-sig")
    print(daily[["name", "code", "14:30", "r1", "策略"]].to_string(index=False))
    path = folder / f"swing_{stamp}.html"
    def table(rows):
        return rows.to_html(index=False, border=0, formatters={
            k: "{:.2%}".format for k in ("胜率", "平均净收益", "最差单笔")})

    links = []
    for p in picks.itertuples(index=False, name=None):
        _, code, name, price, change, score, strategy = p
        url = f"https://quote.eastmoney.com/{market_prefix(code)}{code}.html"
        links.append(f'<tr><td>{strategy}</td><td><a href="{url}" target="_blank" '
                     f'rel="noopener">{escape(name)}</a> {code}</td><td>{price:.2f}</td>'
                     f'<td>{change:+.2%}</td><td>{score*100:.1f}</td></tr>')
    path.write_text(f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>尾盘多日对照</title>
<style>body{{font:15px/1.7 system-ui;color:#183231;max-width:980px;margin:auto;padding:20px}}
h1{{font-size:24px}}h2{{font-size:18px}}section{{overflow:auto}}table{{width:100%;border-collapse:collapse}}
td,th{{white-space:nowrap;padding:9px;text-align:right;border-bottom:1px solid #dae5df}}
th{{background:#edf5ef}}a{{color:#185fa4}}strong{{color:#a14620}}</style>
<h1>{dates[-1]:%Y-%m-%d} · 尾盘多日对照</h1>
<p>验证期优先选择平均净收益为正的组合，再按胜率排序，选出 <strong>{rule}</strong>。
测试期最高值属于事后比较。每日信号可重叠，单笔均值不代表账户收益。</p>
<h2>测试信号日 {dates[-23]:%m/%d} 至 {dates[-4]:%m/%d}</h2>
<section>{table(report[report.阶段 != "验证"])}</section>
<details><summary>验证期全部 18 组结果</summary><section>{table(report[report.阶段 == "验证"])}</section></details>
<h2>14:30 研究名单</h2><section><table><tr><th>最长持有与止盈</th><th>股票</th>
<th>14:30 价格</th><th>当日涨幅</th><th>排序分</th></tr>{''.join(links) or '<tr><td>空仓</td></tr>'}</table></section>
<p>14:45 模拟买入。固定策略于到期日 14:30 退出。提前退出从次日起每 15 分钟检查，
触及止盈或下跌 3% 后按下一根收盘价卖出，最晚到期日 14:30。跳空可能扩大损失。
往返成本 {COST:.2%}，未成交信号不计胜率。当前成分股和未复权分钟线可能引入偏差。</p></html>""",
                    encoding="utf-8")
    from .swing_report import write_daily
    daily_path = folder / f"尾盘精选五股_{stamp}.html"
    write_daily(daily_path, daily, bars, dates, report)
    print(daily_path)
