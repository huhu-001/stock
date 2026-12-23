"""Replay the December 2026 published ten. Run from the repository root."""
from pathlib import Path
import re

import pandas as pd


def load():
    root = Path("output/hot_predict")
    frames = []
    for day in pd.bdate_range("20261208", "20261224"):
        prev = day - pd.offsets.BDay()
        frame = pd.read_csv(root / f"其他条件合并前十_{prev:%Y%m%d}.csv", dtype={"code": str})
        html = (root / f"次日上涨预测_{day:%Y%m%d}.html").read_text()
        ids = re.findall(r"(?:sh|sz)([0-9]{6})[.]html", html)
        assert frame.code.tolist() == ids[:10] and frame.code.nunique() == 10
        assert pd.to_datetime(frame.date).eq(prev).all()
        frame["原序"] = range(1, 11)
        frame["预测日"] = day.strftime("%Y-%m-%d")
        frames.append(frame)
    x = pd.concat(frames, ignore_index=True)
    bars = []
    for code in x.code.unique():
        b = pd.read_csv(f"data/predict_cache/daily/{code}_qfq.csv")
        bars.append(b[["date", "open", "close"]].assign(code=code))
    prices = pd.concat(bars).rename(columns={"date":"预测日", "open":"当日开", "close":"当日收"})
    x = x.merge(prices, how="left", on=["预测日","code"], validate="1:1")
    x["收阳"] = (x.当日收 > x.当日开).where(x.当日开.gt(0) & x.当日收.gt(0)).astype("Int64")
    return x


def run():
    x = load()
    x["实体"] = x.close / x.open - 1
    x["上影"] = (x.high - x[["open","close"]].max(axis=1)) / x.close
    x["下影"] = (x[["open","close"]].min(axis=1) - x.low) / x.close
    x["安全"] = x.风险.map({"低":1,"中":0.5,"高":0})
    g = x.groupby("预测日")
    components = ["安全","支持条件数","合并分","支持条件平均测试净胜率%"]
    cols = components[1:]
    lo = g[cols].transform("min")
    scaled = (x[cols]-lo).div(g[cols].transform("max")-lo).fillna(1)
    scaled["安全"] = x.安全
    scaled = scaled[components]
    rules = {"原榜":-x.原序, "四项":scaled.sum(axis=1)}
    for col in components:
        rules["去"+col] = scaled.drop(columns=col).sum(axis=1)
    factors = dict(zip(components+["r1","r5","r20","volume_ratio","volatility","range",
                                   "position","实体","上影","下影","amount","gap"],
                       components+["日涨幅","五日涨幅","二十日涨幅","量比","波动率","振幅",
                                   "收盘位置","实体","上影","下影","成交额","跳空"]))
    for col, name in factors.items():
        assert x[col].notna().all(), col
        rules[name+"高"] = x[col]
        rules[name+"低"] = -x[col]
    daily = g.收阳.agg(["count","sum"]).rename(columns={"count":"有效","sum":"十只收阳"})
    daily.loc[daily.有效 != 10,"十只收阳"] = pd.NA
    results, ranks = [], {}
    for name, score in rules.items():
        keys = ["预测日", "分"]
        ascending = [True, False]
        if name == "四项" or name.startswith("去"):
            if name != "去合并分":
                keys.append("合并分")
                ascending.append(False)
            keys.append("code")
        else:
            keys.append("原序")
        order = x.assign(分=score).sort_values(keys, ascending=ascending+[True])
        rank = order.groupby("预测日").cumcount().reindex(x.index)+1
        ranks[name] = rank
        wins = x.收阳.where(rank <= 3).groupby(x.预测日).sum(min_count=3)
        daily[name] = wins.where(daily.有效.eq(10))
        row = {"规则":name}
        for phase, days in [("前六",daily.iloc[:6]),("后六",daily.iloc[6:12])]:
            v = days[name].dropna()
            row.update({phase+"有效天":len(v),phase+"全中":int(v.eq(3).sum()),
                        phase+"命中只":int(v.sum()),phase+"全错":int(v.eq(0).sum())})
        results.append(row)
    # Fixed order only. Realized prices are for retrospective counts.
    summary = pd.DataFrame(results)
    for rule in ["四项","去支持条件数","五日涨幅低","波动率低"]:
        x[rule+"序"] = ranks[rule]
    out = Path("output/top3_dec")
    out.mkdir(exist_ok=True)
    pairs = []
    for rule, rank in ranks.items():
        pair = x.assign(规则=rule,位次=rank).loc[rank <= 2,
            ["规则","预测日","位次","code","name","当日开","当日收","收阳"]]
        pairs.append(pair.sort_values(["预测日","位次"]))
    picks = pd.concat(pairs, ignore_index=True)
    hits = picks.pivot(index=["规则","预测日"],columns="位次",values="收阳").dropna()
    hits = hits.loc[hits.index.get_level_values("预测日") <= "2026-12-23"]
    metrics = pd.DataFrame({"第一收阳":hits[1], "两只全中":hits[1]&hits[2],
                            "至少一中":hits[1]|hits[2],"天数":1})
    early = metrics.index.get_level_values("预测日") <= "2026-12-15"
    report = pd.concat([m.groupby(level=0).sum().add_prefix(label)
                        for label,m in [("合计",metrics),("前六",metrics[early]),("后六",metrics[~early])]],axis=1).reindex(list(rules))
    report.to_csv(out/"前二对照.csv",encoding="utf-8-sig")
    picks.to_csv(out/"前二逐日.csv",index=False,encoding="utf-8-sig")
    detail = x[["预测日","code","name",*[k for k in x if k.endswith("序")],"当日开","当日收","收阳","date",*factors]]
    for name, frame in [("逐股",detail),("逐日",daily.reset_index()),("规则对照",summary)]:
        frame.to_csv(out / (name+".csv"),index=False,encoding="utf-8-sig")
    print("事后复盘，仅统计收阳，不用于选模。")
    print(daily[["有效","十只收阳","原榜","四项"]])


if __name__ == "__main__":
    run()
