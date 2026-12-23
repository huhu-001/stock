#!/usr/bin/env python33
"""A股量化工具 —— 命令行入口

示例:
  python3 main.py strategies                          # 查看内置策略
  python3 main.py screen -s macd -u hs300 --report    # 沪深300中今天出现 MACD 金叉的股票
  python3 main.py screen -s ma_cross,macd -u all -l 3 # 全市场活跃股近3日均线/MACD信号
  python3 main.py screen -s multi_factor --top 30     # 多因子打分前30
  python3 main.py monitor                             # 盘中监控自选股
  python3 main.py chart 600519 -s macd,mean_reversion # 生成个股K线图
  python3 main.py tail                                # 尾盘选股（建议每天 14:30 运行）
  python3 main.py hot                                 # 热门强势选股（全市场主板，与 tail 双轨并行）
  python3 main.py hot_predict --refresh               # 盘后更新日线、回测并预测
  python3 main.py resonance --refresh                 # 盘后技术共振与下行风险观察
  python3 main.py tail --backtest                     # 回测两个尾盘模型（反转规则 vs ML）
  python3 main.py tail -m ml                          # 以 ML 模型为主输出
  python3 main.py tail --fast                         # 只跑三个模型，跳过扩展数据评估
  python3 main.py market                              # 市场情绪温度（涨跌停/封板率/连板/升贴水/主线）
  python3 main.py factors                             # 复盘各经验因子的次日命中率（校准综合评估权重）
  python3 main.py auction                             # 次日 9:25 后：竞价验证昨日选股
  python3 main.py rally --refresh                     # 14:30 尾盘买、次日冲高卖，单独出表
  python3 main.py rally --watch                       # 次日盯盘，冲高就卖
  加 --demo 可使用离线模拟数据体验全部功能
"""
from __future__ import annotations

import argparse
import warnings
import logging
import sys
import webbrowser
from pathlib import Path

warnings.filterwarnings("ignore", message=".*OpenSSL.*")
warnings.filterwarnings("ignore", category=FutureWarning)

import pandas as pd

from quant import strategies as S
from quant.config import load_config
from quant.data import make_provider, norm_code
from quant.timeutil import now_cn

pd.set_option("display.unicode.east_asian_width", True)
pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 30)
pd.set_option("display.max_rows", 200)

DISCLAIMER = "⚠ 仅供学习研究，不构成投资建议。股市有风险，入市需谨慎。"


def _split(s: str) -> list[str]:
    return [x.strip() for x in s.split(",") if x.strip()]


def _open(path: Path, no_open: bool):
    print(f"报告已生成: {path}")
    if not no_open:
        try:
            webbrowser.open(path.resolve().as_uri())
        except Exception:  # noqa: BLE001
            pass


def cmd_strategies(args, cfg):
    print("内置策略:\n")
    for name, cls in S.REGISTRY.items():
        params = (cfg.get("strategies") or {}).get(name, getattr(cls, "defaults", {}))
        if name == "multi_factor":
            params = {k: v["weight"] for k, v in (params.get("factors") or {}).items()}
        print(f"  {name:<16}{cls.label}\n  {'':<16}{cls.description}\n  {'':<16}参数: {params}\n")


def cmd_screen(args, cfg):
    from quant import screener
    from quant.report import build_report

    provider = make_provider(cfg, demo=args.demo)
    names = _split(args.strategy)
    if names == ["all"]:
        names = list(S.TECHNICAL)
    for n in names:
        if n not in S.REGISTRY:
            raise SystemExit(f"未知策略 {n}，可选: {', '.join(S.REGISTRY)}")
    out_dir = Path(cfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = now_cn().strftime("%Y%m%d_%H%M")
    spot = screener.get_spot_safe(provider)

    if "multi_factor" in names:
        if spot is None:
            raise SystemExit("多因子选股需要实时行情快照，获取失败，请稍后重试。")
        res = screener.screen_multi_factor(provider, cfg, top=args.top, spot=spot)
        print(f"\n多因子打分 Top {args.top}（过滤后股票池 "
              f"{len(screener.apply_universe_filters(spot, cfg['universe']))} 只）:\n")
        print(res.to_string(index=False) if not res.empty else "无结果")
        csv = out_dir / f"screen_multi_factor_{stamp}.csv"
        res.to_csv(csv, index=False, encoding="utf-8-sig")
        print(f"\n结果已保存: {csv}")
        if args.report and not res.empty:
            tech = [n for n in names if n != "multi_factor"] or list(S.TECHNICAL)
            hist = provider.daily_batch(res["代码"].head(args.charts),
                                        max_workers=int(cfg["data"]["max_workers"]))
            p = build_report(f"多因子选股 Top {args.top}", res, hist, tech,
                             out_dir / f"report_multi_factor_{stamp}.html",
                             max_charts=args.charts, subtitle="因子: " + ", ".join(
                                 (cfg["strategies"].get("multi_factor") or {}).get("factors", {})),
                             cfg=cfg)
            _open(p, args.no_open)
        names = [n for n in names if n != "multi_factor"]
        if not names:
            print("\n" + DISCLAIMER)
            return

    res, hist = screener.screen_technical(provider, cfg, names, universe=args.universe,
                                          lookback=args.lookback, direction=args.direction,
                                          spot=spot)
    label = "/".join(S.REGISTRY[n].label for n in names)
    print(f"\n{label} · 股票池 {args.universe} · 近 {args.lookback} 日 · "
          f"{ {'buy': '买入', 'sell': '卖出', 'both': '买卖'}[args.direction]}信号: "
          f"{res['代码'].nunique() if not res.empty else 0} 只\n")
    print(res.to_string(index=False) if not res.empty else "没有符合条件的股票。")
    if not res.empty:
        csv = out_dir / f"screen_{'_'.join(names)}_{stamp}.csv"
        res.to_csv(csv, index=False, encoding="utf-8-sig")
        print(f"\n结果已保存: {csv}")
    if args.report:
        p = build_report(f"选股结果 · {label}", res, hist, names,
                         out_dir / f"report_{'_'.join(names)}_{stamp}.html",
                         max_charts=args.charts,
                         subtitle=f"股票池 {args.universe} · 近 {args.lookback} 日信号", cfg=cfg)
        _open(p, args.no_open)
    print("\n" + DISCLAIMER)


def cmd_monitor(args, cfg):
    from quant.monitor import Monitor
    from quant.notifier import Notifier

    provider = make_provider(cfg, demo=args.demo)
    if args.codes:
        cfg["watchlist"] = [{"code": norm_code(c)} for c in _split(args.codes)]
    ncfg = cfg["monitor"]["notify"]
    if args.no_notify:
        ncfg = {**ncfg, "macos": False, "webhook": {}}
    notifier = Notifier(ncfg, Path(cfg["output_dir"]) / "alerts.log")
    m = Monitor(provider, cfg, notifier,
                strategy_names=_split(args.strategy) if args.strategy else None,
                interval=args.interval)
    print(DISCLAIMER)
    try:
        m.run(once=args.once, force=args.force or args.demo)
    except KeyboardInterrupt:
        print("\n已退出监控。")


def cmd_chart(args, cfg):
    from quant.report import build_report

    provider = make_provider(cfg, demo=args.demo)
    names = _split(args.strategy) if args.strategy else list(S.TECHNICAL)
    codes = [norm_code(c) for c in args.codes]
    hist = provider.daily_batch(codes, max_workers=int(cfg["data"]["max_workers"]))
    try:
        sl = provider.stock_list()
        nm = dict(zip(sl["code"], sl["name"]))
    except Exception:  # noqa: BLE001
        nm = {}
    rows = []
    for c in codes:
        if c not in hist:
            print(f"未获取到 {c} 的数据")
            continue
        df = hist[c]
        row = {"代码": c, "名称": nm.get(c, ""), "日期": df.index[-1].strftime("%Y-%m-%d"),
               "收盘": round(df["close"].iloc[-1], 2)}
        for n in names:
            st = S.build(n, cfg)
            r = st.run(df)
            if not r.empty:
                row[st.label] = st.state(r.iloc[-1])
                last = r[r["signal"] != 0].tail(1)
                if not last.empty:
                    row[st.label] += f"（最近信号 {last.index[-1]:%m-%d} " \
                                     f"{'买' if last['signal'].iloc[-1] > 0 else '卖'}）"
        rows.append(row)
    table = pd.DataFrame(rows)
    print(table.to_string(index=False))
    stamp = now_cn().strftime("%Y%m%d_%H%M")
    p = build_report("个股技术分析", table, hist, names,
                     Path(cfg["output_dir"]) / f"chart_{'_'.join(codes)}_{stamp}.html",
                     max_charts=len(codes), subtitle="策略: " + ", ".join(names), cfg=cfg)
    _open(p, args.no_open)


def _has_sklearn() -> bool:
    try:
        import sklearn  # noqa: F401
        return True
    except ImportError:
        return False


def cmd_tail(args, cfg):
    from quant import tail
    from quant.notifier import Notifier
    from quant.report import build_report
    from quant.screener import get_spot_safe
    from quant.timeutil import is_trading_time

    provider = make_provider(cfg, demo=args.demo)
    out_dir = Path(cfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = now_cn().strftime("%Y%m%d_%H%M")
    args.universe = args.universe or tail.params(cfg)["universe"]
    models = (["short", "rule", "pattern", "trend", "ml"] if _has_sklearn()
              else ["short", "rule", "pattern", "trend"])
    if args.model == "ml" and "ml" not in models:
        raise SystemExit("ML 模型需要 scikit-learn，请执行: pip3 install scikit-learn")
    if "ml" not in models:
        print("提示：未安装 scikit-learn，只运行反转规则（pip3 install scikit-learn 可启用 ML 模型）")
    primary = args.model

    if args.backtest:
        summary, trades, curve = tail.backtest(provider, cfg, universe=args.universe,
                                               days=args.days, models=models)
        if summary.empty:
            raise SystemExit("回测没有可用数据。")
        print("\n尾盘选股 · 历史回测（以收盘价近似 14:30 买入，ML 为滚动训练）\n")
        short_tbl = summary.attrs.get("short")
        if short_tbl is not None:
            print(f"【{short_tbl.index.name}】\n")
            print(short_tbl.to_string())
            hold_tbl = summary.attrs.get("hold")
            if hold_tbl is not None:
                print(f"\n【{hold_tbl.index.name}】\n")
                print(hold_tbl.to_string())
            cal = summary.attrs.get("calib")
            if cal is not None:
                print("\n【大涨概率模型校准：预测概率越高，实际大涨比例是否越高】\n")
                print(cal.to_string())
            reg = summary.attrs.get("regime")
            if reg is not None:
                print("\n【反转模型按市场状态分解（验证市场择时）】\n")
                print(reg.to_string())
            print("\n【每日换仓（次日收盘卖出）对比】\n")
        print(summary.to_string())
        csv = out_dir / f"tail_backtest_trades_{stamp}.csv"
        trades.to_csv(csv, index=False, encoding="utf-8-sig")
        print(f"\n逐笔明细: {csv}")
        import plotly.graph_objects as go
        eq = (1 + curve.fillna(0)).cumprod()
        colors = {"rule": "#e03131", "pattern": "#f08c00", "trend": "#2f9e44", "ml": "#1c7ed6",
                  "benchmark": "#868e96"}
        labels = {"rule": "反转规则（扣成本）", "pattern": "尾盘回落型（扣成本）",
                  "trend": "趋势回踩（扣成本）", "ml": "ML模型（扣成本）", "benchmark": "股票池等权"}
        fig = go.Figure([go.Scatter(x=eq.index, y=eq[c], name=labels[c],
                                    line=dict(color=colors[c])) for c in eq.columns])
        fig.update_layout(title="净值曲线（每日换仓）", template="plotly_white", height=420,
                          legend=dict(orientation="h", y=1.08))
        tbl = summary.reset_index().rename(columns={summary.index.name: "指标"}).astype(str)
        st_tbl = summary.attrs.get("short")
        ext = [("短线卖法回测（" + st_tbl.index.name + "）", st_tbl.reset_index().rename(
            columns={st_tbl.index.name: "模型"}).astype(str))] if st_tbl is not None else []
        ht = summary.attrs.get("hold")
        if ht is not None:
            ext.append(("持有天数与成本（" + ht.index.name + "）",
                        ht.reset_index().rename(columns={ht.index.name: "策略"}).astype(str)))
        p = build_report("尾盘选股 · 历史回测", tbl, None, [], out_dir / f"tail_backtest_{stamp}.html",
                         subtitle=f"股票池 {args.universe} · {summary.index.name}", cfg=cfg,
                         extra_tables=ext,
                         extra_html="<div class='chart'>" + fig.to_html(
                             full_html=False, include_plotlyjs="directory") + "</div>")
        _open(p, args.no_open)
        print("\n" + DISCLAIMER)
        return

    if not is_trading_time() and not args.demo:
        print("提示：当前不在交易时段，将使用最新行情（收盘后即为收盘数据）。")
    _now_t = now_cn()
    if is_trading_time() and (_now_t.hour, _now_t.minute) < (14, 30) and not args.demo:
        print("⚠ 现在还不到 14:30：模型是按“尾盘/收盘数据”训练的，盘中早些时候运行，"
              "当天的K线还没走完，名单每次运行都可能变，结果不可靠。建议 14:30 以后再运行。")
    spot = get_spot_safe(provider)
    if spot is None:
        print("⚠ 实时行情获取失败，将使用缓存中最近一个交易日的收盘数据。")

    # 1) 复盘之前的选股（两个模型分别统计）
    extra = []
    for m in models + ["combo"]:
        rev_sum, rev_detail = tail.review(provider, cfg, spot=spot, model=m)
        if rev_sum.empty:
            continue
        print(f"\n📋 {tail.MODELS[m]} · 历史选股复盘（相对选股价）:\n")
        print(rev_sum.tail(10).to_string(index=False))
        done = rev_detail[rev_detail["状态"] == "已收盘"]
        if not done.empty:
            print(f"\n  累计 {len(done)} 笔：次日收盘平均 {done['次日收盘%'].mean():+.2f}%，"
                  f"上涨占比 {(done['次日收盘%'] > 0).mean() * 100:.0f}%，"
                  f"次日最高平均 {done['次日最高%'].mean():+.2f}%")
        extra.append((f"{tail.MODELS[m]} · 历史选股复盘", rev_sum.tail(15)))
    if args.review:
        return

    # 2) 今日选股（各模型）
    results, hist, errors = tail.pick_live(provider, cfg, spot=spot, universe=args.universe,
                                           models=models)
    short_info = results.pop("_short_info", None)
    short_all = results.pop("short", None)
    for m, err in errors.items():
        print(f"⚠ {tail.MODELS[m]} 运行失败: {err}")
    others = [m for m in models if m != "short"]
    if args.verbose_models:
        for m in others:
            res = results.get(m)
            if res is None:
                continue
            print(f"\n— {tail.MODELS[m]}（参考）—\n")
            print(res.to_string(index=False) if not res.empty else "没有可用数据。")
    for m in others:
        if results.get(m) is not None:
            tail.save_picks(results[m], out_dir, model=m)

    # 3) 扩展数据：市场情绪 + 风险过滤（公告/ST/低价/放量跳水等）
    combo, market, full = None, None, None
    if args.fast or args.demo:
        print("\n（已跳过扩展数据评估：--fast 或 --demo）")
    else:
        from quant import deep
        from quant.marketdata import MarketData
        md = MarketData(Path(cfg["data"]["cache_dir"]).parent / "archive",
                        big_order_amount=float(cfg.get("deep", {}).get("big_order_amount", 2e5)))
        cand = dict(results) if args.verbose_models else {}
        if short_all is not None:
            cand["short"] = short_all
        try:
            combo, full, market = deep.run_deep(md, cand, tail.MODELS, hist, spot, cfg)
        except Exception as e:  # noqa: BLE001
            print(f"⚠ 扩展数据评估失败：{e}")
        if market:
            print("\n🌡 " + deep.market_text(market))
        st = md.status_table()
        if not st.empty:
            print("数据来源：" + "；".join(f"{r['数据']} {r['来源/状态']}" for _, r in st.iterrows()))
        if combo is not None and not combo.empty:
            tail.save_picks(combo.drop(columns=["排名"]).rename(columns={"综合分": "得分"})
                            .assign(排名=range(1, len(combo) + 1)), out_dir, model="combo")

    # 4) 短线精选（主输出）
    sp = tail.params(cfg)["short"]
    short = pd.DataFrame()
    if short_all is not None and not short_all.empty:
        short = short_all.copy()
        if full is not None and not full.empty:
            bad = full[full["剔除"]]
            reasons = dict(zip(bad["代码"], bad["扣分项"].fillna("")))
            dropped = short[short["代码"].isin(reasons)]
            for _, r in dropped.iterrows():
                print(f"  剔除 {r['名称']}({r['代码']})：{reasons[r['代码']][:60]}")
            short = short[~short["代码"].isin(reasons)]
            extra_cols = full.set_index("代码")[[c for c in ("趋势", "尾盘形态", "大单主动买占比")
                                                 if c in full.columns]]
            short = short.join(extra_cols, on="代码")
        short = tail.select_quota(short, sp)
    ok = bool(short_info and short_info["ok"])
    m5 = short_info["market_5d"] if short_info else float("nan")
    watch = bool(short_info and short_info.get("watch"))
    pool_p_up = short_info.get("pool_p_up", float("nan")) if short_info else float("nan")
    base_up = short_info.get("base_up", float("nan")) if short_info else float("nan")
    pool_edge = short_info.get("pool_edge", float("nan")) if short_info else float("nan")
    temp_score = None if market is None else market.get("score")
    heat = tail.sentiment_watch_reason(sp, temp_score)
    if heat == "overheat":
        short = short.iloc[0:0] if short is not None else pd.DataFrame()
        watch = True
    big_col = f"明日大涨≥{sp['big_move'] * 100:.0f}%概率%"
    if short.empty:
        if heat == "overheat":
            print(f"\n🎯 {now_cn():%Y-%m-%d %H:%M} 今日空仓观望：市场情绪过热"
                  f"（温度 {temp_score}/100 ≥ {float(sp['max_temp']):.0f}），"
                  f"过热次日高位票容易打止损，不推荐开新仓。\n")
        elif watch:
            print(f"\n🎯 {now_cn():%Y-%m-%d %H:%M} 今日空仓观望：全池平均上涨概率 {pool_p_up * 100:.1f}%，"
                  f"比近期基准（{base_up * 100:.1f}%）{pool_edge * 100:+.1f} 个百分点，"
                  f"低于要求的 {sp['min_pool_edge'] * 100:+.1f}，模型整体偏空，不推荐。\n")
        else:
            print("没有可用数据。")
    else:
        gates = []
        if sp.get("min_pool_edge") is not None:
            gates.append(f"全池上涨概率较近期基准 {pool_edge * 100:+.1f} 个百分点（要求 ≥ "
                         f"{sp['min_pool_edge'] * 100:+.1f}）")
        if float(sp.get("min_p_up_pct") or 0) > 0:
            gates.append(f"个股上涨概率排在池内前 {(1 - sp['min_p_up_pct']) * 100:.0f}%")
        n_pat, n_trd = int(sp.get("n_pattern", 3)), int(sp.get("n_trend", 2))
        print(f"\n🎯 {now_cn():%Y-%m-%d %H:%M} 短线精选 Top {len(short)}"
              f"（{n_pat} 尾盘回落 + {n_trd} 趋势回踩，剔除空头与高波动；"
              f"建议持有 {int(sp['hold_days'])} 个交易日再卖）"
              + ("；闸门：" + "，".join(gates) if gates else "") + "\n")
        from quant import plan
        table = plan.build_table(short, full, hist, big_col)
        add = ["板块", "参考买入区间", "明日参考止盈", "严格止损", "核心逻辑"]
        short = short.drop(columns=[c for c in add if c in short.columns]).merge(
            table[["代码"] + add], on="代码", how="left")
        # 统一列顺序（终端 / CSV / HTML 一致）：得分后面紧跟 明日参考止盈、严格止损、参考买入区间
        front = ("排名", "代码", "名称", "现价", "涨幅%", "得分",
                 "明日参考止盈", "严格止损", "参考买入区间",
                 "换手%", "趋势", "尾盘形态", "入选依据",
                 big_col, "明日上涨概率%", "20日涨幅%", "距20日线%", "板块", "特征", "核心逻辑")
        cols = [c for c in front if c in short.columns]
        rest = [c for c in short.columns if c not in cols]
        short = short[cols + rest]
        print(short[cols].to_string(index=False))
        csv = out_dir / f"短线精选_{now_cn():%Y%m%d}.csv"
        short[cols].to_csv(csv, index=False, encoding="utf-8-sig")
        print(f"\n表格已保存（可用 Excel 打开）: {csv}")
        print("价位说明：买入区间、止盈、止损按个股近 14 日平均波动（ATR）计算，波动大的区间更宽；"
              "只是参考，没有经过回测，最终由你自己判断。")
        path = tail.save_picks(short, out_dir, model="short")
        if path:
            print(f"已保存: {path}（明天运行时自动复盘）")
    n_pat, n_trd = int(sp.get("n_pattern", 3)), int(sp.get("n_trend", 2))
    print(f"\n股票池近 5 日 {m5 * 100:+.1f}%。")
    print(f"说明：短线精选按固定配额选取 {n_pat} 只尾盘回落型 + {n_trd} 只趋势回踩"
          f"（剔除空头排列、前 {(1 - float(sp.get('max_vol_pct', 0.8))) * 100:.0f}% 高波动、RSI6>{sp.get('max_rsi6', 70)} 超买，不含 ML/反转，不足时另一侧顺延补齐），"
          f"每天最多 {int(sp['top_n'])} 只，建议持有 {int(sp['hold_days'])} 个交易日收盘卖；"
          f"情绪过热（温度≥{float(sp.get('max_temp') or 75):.0f}）空仓，冰点（温度<25）建议观望。")

    ncfg = cfg["monitor"]["notify"]
    if args.no_notify:
        ncfg = {**ncfg, "macos": False, "webhook": {}}
    n = Notifier(ncfg, out_dir / "alerts.log")
    if short.empty:
        if heat == "overheat":
            msg = "今日空仓观望（市场情绪过热）"
        elif watch:
            msg = "今日空仓观望（模型整体看空）"
        else:
            msg = "今日无满足条件的标的，空仓观望"
        n.send("短线精选", msg, "info")
    else:
        body = "；".join(f"{r['名称']}({r['代码']}) 得分{r.get('得分', '')}"
                        for _, r in short.iterrows())
        n.send(f"短线精选 Top {len(short)}", body, "buy")

    tables = ([(f"{tail.MODELS[m]}（参考）", results[m]) for m in others if m in results]
              if args.verbose_models else [])
    if args.verbose_models and combo is not None and not combo.empty:
        tables.insert(0, ("综合精选（参考）", combo))
    # 默认 HTML 只保留今日精选 Top N + 短线历史复盘（想看全部参考模型可加 --all-models）
    show_extra = extra if args.verbose_models else [t for t in extra if t[0].startswith(tail.MODELS["short"])]
    p = build_report(f"短线精选 Top {int(sp['top_n'])} · {now_cn():%Y-%m-%d}", short, hist,
                     ["ma_cross", "macd"], out_dir / f"tail_{stamp}.html", max_charts=args.charts,
                     subtitle=f"{n_pat}尾盘回落 + {n_trd}趋势回踩（剔除空头/高波动/RSI超买，过热空仓）· 建议持有{int(sp['hold_days'])}个交易日；股票池近5日{m5 * 100:+.1f}%",
                     cfg=cfg,
                     extra_tables=tables + show_extra)
    _open(p, args.no_open)
    print("\n" + DISCLAIMER)


def cmd_hot(args, cfg):
    from quant import deep, hot, tail
    from quant.marketdata import MarketData
    from quant.notifier import Notifier
    from quant.report import build_report
    from quant.screener import _progress, get_spot_safe
    from quant.timeutil import is_trading_time, now_cn

    provider = make_provider(cfg, demo=args.demo)
    out_dir = Path(cfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    hp = hot.params(cfg)
    if args.top:
        hp["top_n"] = int(args.top)

    if not is_trading_time() and not args.demo:
        print("提示：当前不在交易时段，将使用最新行情（收盘后即为收盘数据）。")
    spot = get_spot_safe(provider)
    if spot is None or spot.empty:
        print("⚠ 实时行情获取失败，热门强势选股需要全市场行情，请稍后重试。")
        return

    # 1) 复盘之前的「热门强势」选股
    extra = []
    rev_sum, rev_detail = tail.review(provider, cfg, spot=spot, model="hot")
    if not rev_sum.empty:
        print(f"\n📋 {tail.MODELS['hot']} · 历史选股复盘（相对选股价）:\n")
        print(rev_sum.tail(10).to_string(index=False))
        done = rev_detail[rev_detail["状态"] == "已收盘"]
        if not done.empty:
            print(f"\n  累计 {len(done)} 笔：次日收盘平均 {done['次日收盘%'].mean():+.2f}%，"
                  f"上涨占比 {(done['次日收盘%'] > 0).mean() * 100:.0f}%，"
                  f"次日最高平均 {done['次日最高%'].mean():+.2f}%")
        extra.append((f"{tail.MODELS['hot']} · 历史选股复盘", rev_sum.tail(15)))
    if args.review:
        if rev_sum.empty:
            print("\n暂无热门强势历史选股记录，先运行 `python3 main.py hot` 积累样本。")
        print("\n" + DISCLAIMER)
        return

    # 2) 市场情绪 + 主线板块 + 涨停池
    market, hot_sectors, industry_map, ladder = None, set(), {}, pd.DataFrame()
    if not args.demo and not args.fast:
        try:
            md = MarketData(Path(cfg["data"]["cache_dir"]).parent / "archive")
            market = deep.collect_market(md, spot)
            print("\n🌡 " + deep.market_text(market))
            if market.get("hot") is not None and "板块" in market["hot"].columns:
                hot_sectors = set(market["hot"]["板块"].astype(str))
            industry_map = market.get("industry") or {}
            ladder = hot.zt_ladder(market.get("zt"), cfg, hp)
        except Exception as e:  # noqa: BLE001
            print(f"⚠ 市场情绪/涨停池获取失败，跳过主线加分与涨停梯队（{e}）")

    temp_score = None if market is None else market.get("score")
    gate = hot.hot_sentiment_gate(hp, temp_score)
    if gate == "overheat_warn":
        print(f"\n⚠ 情绪偏热（温度 {temp_score}/100 ≥ 75）：热门票高位分歧大、容易吃大面，务必控仓且不追一字/直线拉升。")

    # 3) 筛选可参与的热门强势股
    res, hist, n_cand = pd.DataFrame(), {}, 0
    if gate == "cold" and not args.force:
        print(f"\n🔥 {now_cn():%Y-%m-%d %H:%M} 热门强势今日空仓观望：市场情绪偏冷"
              f"（温度 {temp_score}/100 < {float(hp['min_temp']):.0f}），接力易吃核按钮（加 --force 可查看观察名单）。\n")
    else:
        res, hist, n_cand = hot.pick_hot(provider, cfg, spot=spot, hot_sectors=hot_sectors,
                                         industry_map=industry_map, progress=_progress,
                                         hp_override=hp)
        if res.empty:
            print(f"\n🔥 {now_cn():%Y-%m-%d %H:%M} 今日无满足条件的热门强势标的（全市场主板初筛 {n_cand} 只）。\n")
        else:
            print(f"\n🔥 {now_cn():%Y-%m-%d %H:%M} 热门强势 · 可参与 Top {len(res)}"
                  f"（全市场主板 · 成交额≥{float(hp['min_amount']) / 1e8:.0f}亿 · "
                  f"涨{hp['pct_min']}~{hp['pct_max']}% · 未封板可买）\n")
            print(res.to_string(index=False))
            csv = out_dir / f"热门强势_{now_cn():%Y%m%d}.csv"
            res.to_csv(csv, index=False, encoding="utf-8-sig")
            print(f"\n表格已保存（可用 Excel 打开）: {csv}")
            path = tail.save_picks(res, out_dir, model="hot")
            if path:
                print(f"已保存: {path}（明天运行 hot/auction 自动复盘与竞价验证）")

    # 4) 涨停换手梯队（次日观察，不计入今日买入复盘）
    if not ladder.empty:
        print(f"\n📈 今日主板涨停梯队 Top {len(ladder)}（仅作次日竞价/分歧观察，一字板难买）\n")
        print(ladder.to_string(index=False))

    print("\n说明：热门强势走高弹性动量路线（全市场主板，与稳健低吸的 tail 双轨并行），"
          "波动与回撤远大于 tail，务必严格执行止损、不重仓追高；建议短线 1~2 日内兑现。")

    ncfg = cfg["monitor"]["notify"]
    if args.no_notify:
        ncfg = {**ncfg, "macos": False, "webhook": {}}
    n = Notifier(ncfg, out_dir / "alerts.log")
    if res.empty:
        msg = "今日空仓观望（市场情绪偏冷）" if gate == "cold" else "今日无满足条件的热门强势标的"
        n.send("热门强势", msg, "info")
    else:
        body = "；".join(f"{r['名称']}({r['代码']}) {r['涨幅%']:+.1f}% 额{r['成交额(亿)']:.1f}亿"
                        for _, r in res.iterrows())
        n.send(f"热门强势 Top {len(res)}", body, "buy")

    stamp = now_cn().strftime("%Y%m%d_%H%M")
    tables = []
    if not ladder.empty:
        tables.append(("今日主板涨停梯队（次日观察）", ladder))
    p = build_report(f"热门强势 Top {int(hp['top_n'])} · {now_cn():%Y-%m-%d}", res, hist,
                     ["ma_cross", "macd"], out_dir / f"hot_{stamp}.html", max_charts=args.charts,
                     subtitle=f"全市场主板 · 大资金强势未封板（额≥{float(hp['min_amount']) / 1e8:.0f}亿，与稳健 tail 双轨并行）",
                     cfg=cfg,
                     extra_tables=tables + extra)
    _open(p, args.no_open)
    print("\n" + DISCLAIMER)


def cmd_market(args, cfg):
    from quant import deep
    from quant.marketdata import MarketData
    from quant.screener import get_spot_safe
    provider = make_provider(cfg, demo=args.demo)
    spot = None if args.demo else get_spot_safe(provider)
    md = MarketData(Path(cfg["data"]["cache_dir"]).parent / "archive")
    m = deep.collect_market(md, spot)
    print("\n🌡 " + deep.market_text(m))
    if m["hot"] is not None:
        print("\n强势板块：\n" + m["hot"].to_string(index=False))
    if m["basis"] is not None:
        print("\n股指期货：\n" + m["basis"].to_string(index=False))
    st = md.status_table()
    print("\n数据来源：\n" + st.to_string(index=False))
    print("\n说明：温度分是经验加权，尚未经过历史检验；每天数据已归档，积累后可以检验。")


def cmd_auction(args, cfg):
    from quant import auction
    from quant.screener import get_spot_safe
    from quant.timeutil import now_cn as _now
    provider = make_provider(cfg, demo=args.demo)
    out_dir = Path(cfg["output_dir"])
    picks_dir = out_dir / "tail_picks"
    archive = Path(cfg["data"]["cache_dir"]).parent / "archive"
    today = _now().strftime("%Y%m%d")
    days = sorted({f.stem.split("_")[-1] for f in picks_dir.glob("picks_*.csv")}
                  | {p.name for p in archive.glob("2*") if p.is_dir()})
    prev = args.day or next((d for d in reversed(days) if d < today), None)
    if not prev:
        raise SystemExit("没有找到之前的选股记录，请先在交易日 14:30 后运行 python3 main.py tail")
    spot = get_spot_safe(provider)
    if spot is None:
        raise SystemExit("获取竞价行情失败（东方财富和新浪都不可用），请稍后重试。")
    codes = set()
    for f in picks_dir.glob(f"picks_*_{prev}.csv"):
        codes |= set(pd.read_csv(f, dtype={"代码": str})["代码"])
    hist = provider.daily_batch(codes, max_workers=int(cfg["data"]["max_workers"])) if codes else {}
    # 只用到选股日为止的日线，取“昨日成交额”
    hist = {c: df[df.index <= pd.Timestamp(prev)] for c, df in hist.items()}
    res = auction.run(spot, archive, prev, picks_dir, hist, universe=cfg["universe"])
    print(f"\n⏰ 集合竞价验证（选股日 {prev}）\n")
    for k, v in res.items():
        if isinstance(v, pd.DataFrame):
            if v.empty:
                continue
            print(f"【{k}】")
            if k.startswith("昨日") and len(v) > 15:
                flag = [c for c in ("弱转强", "继续核按钮") if c in v.columns]
                print(f"  共 {len(v)} 只，平均竞价涨幅 {v['竞价涨幅%'].mean():+.2f}%"
                      + (f"，{flag[0]} {int(v[flag[0]].sum())} 只" if flag else ""))
                v = v.sort_values("竞价涨幅%", ascending=False).head(10)
            print(v.to_string(index=False) + "\n")
        elif v is not None:
            print(f"{k}: {v}")
    print("说明：竞价额/昨日成交额 ≥5% 视为竞价放量。高开放量也可能高开低走，请结合开盘后 5–15 分钟走势判断。")
    print(DISCLAIMER)


def cmd_factors(args, cfg):
    """复盘 data/archive 里各经验因子的次日命中率，用于校准综合评估的权重。"""
    from quant.factor_review import factor_review

    provider = make_provider(cfg)
    archive = Path(cfg["data"]["cache_dir"]).parent / "archive"
    out_dir = Path(cfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    summary, detail = factor_review(provider, archive, days=args.days, min_n=args.min_n)
    if summary.empty:
        print("\n没有可复盘的数据。请先在工作日 14:30 后运行 `python3 main.py tail` 积累归档。")
        return
    base_close = summary.attrs.get("base_close", float("nan"))
    base_win = summary.attrs.get("base_win", float("nan"))
    n_days = summary.attrs.get("n_days", 0)
    n_valid = summary.attrs.get("n_valid", 0)
    print(f"\n因子命中率复盘（{n_days} 个归档日 · {n_valid} 条已匹配次日收益的候选记录）\n")
    print(f"  候选股整体基准：次日收盘平均 {base_close:+.2f}%，收涨占比 {base_win:.0f}%\n")
    disp = summary.copy()
    disp["方向"] = disp["方向"].map({"加分": "+", "扣分": "-"})
    show_cols = [c for c in ("因子", "方向", "命中数", "覆盖天数", "命中次日收盘均%",
                             "未命中次日收盘均%", "差值%", "命中次日最高均%", "命中收涨占比%",
                             "方向一致") if c in disp.columns]
    print(disp[show_cols].to_string(index=False))
    has_data = summary[summary["命中数"] >= args.min_n]
    if not has_data.empty:
        ok = (has_data["方向一致"] == "符合").sum()
        print(f"\n  命中数≥{args.min_n} 的因子 {len(has_data)} 个，其中方向符合打分的 {ok} 个。")
    stamp = now_cn().strftime("%Y%m%d_%H%M")
    csv = out_dir / f"factor_review_{stamp}.csv"
    summary.to_csv(csv, index=False, encoding="utf-8-sig")
    print(f"\n结果已保存: {csv}")
    print("说明：差值=命中组次日收盘均值 − 未命中组；方向一致表示与打分方向相同（加分项差值为正、"
          "扣分项差值为负）。样本只来自每天进入综合评估的候选股，数量少，仅作校准参考。")
    print("\n" + DISCLAIMER)


def cmd_check(args, cfg):
    """逐个测试数据源是否可用。"""
    import time as _t
    from datetime import date, timedelta
    from quant.data import SOURCE_LABELS
    provider = make_provider(cfg)
    end = date.today()
    start = end - timedelta(days=30)
    print("测试日线数据源（以 600519 为例）：")
    for src in SOURCE_LABELS:
        t0 = _t.time()
        try:
            df = provider._fetch(src, "600519", start, end)
            last = df.index[-1].strftime("%Y-%m-%d") if not df.empty else "无数据"
            print(f"  ✅ {SOURCE_LABELS[src]:<6} 可用，最新 {last}，耗时 {_t.time() - t0:.1f}s")
        except Exception as e:  # noqa: BLE001
            print(f"  ❌ {SOURCE_LABELS[src]:<6} 不可用：{str(e)[:150]}")
    t0 = _t.time()
    try:
        n = len(provider.spot())
        print(f"  ✅ 实时行情（东方财富） 可用，{n} 只，耗时 {_t.time() - t0:.1f}s")
    except Exception as e:  # noqa: BLE001
        print(f"  ❌ 实时行情（东方财富） 不可用：{str(e)[:150]}（不影响日线选股，只是用收盘数据代替）")
    print(f"\n当前顺序: {cfg['data'].get('sources')}，可在 config.yaml 的 data.sources 调整。")


def cmd_update(args, cfg):
    from quant import screener

    provider = make_provider(cfg, demo=args.demo)
    spot = screener.get_spot_safe(provider)
    codes = screener.resolve_universe(provider, cfg, args.universe, spot)
    print(f"更新 {len(codes)} 只股票日线…")
    hist = provider.daily_batch(codes, max_workers=int(cfg["data"]["max_workers"]),
                                progress=screener._progress)
    print(f"完成：成功 {len(hist)} / {len(codes)}，缓存目录 {cfg['data']['cache_dir']}")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="A股量化工具：选股筛选 + 实时信号提醒",
                                formatter_class=argparse.RawDescriptionHelpFormatter,
                                epilog=__doc__)
    p.add_argument("-c", "--config", help="配置文件路径（默认 config.yaml）")
    p.add_argument("--demo", action="store_true", help="使用离线模拟数据（无需联网）")
    p.add_argument("-v", "--verbose", action="store_true", help="输出调试日志")
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("strategies", help="列出内置策略")

    s = sub.add_parser("screen", help="选股筛选")
    s.add_argument("-s", "--strategy", default="all",
                   help="策略名，逗号分隔；all=全部技术策略；multi_factor=多因子")
    s.add_argument("-u", "--universe", default="hs300",
                   help="股票池: hs300/zz500/zz1000/sz50/all/watchlist/index:000905/代码列表")
    s.add_argument("-l", "--lookback", type=int, default=1, help="信号回看K线数（默认 1=仅今天）")
    s.add_argument("-d", "--direction", choices=["buy", "sell", "both"], default="buy")
    s.add_argument("--top", type=int, default=30, help="多因子取前 N")
    s.add_argument("--report", action="store_true", help="生成 HTML 图表报告")
    s.add_argument("--charts", type=int, default=20, help="报告中最多绘制多少只个股K线")
    s.add_argument("--no-open", action="store_true", help="生成报告后不自动打开浏览器")

    m = sub.add_parser("monitor", help="盘中实时监控自选股")
    m.add_argument("-s", "--strategy", help="覆盖配置中的监控策略，逗号分隔")
    m.add_argument("--codes", help="临时指定监控代码，逗号分隔（覆盖 watchlist）")
    m.add_argument("-i", "--interval", type=int, help="刷新间隔秒数")
    m.add_argument("--once", action="store_true", help="只运行一轮")
    m.add_argument("--force", action="store_true", help="非交易时间也运行")
    m.add_argument("--no-notify", action="store_true", help="只在终端输出，不发系统通知/webhook")

    c = sub.add_parser("chart", help="生成个股K线 + 指标图")
    c.add_argument("codes", nargs="+", help="股票代码，可多个")
    c.add_argument("-s", "--strategy", help="叠加的策略指标，逗号分隔（默认全部技术策略）")
    c.add_argument("--no-open", action="store_true")

    t = sub.add_parser("tail", help="尾盘选股：14:30 筛选次日上涨概率较高的股票")
    t.add_argument("--all-models", dest="verbose_models", action="store_true",
                   help="同时打印各单模型的名单（默认只打印短线五只）")
    t.add_argument("-m", "--model", choices=["short", "rule", "pattern", "trend", "ml"], default="short",
                   help="主模型：rule 反转规则（默认）/ pattern 尾盘回落型 / ml 机器学习；三个都会计算并复盘")
    t.add_argument("--backtest", action="store_true", help="用历史数据回测（两个模型对比）")
    t.add_argument("--review", action="store_true", help="只复盘之前的选股结果")
    t.add_argument("-u", "--universe", default=None,
                   help="股票池（默认读 config.yaml 的 tail.universe，初始为 zz500）")
    t.add_argument("--days", type=int, default=250, help="回测最近多少个交易日")
    t.add_argument("--charts", type=int, default=10)
    t.add_argument("--no-open", action="store_true")
    t.add_argument("--no-notify", action="store_true")
    t.add_argument("--fast", action="store_true", help="跳过扩展数据评估（只跑三个模型，更快）")

    h = sub.add_parser("hot", help="热门强势选股（全市场主板，与稳健 tail 双轨并行）")
    h.add_argument("--review", action="store_true", help="只复盘之前的热门强势选股结果")
    h.add_argument("--top", type=int, default=None, help="输出前 N 只（默认读 config.yaml 的 hot.top_n）")
    h.add_argument("--charts", type=int, default=10)
    h.add_argument("--no-open", action="store_true")
    h.add_argument("--no-notify", action="store_true")
    h.add_argument("--fast", action="store_true", help="跳过市场情绪与涨停池，仅按行情与日线精排")
    h.add_argument("--force", action="store_true", help="情绪偏冷时也输出观察名单")

    rs = sub.add_parser("resonance", help="盘后技术共振、滚动回测和五股观察名单")
    rs.add_argument("--refresh", action="store_true", help="更新主板前复权日线")
    rs.add_argument("--asof", help="按历史交易日回放，如 20261214")
    rs.add_argument("--orders", action="store_true", help="当日附查行业和大单主动买入占比")
    ov = sub.add_parser("overnight", help="14:30 尾盘隔夜训练、回测和观察名单")
    ov.add_argument("--refresh", action="store_true", help="更新新浪 15 分钟线")
    ov.add_argument("--swing", action="store_true", help="比较持有 1 至 3 个交易日及提前退出策略")
    ov.add_argument("--asof", help="按给定信号日回放，如 20261211")
    ry = sub.add_parser("rally", help="14:30 尾盘买入，次日冲高卖出，单独出表")
    ry.add_argument("--refresh", action="store_true", help="更新新浪 15 分钟线")
    ry.add_argument("--watch", action="store_true", help="次日盯盘：冲高卖出，未触发则 14:30 卖")
    ry.add_argument("--once", action="store_true", help="盯盘只检查一次")
    ry.add_argument("--asof", help="按给定信号日回放，如 20261222")
    hp = sub.add_parser("hot_predict", help="盘后预测次日强势和 T+1 盈利，自动回测")
    hp.add_argument("--refresh", action="store_true", help="更新指数股票池及独立日线缓存")
    hp.add_argument("--asof", help="仅使用截至该日的数据，如 20261211")
    hp.add_argument("--news", action="store_true", help="用本地 Ollama 复核盘后新闻和公告，仅当日使用")
    hp.add_argument("--qlib", action="store_true", help="同口径回测 Qlib LightGBM 和 DoubleEnsemble")
    sub.add_parser("check", help="测试各数据源是否可用")

    f = sub.add_parser("factors", help="复盘各经验因子的次日命中率（校准综合评估权重）")
    f.add_argument("--days", type=int, default=None, help="只看最近 N 个归档日（默认全部）")
    f.add_argument("--min-n", type=int, default=3, help="判定因子有效的最小命中数（默认 3）")
    sub.add_parser("market", help="市场情绪温度：涨跌停、封板率、连板、期货升贴水、主线板块")
    a = sub.add_parser("auction", help="次日盘前验证（9:25 后运行）：竞价高低开、量能、弱转强、核按钮")
    a.add_argument("--day", help="要验证的选股日 YYYYMMDD（默认最近一次）")

    u = sub.add_parser("update", help="预下载/更新日线缓存")
    u.add_argument("-u", "--universe", default="watchlist")
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.WARNING,
                        format="%(levelname)s %(name)s: %(message)s")
    cfg = load_config(args.config)
    if args.cmd == "resonance":
        from quant.resonance import run
        return run(args, cfg)
    if args.cmd == "overnight":
        from quant.overnight import run
        return run(args, cfg)
    if args.cmd == "rally":
        from quant.rally import run
        return run(args, cfg)
    if args.cmd == "hot_predict":
        from quant.hot_predict import run
        return run(args, cfg)
    {"strategies": cmd_strategies, "screen": cmd_screen, "monitor": cmd_monitor,
     "chart": cmd_chart, "update": cmd_update, "tail": cmd_tail, "hot": cmd_hot,
     "check": cmd_check, "factors": cmd_factors, "market": cmd_market,
     "auction": cmd_auction}[args.cmd](args, cfg)


if __name__ == "__main__":
    sys.exit(main())
