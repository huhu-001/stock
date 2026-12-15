"""从项目根目录执行 PYTHONPATH=. python3 output/start_watch.py，读取本地日线。"""
from pathlib import Path
from html import escape
import pandas as pd
from quant.config import load_config
from quant.hot_predict import load_bars
from quant.timeutil import last_close_time

bars = load_bars(load_config("config.yaml"), False, pd.Timestamp(last_close_time().date()))
def wide(key):
    return bars.pivot(index="date", columns="code", values=key).sort_index()

c, h, l, v, a, o = map(wide, ["close","high","low","volume","amount","open"])
r = c/c.shift()-1
low = l.rolling(60).min()
vr = v/v.shift().rolling(20).mean()
pos = c/low-1
base = (c>=3) & (a>=3e7) & low.notna() & (v>0)
quiet = (base & (pos<=.15) & (h.rolling(5).max()/l.rolling(5).min()<=1.10)
         & (vr<1) & (r.abs()<=.03) & (c>=c.rolling(10).max()*.96))
board = (base & (pos.shift()<=.15) & (r>=.098) & (c==h)
         & (r.shift().rolling(20).max()<.098) & (vr>=1.5))
pull = (base & (board.shift().rolling(5).max()==1) & (r<=-.03)
        & (c>=c.shift().rolling(5).max()*.90) & (pos<=.30))
quiet20 = (base & (pos<=.20) & (h.rolling(5).max()/l.rolling(5).min()<=1.10)
           & (vr<1) & (r.abs()<=.03) & (c>=c.rolling(10).max()*.96))
board20 = (base & (pos.shift()<=.20) & (r>=.098) & (c==h)
           & (r.shift().rolling(20).max()<.098) & (vr>=1.5))
paired = board20 & quiet20.shift(fill_value=False)
open1 = o.shift(-1)
complete = (v.shift(-10).rolling(10).min()>0) & (open1>0)
enter = (open1<c*1.098) & complete
high = h.rolling(9).max().shift(-10)
gross = high/open1-1
net = c.shift(-10)/open1-1-.002
out = Path(__file__).parent
names = bars.drop_duplicates('code').set_index('code').name
rows, stats = [], []
watch = quiet20.iloc[-121:-1]
print("前一日缩量、次日首板", int(watch.sum().sum()), int(paired.iloc[-120:].sum().sum()))
for title,signal in [('全部',base),('低位缩量',quiet),('低位首板',board),('首板回踩',pull),
                     ('缩量20',quiet20),('首板20',board20),('缩量后首板',paired)]:
    print(title,'当日',signal.iloc[-1].sum())
    if title!='全部':
        for code in ['000530','000721']:
            print(code,signal.index[signal[code] & (signal.index>='2026-10-01')].strftime('%m-%d').tolist())
        cur=signal.iloc[-1] & (title in ('低位首板','首板回踩','缩量后首板'))
        for code in cur.index[cur]:
            rows.append([title,code,names[code],c[code].iloc[-1],round(100*r[code].iloc[-1],2),round(vr[code].iloc[-1],2)])
    for start,stop in [(-130,-70),(-70,-10),(-130,-10)]:
        sample=signal.iloc[start:stop]
        ok=(signal & enter).iloc[start:stop]
        def take(x):
            return pd.Series(x.iloc[start:stop].to_numpy()[ok.to_numpy()])
        p=take(net)
        if start == -130 and stop == -10:
            stats.append([title, int(sample.sum().sum()), len(p), (take(gross)>=.2).mean(),(p>0).mean(),p.mean(),p.min()])
        print(sample.index[0].date(),sample.index[-1].date(),int(sample.sum().sum()),len(p),int((take(gross)>=.2).sum()),
              *[round(n*100,2) for n in ((take(gross)>=.2).mean(),(p>0).mean(),p.mean(),p.median(),p.min())])
pd.DataFrame(rows,columns=['形态','代码','名称','收盘','涨幅%','量比20']).to_csv(out/f"启动观察_{c.index[-1]:%Y%m%d}.csv",index=False,encoding="utf-8-sig")
def table(header, records):
    return ('<section><table><thead><tr>'+''.join(f'<th>{x}</th>' for x in header.split())+
            '</tr></thead><tbody>'+''.join('<tr>'+''.join(f'<td>{x}</td>' for x in row)+'</tr>'
            for row in records)+'</tbody></table></section>')

summary=table('条件 信号 可估值 触及+20% 到期盈利 平均净收益 最差单笔',
              [[name,n,k,*[f'{v:.2%}' for v in metrics]] for name,n,k,*metrics in stats])
items=[]
for typ,code,name,price,pct,vr in sorted(rows,key=lambda row:row[0]!='缩量后首板'):
    market='sh' if code.startswith('6') else 'sz'
    items.append([typ,f'<a href="https://quote.eastmoney.com/{market}{code}.html">{escape(name)}</a> {code}',
                  f'{price:.2f}',f'{pct:+.2f}%',f'{vr:.2f}×',f'{pos[code].iloc[-1]:.1%}'])
current=table('形态 股票 收盘 当日涨幅 量比 距60日低点',items)
page=f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>启动观察</title><style>body{{max-width:960px;margin:auto;padding:22px;color:#203840;font:15px/1.7 system-ui}}
h1{{font-size:24px}}h2{{font-size:18px}}section{{overflow:auto}}table{{width:100%;border-collapse:collapse}}
td,th{{white-space:nowrap;text-align:right;border-bottom:1px solid #d8e5e6;padding:9px}}th{{background:#e9f4f2}}
td:first-child,th:first-child{{text-align:left}}a{{color:#1562a1}}aside{{background:#fff4e2;padding:12px}}</style>
<h1>{c.index[-1]:%Y-%m-%d} · 主板启动观察</h1>
<aside>先看历史风险。触及涨幅按盘中最高价计算，实际卖出可能远低于该价。以下为形态筛选，不构成买入建议。</aside>
<h2>{c.index[-130]:%Y-%m-%d} 至 {c.index[-11]:%Y-%m-%d} · 120 个信号日</h2>{summary}
<p>收盘至少 3 元、成交额至少 3000 万。低位指距 60 日低点不超过 15%，名称中含 20 的规则放宽至 20%。
缩量要求近 5 日振幅不超过 10%、当日涨跌不超过 3%、量低于前 20 日均量、收盘距近 10 日最高收盘不超过 4%。
首板要求前一日处于低位、此前 20 日涨幅均低于 9.8%、当日涨至少 9.8% 且收在最高、量比至少 1.5。
缩量后首板采用 20% 门槛。首板回踩要求近 5 日内出现低位首板、当日跌至少 3%、较前 5 日最高收盘回撤不超过 10%、距低点不超过 30%。</p>
<p>次日开盘模拟买入，排除高开至少 9.8% 和持有期缺数据的信号。按第 2 至 10 日最高价统计是否触及 +20%，第 10 日收盘估值扣 0.2%。
信号可重叠，使用当前成分和前复权日线，有幸存者偏差。规则参考案例设定，未独立验证。</p>
<h2>当日观察 · 不同条件可能重复</h2>{current}</html>"""
(out/f"启动观察_{c.index[-1]:%Y%m%d}.html").write_text(page,encoding='utf-8')
