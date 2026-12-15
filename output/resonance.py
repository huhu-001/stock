"""从项目根目录运行 PYTHONPATH=. python3 output/resonance.py。仅研究收盘后信号。"""
from pathlib import Path
from html import escape
import pandas as pd
import numpy as np
from quant.indicators import macd
from quant.hot_predict import load_bars, COST
from quant.config import load_config
from quant.timeutil import last_close_time

bars = load_bars(load_config("config.yaml"), False, pd.Timestamp(last_close_time().date()))
names = bars.drop_duplicates('code').set_index('code').name
def wide(key):
    return bars.pivot(index='date', columns='code', values=key).sort_index()

o,h,l,c,v,amt = map(wide,['open','high','low','close','volume','amount'])
def seen(flag,n):
    return flag.rolling(n).max().eq(1)

ma5,ma10,ma20 = [c.rolling(i).mean() for i in (5,10,20)]
r=c/c.shift()-1
r5=c/c.shift(5)-1
vr=v/v.shift().rolling(20).mean()
dif,dea,hist=macd(c)
bottom=l.rolling(9).min()
width=h.rolling(9).max()-bottom
rsv=100*(c-bottom)/width.replace(0,np.nan)
rsv=rsv.mask(width.eq(0),50)
k=rsv.ewm(alpha=1/3,adjust=False).mean()
d=k.ewm(alpha=1/3,adjust=False).mean()
j=3*k-2*d
base=(c>=3)&(amt>=1e8)&(v>0)&c.rolling(60).count().eq(60)&r.abs().lt(.095)
bull=(c>ma5)&(ma5>ma10)&(ma10>ma20)
spread=(np.maximum(np.maximum(ma5,ma10),ma20)-np.minimum(np.minimum(ma5,ma10),ma20))/ma20
fan=bull & seen(spread.shift()<.025,5) & (spread>spread.shift()) & (ma5>ma5.shift()) & (ma10>ma10.shift())
mac=(dif>0)&(dea>0)&(hist>0)&(hist>hist.shift())
cross=(k>d)&(k.shift()<=d.shift())
up=(j.shift()<20)&(((j>j.shift())&(j.shift()<=j.shift(2)))|cross)
expansion=(r>0)&(v>v.shift())&(v.shift()>v.shift(2))&(vr>=1.2)
hot=(c/c.shift(20)>1.2)|(r5>.12)
stall=(vr>=2)&(r<=.01)&hot
weak=(c<ma5).rolling(3).sum().eq(3)
down=(dif>0)&(dea>0)&(hist<0)&(hist.shift()>=0)
sell=down & (j.shift()>80)&(j<80)
squeeze=(h.shift().rolling(15).max()/l.shift().rolling(15).min()<=1.15)
brk=(c>h.shift().rolling(15).max())&squeeze
bounce=(l<=ma20*1.015)&(l>=ma20*.97)&(c>=ma20)&(c>o)&(ma20>=ma20.shift())
strict=fan&mac&up&expansion
stagger=bull & seen(up,5) & mac & (v>v.shift()) & (r>0)
steady=(c>ma5)&(c>ma10)&seen(bounce,4)&(hist>hist.shift())&(j>j.shift())&(v>v.shift())&(r>0)&~hot
signals={'基础池':base,'均线多头':bull,'粘合后发散':fan,'零轴上红柱增强':mac,'低位J拐头或金叉':up,'上涨且连续增量':expansion,
         '平台突破放量':brk&expansion,'20日线回踩企稳':bounce,'高位放量滞涨':stall,'连续3天低于MA5':weak,
         '零轴上死叉且J下穿80':sell,'同日四项共振':strict,'5日内先低位后转强':stagger,'回踩后温和转强':steady}
entry=o.shift(-1)
valid=(v.shift(-1)>0)&(entry>0)&(entry<c*1.098)
next_up=c.shift(-1)>c
net={n:c.shift(-n)/entry-1-COST for n in [2,3,5]}
for n in range(2,6):
    valid &= v.shift(-n)>0
adverse=(l.rolling(5).min().shift(-5)/entry-1).clip(upper=0)
any_gain=net[2]>0
for n in (3,4,5):
    any_gain |= c.shift(-n) > entry*(1+COST)
def summarize(mask,start,stop):
    m=mask.iloc[start:stop]
    use=(valid.iloc[start:stop]&m).to_numpy()
    def take(a):
        return a.iloc[start:stop].to_numpy()[use]
    if not use.sum():
        return [int(m.sum().sum()),0]+[np.nan]*9
    a=take(net[5])
    known=(m & (v.shift(-1).iloc[start:stop]>0)).to_numpy()
    return [int(m.sum().sum()),use.sum(),100*next_up.iloc[start:stop].to_numpy()[known].mean(),100*take(any_gain).mean(),
            *[100*(take(net[n])>0).mean() for n in net],100*a.mean(),100*np.median(a),
            100*np.median(take(adverse)),100*(take(adverse)<=-.05).mean()]
out=Path(__file__).parent/'resonance'
out.mkdir(exist_ok=True)
stamp=c.index[-1].strftime('%Y%m%d')
rows=[]
for label,sig in signals.items():
    for window,start,stop in [('合计',-125,-5),('前60日',-125,-65),('后60日',-65,-5)]:
        rows.append([label,window,int((sig&base).iloc[-1].sum()),*summarize(sig&base,start,stop)])
report=pd.DataFrame(rows,columns='信号 区间 今日 信号数 有效 次日收涨 曾有浮盈 第2日盈利 第3日盈利 第5日盈利 第5日均值 第5日中位 最深浮亏中位 跌5%以上'.split()).round(2)
report.to_csv(out/f'比较_{stamp}.csv',index=False,encoding='utf-8-sig')
print(c.index[-125],c.index[-6])
print(report[report.区间=='合计'].to_string(index=False))
print(report[report.信号.isin(list(signals)[-3:])].to_string(index=False))
today=pd.DataFrame({key:value.iloc[-1] for key,value in dict(名称=pd.DataFrame([names]),收盘=c,涨幅=r*100,五日涨幅=r5*100,量比=vr,MA5=ma5,MA10=ma10,MA20=ma20,DIF=dif,DEA=dea,红绿柱=hist,K=k,D=d,J=j,昨日J=j.shift()).items()})
today.index.name='代码'
for label,sig in signals.items():
    today[label]=sig.iloc[-1]
today=today.round(3)
examples=today.loc[['000530','000721','000158','002242','000983']]
print(examples[['名称','收盘','MA5','MA10','MA20','DIF','DEA','J','昨日J','量比','高位放量滞涨']].to_string())
today=today[today.基础池]
today.to_csv(out/f'指标_{stamp}.csv',encoding='utf-8-sig')
watch=today[today[list(signals)[-3:]].any(axis=1)].copy()
def display(df):
    view=df.copy()
    if '名称' in view:
        view.insert(0,'代码',view.index)
    return '<section>'+view.to_html(index=False,border=0,float_format=lambda x:f"{x:.2f}")+'</section>'

cols=['名称','收盘','涨幅','量比','MA5','MA10','MA20','DIF','DEA','J','昨日J']
page=f"""<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>主板技术信号复核</title><style>body{{max-width:1160px;margin:auto;padding:24px;color:#1c343a;font:15px/1.65 system-ui}}
h1{{font-size:24px}}h2{{font-size:19px}}section{{overflow:auto;max-height:520px}}table{{width:100%;border-collapse:collapse}}
td,th{{white-space:nowrap;text-align:right;padding:7px;border-bottom:1px solid #d7e1e0}}th{{background:#e8f4ef;position:sticky;top:0}}
tr:hover{{background:#fff4e6}}td:first-child{{text-align:left}}aside{{padding:14px;background:#fff3de}}</style>
<h1>{c.index[-1]:%Y-%m-%d} · 主板技术信号复核</h1>
<aside>同日四项共振 {int(today['同日四项共振'].sum())} 只。第 2 至 5 日曾有浮盈不代表能按盈利价退出。表中涨幅、收益与比率均以百分数表示。</aside>
<h2>个股指标</h2>{display(examples[cols])}
<h2>过去 120 个信号日 · {c.index[-125]:%Y-%m-%d} 至 {c.index[-6]:%Y-%m-%d}</h2>
{display(report[report.区间=='合计'].drop(columns='区间'))}
<p>基础池为现有主板非 ST 名单，收盘不低于 3 元，成交额至少 1 亿元，日涨跌幅绝对值低于 9.5%，有连续 60 日日线。
次日收涨按次日收盘比信号日收盘计算。交易统计假设次日开盘买入，排除高开至少 9.8% 及五日缺行情，按收盘估值并扣 0.2% 往返成本。
浮亏按买入后五日最低价相对买价计算。重复信号可能重叠。采用当前股票池与前复权价格，存在幸存者偏差。</p>
<p>同日四项要求均线粘合后多头发散、MACD 双线在零轴上且红柱增长、前一日 J 低于 20 后拐头或金叉、上涨且连续增量。
回踩后温和转强要求近四日曾回踩向上的 MA20 并收阳站回，今日收盘在 MA5 和 MA10 上方，柱值和 J 回升，价量齐升且排除短期过热。未使用逐笔资金流。</p>
<h2>当日回踩后温和转强 · 按代码排序</h2>{display(today[today.回踩后温和转强][cols])}
<h2>高位放量滞涨风险观察</h2><p>近 20 日涨超 20% 或近 5 日涨超 12%，当日量比至少 2，涨幅不超过 1%（含下跌）。</p>
{display(today[today.高位放量滞涨][cols])}</html>"""
(out/f'技术复核_{stamp}.html').write_text(page,encoding='utf-8')
