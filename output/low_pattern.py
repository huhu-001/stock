"""盘后形态研究。项目根目录运行 PYTHONPATH=. python3 output/low_pattern.py"""
from pathlib import Path
import pandas as pd
from quant.config import load_config
from quant.hot_predict import load_bars
from quant.timeutil import last_close_time

bars = load_bars(load_config("config.yaml"), False, pd.Timestamp(last_close_time().date()))
def wide(field):
    return bars.pivot(index="date", columns="code", values=field).sort_index()

c,h,l,v = map(wide, ["close","high","low","volume"])
low = l.rolling(60).min()
pos = (c-l)/(h-l)
r = c/c.shift()-1
base = (c>=3) & (wide("amount")>=1e8) & (v>0) & low.notna() & (r.abs()<.095)
ratio = v/v.shift().rolling(20).mean()
turn = base & (r>=.01) & (r<=.05) & (pos>=.65)
hi = h.shift().rolling(10).max()
bottom = (turn & (c.shift()<=low.shift()*1.15) & (hi<=l.shift().rolling(10).min()*1.12)
          & (c>hi) & (ratio>=1.4) & (ratio<=3))
start = c.shift(14)
peak = c.shift(4)
wave = (turn & (start<=low.shift(14)*1.12) & (peak>=start*1.1) & (peak<=start*1.25)
        & (peak==c.shift().rolling(11).max()) & (c.shift()<=peak*.97) & (c.shift()>=peak*.92)
        & (v.shift().rolling(3).mean()<=.8*v.shift(4).rolling(10).mean())
        & (v>=1.2*v.shift().rolling(3).mean()) & (c>h.shift()) & (c>=c.rolling(20).mean()))
flex = wave.copy()
for n in [2,4,5,6]:
    start = c.shift(n+11)
    peak = c.shift(n+1)
    pullvol = v.shift().rolling(n).mean()
    flex |= (turn & (start<=low.shift(n+11)*1.12) & (peak>=start*1.1) & (peak<=start*1.25)
             & (peak==c.shift().rolling(n+8).max()) & (c.shift()<=peak*.97) & (c.shift()>=peak*.92)
             & (pullvol<=.8*v.shift(n+1).rolling(10).mean())
             & (v>=1.2*pullvol) & (c>h.shift()) & (c>=c.rolling(20).mean()))
entry = wide("open").shift(-1)
opened = (entry>0) & (entry<c*1.098) & (v.shift(-1)>0)
high = h.shift(-2).combine(h.shift(-3), lambda x,y:x.where(x>=y,y))
net = c.shift(-3)/entry-1-.002
complete = opened & (v.shift(-2)>0) & (v.shift(-3)>0) & net.notna()
def values(x,m):
    return x.to_numpy()[m.to_numpy()]
for name,mask in [('全部',base),('平台',bottom),('二波',wave),('灵活回踩',flex)]:
    for part in [slice(-123,-63),slice(-63,-3),slice(-123,-3)]:
        m = (mask & complete).iloc[part]
        pnl = pd.Series(values(net.iloc[part],m))
        touch = values((high/entry).iloc[part],m)>=1.05
        print(name, m.index[0].date(),m.index[-1].date(),int(mask.iloc[part].sum().sum()),len(pnl),
              '触及/净胜/净均/中位/最差', *(round(100*x,2) for x in
              [touch.mean(),(pnl>0).mean(),pnl.mean(),pnl.median(),pnl.min()]))
    if name!='全部':
        names=bars.drop_duplicates("code").set_index("code").name
        print(names[mask.iloc[-1]].to_dict())
        rows=mask.iloc[-123:-3].stack()
        rows=rows[rows].rename("信号").to_frame()
        for label,x in [('开盘',entry),('可估值',complete),('可卖期最高',high),('到期估值净收益',net.where(complete))]:
            rows[label]=x.stack()
        rows.to_csv(Path(__file__).parent/f"{name}复核.csv",encoding="utf-8-sig")
