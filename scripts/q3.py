# -*- coding: utf-8 -*-
"""
Created on Thu Nov 19 17:59:04 2026

@author: CAROLINA
"""

from pathlib import Path
import pandas as pd, numpy as np
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / 'figures'; FIG.mkdir(exist_ok=True)
d=pd.read_csv(ROOT/'data'/'machine_cleaned.csv')
sel=['cpu','mem','net_in','net_out','disk_io']
d['days']=(d.time_stamp-d.time_stamp.min())/86400
dt=d.time_stamp.diff()
print("gaps>600s:"); 
for i in dt[dt>600].index: print(round(d.days[i-1],3), round(d.days[i],3), dt[i])
print("gaps>60:",(dt>60).sum(), " total missing seconds in gaps>60:", (dt[dt>60]-10).sum())
# frozen net_in
print("net_in unchanged steps %:", round((d.net_in.diff()==0).mean()*100,1), "net_out:", round((d.net_out.diff()==0).mean()*100,1))
print("cpu unchanged %:", round((d.cpu.diff()==0).mean()*100,1))
print(d.disk_io.describe(), (d.disk_io>20).sum(), d.disk_io.quantile([.99,.999]))
print("mem min rows", d.nsmallest(3,'mem')[['days','mem']])
# autocorrelation of cpu at lag 1 step, 1 h, 24 h (resample 1-min)
c=d.set_index(pd.to_timedelta(d.time_stamp,unit='s'))['cpu'].resample('10s').mean().interpolate()
for name,l in [('10s',1),('1h',360),('12h',4320),('24h',8640),('48h',17280)]:
    print(name, round(c.autocorr(l),2))
fig,ax=plt.subplots(5,1,figsize=(13,12),sharex=True)
cols=['tab:blue','tab:orange','tab:green','tab:red','tab:purple']
units=['CPU (%)','Memory (%)','Net in (%)','Net out (%)','Disk I/O (%)']
for a,c_,col,u in zip(ax,sel,cols,units):
    a.plot(d.days,d[c_],color=col,lw=.4,alpha=.5)
    # rolling mean over 30 samples = 5 min, computed on time index with NaN at gaps
    a.plot(d.days,d[c_].rolling(90,min_periods=1).mean(),color='k',lw=.8,label='15-min rolling mean')
    a.set_ylabel(u); a.grid(alpha=.3)
for i in dt[dt>600].index:
    for a in ax: a.axvspan(d.days[i-1],d.days[i],color='grey',alpha=.3)
for k in range(9):
    for a in ax: a.axvline(k,color='k',ls=':',lw=.5)
ax[0].legend(loc='upper right'); ax[0].set_title("Selected variables over time (grey = missing intervals > 10 min; dotted = day boundaries)")
ax[-1].set_xlabel("Days since start"); plt.tight_layout()
plt.savefig(FIG/'q3_all_variables.png',dpi=110)

plt.show()