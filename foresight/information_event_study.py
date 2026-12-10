"""Read-only market reaction study on observed-time news.

Uses complete exchange-session windows, prior-only beta, explicit market
benchmark, non-overlapping event/control windows, and date-block inference.
Observational association only; no causal claim or forecast promotion.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
from collections import defaultdict

import numpy as np
import pandas as pd
import pandas_market_calendars as mcal
from .information_v2 import load_bytes,stamp,EVENTS
from .information_graph import latest_versions
from .information_memory import stories
import re

def study(records,prices,market,cutoff,*,horizon=3,lookback=60):
    if horizon not in (1,3,5) or not 30<=lookback<=120:
        raise ValueError("Unsupported event window")
    cut=stamp(cutoff)
    if not {"symbol","date","close"}.issubset(prices.columns):raise ValueError("Missing daily prices")
    p=prices[["symbol","date","close"]].copy()
    p.date=pd.to_datetime(p.date)
    if p.empty or p.date.dt.tz is not None or p.duplicated(["symbol","date"]).any() or not np.isfinite(p.close).all() or (p.close<=0).any():
        raise ValueError("Invalid price keys or values")
    if (p.date!=p.date.dt.normalize()).any():raise ValueError("Dates must be session dates")
    schedule=mcal.get_calendar("NASDAQ").schedule(p.date.min(),p.date.max())
    schedule=schedule[schedule.market_close<=cut]
    days=schedule.index
    closes=schedule.market_close
    if len(days)<lookback+horizon+2:raise ValueError("Insufficient matured sessions")
    matrix=p.pivot(index="date",columns="symbol",values="close").reindex(days)
    if market not in matrix:raise ValueError("Explicit market benchmark required")
    rets=matrix.pct_change(fill_method=None)
    # First visible version fixes event entry. Later revisions may add evidence
    # but must never retroactively move a historical event or its category.
    visible=[r for r in records if r["observed"]<=cut and r["published"]<=cut and r["symbol"]!=market]
    observed={}
    for r in sorted(visible,key=lambda r:(r["observed"],r["source"],r["id"])):
        observed.setdefault((r["symbol"],r["source"],r.get("document_key",r["id"])),r)
    events={}
    for r in sorted(observed.values(),key=lambda r:(r["observed"],r["source"],r["id"])):
        events.setdefault((r["symbol"],r["event_id"]),r)
    # Map to the last completed close strictly before observed time; the first
    # reaction window includes the next session, including intraday arrivals.
    anchors=defaultdict(dict)
    for (sym,event),r in events.items():
        if sym not in matrix:continue
        i=int(closes.searchsorted(r["observed"],side="left"))-1
        if i<0 or i+horizon>=len(days):continue
        tags=tuple(k for k,pattern in EVENTS.items() if re.search(pattern,r["text"],re.I))
        anchors[sym].setdefault(i,set()).update(tags or ("other",))
    results=[];excluded=defaultdict(int)
    def abnormal(sym,i):
        if i<lookback or i+horizon>=len(days):return None
        z=rets[[sym,market]].iloc[i-lookback+1:i+1].to_numpy()
        future=rets[[sym,market]].iloc[i+1:i+horizon+1].to_numpy()
        if not np.isfinite(z).all() or not np.isfinite(future).all():return None
        m=z[:,1];s=z[:,0];var=np.var(m)
        if var<1e-12:return None
        beta=float(np.mean((m-m.mean())*(s-s.mean()))/var)
        intercept=float(s.mean()-beta*m.mean())
        return float(np.sum(future[:,0]-intercept-beta*future[:,1]))
    for sym,by_day in sorted(anchors.items()):
        all_days=sorted(by_day);last=-10000;used=set()
        for i in all_days:
            if i-last<horizon:
                excluded["overlapping_event"]+=1;continue
            a=abnormal(sym,i)
            if a is None:
                excluded["missing_event_window"]+=1;continue
            # A prior placebo with no observed event within its return window.
            # Its outcome is known before the event anchor.
            chosen=None
            for j in range(i-horizon,max(lookback-1,i-30),-1):
                if any(abs(j-k)<horizon for k in all_days) or any(abs(j-k)<horizon for k in used):continue
                b=abnormal(sym,j)
                if b is not None:chosen=(j,b);break
            if chosen is None:
                excluded["missing_control"]+=1;continue
            j,b=chosen;last=i;used.add(j)
            results.append(dict(symbol=sym,date=days[i],control_date=days[j],tags=tuple(sorted(by_day[i])),event_car=a,control_car=b,delta=a-b))
    def summary(rows):
        if not rows:return dict(rows=0,dates=0,mean_difference=None,ci95=None)
        frame=pd.DataFrame(rows)
        values=frame.groupby("date").delta.mean().to_numpy()
        n=len(values);block=max(5,2*horizon);ci=None
        if n>=4*block:
            rng=np.random.default_rng(42);means=[]
            for _ in range(2000):
                starts=rng.integers(0,n-block+1,size=int(np.ceil(n/block)))
                ix=(starts[:,None]+np.arange(block)).ravel()[:n]
                means.append(float(values[ix].mean()))
            ci=np.quantile(means,[.025,.975]).tolist()
        return dict(rows=len(frame),dates=n,mean_difference=float(values.mean()),ci95=ci,
                    mean_event_car=float(frame.event_car.mean()),mean_control_car=float(frame.control_car.mean()))
    return {"status":"observational_association_only","horizon":horizon,"lookback":lookback,
            "market":market,"cutoff":cut.isoformat(),"matched":summary(results),"excluded":dict(excluded),
            "by_category":{k:summary([r for r in results if k in r["tags"]]) for k in (*EVENTS,"other")},
            "causal_claim":False,"price_vintage_certification":"not_verified",
            "category_intervals":"exploratory_not_multiplicity_adjusted"}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--information",type=Path,required=True);p.add_argument("--prices",type=Path,required=True)
    p.add_argument("--market",required=True);p.add_argument("--cutoff",required=True)
    p.add_argument("--horizon",type=int,default=3)
    a=p.parse_args()
    raw=a.information.read_bytes();price_bytes=a.prices.read_bytes()
    from io import BytesIO
    report=study(load_bytes(raw),pd.read_csv(BytesIO(price_bytes)),a.market,a.cutoff,horizon=a.horizon)
    report["information_sha256"]=hashlib.sha256(raw).hexdigest()
    report["prices_sha256"]=hashlib.sha256(price_bytes).hexdigest()
    print(json.dumps(report,indent=2,allow_nan=False))
if __name__=="__main__":main()
