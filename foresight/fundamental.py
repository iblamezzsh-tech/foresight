"""As-filed, same-accession financial ratios from SEC companyfacts.

Use only original filing snapshots and matching periods inside that filing.
Later comparative restatements cannot alter earlier emitted events. This is
not a complete SEC vintage archive and does not estimate analyst expectations.
"""
import os
import numpy as np
import pandas as pd
import requests
from .core import EVENT_COLS

TAGS={"rev":("RevenueFromContractWithCustomerExcludingAssessedTax","Revenues","SalesRevenueNet"),
      "profit":("NetIncomeLoss","ProfitLoss"),"assets":("Assets",),
      "liabilities":("Liabilities",),"cash":("CashAndCashEquivalentsAtCarryingValue",),
      "equity":("StockholdersEquity",)}
FUND_KINDS=("fund_revenue_yoy","fund_profit_margin","fund_margin_yoy_delta",
            "fund_liabilities_assets","fund_cash_assets","fund_equity_assets")

def parse_fundamentals(symbol,payload):
    facts=payload.get("facts",{}).get("us-gaap",{})
    filings={}
    for name,tags in TAGS.items():
        for priority,tag in enumerate(tags):
            for x in facts.get(tag,{}).get("units",{}).get("USD",[]):
                if x.get("form") not in ("10-Q","10-K") or not all(k in x for k in ("end","filed","accn","val")):
                    continue
                end=pd.Timestamp(x["end"]); filed=pd.Timestamp(x["filed"])
                if end>filed or not np.isfinite(float(x["val"])): continue
                if name in ("rev","profit"):
                    if "start" not in x: continue
                    start=pd.Timestamp(x["start"])
                    if not 75<=(end-start).days<=105: continue
                else:
                    if x.get("start"): continue
                    start=end
                f=filings.setdefault((filed,x["accn"]),{})
                key=(name,end,start)
                old=f.get(key)
                if old is None or priority<old[0]:
                    f[key]=(priority,float(x["val"]))
                elif priority==old[0] and float(x["val"])!=old[1]:
                    # Ambiguous duplicate contexts: do not choose arbitrary facts.
                    f[key]=(priority,float("nan"))
    rows=[]
    last_period=pd.Timestamp("1900-01-01")
    for (filed,acc),entries in sorted(filings.items()):
        vals={k:v[1] for k,v in entries.items() if np.isfinite(v[1])}
        current=max((k[1] for k in vals),default=last_period)
        if current<=last_period: continue
        last_period=current
        def get(name,end,prior=False):
            options=[(k,v) for k,v in vals.items() if k[0]==name and
                     (350<=(end-k[1]).days<=380 if prior else k[1]==end)]
            if len(options)!=1: return np.nan
            return options[0][1]
        rev,profit=get("rev",current),get("profit",current)
        oldrev,oldprofit=get("rev",current,True),get("profit",current,True)
        assets=get("assets",current)
        def ratio(a,b): return a/b if np.isfinite(a) and np.isfinite(b) and b>0 else np.nan
        values={"fund_revenue_yoy":ratio(rev,oldrev)-1,
                "fund_profit_margin":ratio(profit,rev),
                "fund_margin_yoy_delta":ratio(profit,rev)-ratio(oldprofit,oldrev),
                "fund_liabilities_assets":ratio(get("liabilities",current),assets),
                "fund_cash_assets":ratio(get("cash",current),assets),
                "fund_equity_assets":ratio(get("equity",current),assets)}
        available=(filed+pd.Timedelta(days=1)).date().isoformat()
        for kind,val in values.items():
            if np.isfinite(val):
                rows.append([symbol.upper(),available,kind,float(val),"SEC:"+acc,acc+":"+current.date().isoformat()])
    return pd.DataFrame(rows,columns=EVENT_COLS)

def collect_fundamentals(symbol,cik):
    agent=os.environ.get("SEC_USER_AGENT","").strip()
    if "@" not in agent:
        raise ValueError("SEC_USER_AGENT must contain actual contact email")
    r=requests.get(f"https://data.sec.gov/api/xbrl/companyfacts/CIK{int(cik):010d}.json",
                   headers={"User-Agent":agent},timeout=30)
    r.raise_for_status()
    return parse_fundamentals(symbol,r.json())

def fundamental_features(frame,events):
    if events is None or events.empty or not events.kind.isin(FUND_KINDS).any():
        return frame,[]
    cols=list(FUND_KINDS)+["fund_age_days"]
    for col in cols: frame[col]=np.nan
    for symbol,g in frame.groupby("symbol",sort=False):
        ev=events.loc[(events.symbol==symbol)&events.kind.isin(FUND_KINDS)].copy()
        if ev.empty: continue
        ev=ev.sort_values(["available_on","event_id"])
        ev["available_on"]=pd.to_datetime(ev.available_on)
        # Snapshot join, not forward fill each separate ratio: missing metrics
        # in a new filing must not inherit values from an earlier filing.
        # Keep one accession/period per day; ambiguous release days reset all ratios.
        ev["snapshot_id"]=ev.event_id.astype(str)
        counts=ev.groupby("available_on").snapshot_id.nunique()
        conflicts=counts[counts>1].index
        clean=ev.loc[~ev.available_on.isin(conflicts)]
        snap=clean.pivot_table(index="available_on",columns="kind",values="value",aggfunc="last")
        snap=snap.reindex(counts.index).reset_index()
        aligned=pd.merge_asof(g[["date"]],snap,left_on="date",right_on="available_on",
                              direction="backward",tolerance=pd.Timedelta(days=150))
        for col in FUND_KINDS:
            if col in aligned: frame.loc[g.index,col]=aligned[col].to_numpy()
        frame.loc[g.index,"fund_age_days"]=(aligned.date-aligned.available_on).dt.days.to_numpy()
    return frame,cols
