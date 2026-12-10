"""Public daily yield observations. Latest-vintage FRED is not ALFRED."""
import io
import numpy as np
import pandas as pd
import requests
from .core import EVENT_COLS

SERIES={"DGS3MO":"macro_yield3m","DGS2":"macro_yield2y","DGS10":"macro_yield10y"}
MACRO_KINDS=tuple(SERIES.values())

def parse_yields(raw):
    day=next((x for x in ("observation_date","DATE","Date") if x in raw),None)
    if day is None or not set(SERIES).issubset(raw.columns):
        raise ValueError("Missing FRED series or observation date")
    dates=pd.to_datetime(raw[day],errors="raise")
    if dates.duplicated().any() or dates.isna().any():
        raise ValueError("Invalid yield dates")
    rows=[]
    for series,kind in SERIES.items():
        values=pd.to_numeric(raw[series].replace(".",np.nan),errors="raise")
        for d,v in zip(dates,values):
            if pd.isna(v): continue
            if not np.isfinite(v) or abs(v)>100:
                raise ValueError("Invalid yield")
            # Two business days after observation: conservative proxy for
            # publication, not a certified historical release timestamp.
            available=(d+pd.offsets.BDay(2)).date().isoformat()
            rows.append(["MACRO",available,kind,float(v),"FRED:"+series,d.date().isoformat()])
    return pd.DataFrame(rows,columns=EVENT_COLS)

def collect_yields(start,end):
    r=requests.get("https://fred.stlouisfed.org/graph/fredgraph.csv",
                   params={"id":",".join(SERIES),"cosd":start,"coed":end},timeout=40)
    r.raise_for_status()
    raw=pd.read_csv(io.BytesIO(r.content))
    day=next((x for x in ("observation_date","DATE","Date") if x in raw),None)
    if day is None: raise ValueError("Missing FRED observation date")
    dates=pd.to_datetime(raw[day],errors="raise")
    # Provider responses can ignore requested bounds. Enforce them locally.
    raw=raw.loc[(dates>=pd.Timestamp(start))&(dates<=pd.Timestamp(end))]
    if raw.empty: raise ValueError("No yield observations in requested range")
    return parse_yields(raw)

def macro_features(frame,events):
    if events is None or events.empty or not events.kind.isin(MACRO_KINDS).any():
        return frame,[]
    ev=events.loc[(events.symbol=="MACRO")&events.kind.isin(MACRO_KINDS)]
    daily=pd.DataFrame({"date":sorted(frame.date.unique())})
    cols=[]
    for kind in MACRO_KINDS:
        sub=ev.loc[ev.kind==kind,["available_on","value"]].copy()
        if sub.available_on.duplicated().any():
            raise ValueError("Conflicting macro observations")
        sub=sub.sort_values("available_on")
        sub["available_on"]=pd.to_datetime(sub.available_on)
        aligned=pd.merge_asof(daily[["date"]],sub,left_on="date",right_on="available_on",
                              direction="backward",tolerance=pd.Timedelta(days=7))
        daily[kind]=aligned.value
        for lag in (1,3,20):
            c=f"{kind}_change{lag}"
            daily[c]=daily[kind].diff(lag)
            cols.append(c)
        cols.append(kind)
    for short in ("2y","3m"):
        c=f"macro_slope10y_{short}"
        daily[c]=daily.macro_yield10y-daily[f"macro_yield{short}"]
        daily[c+"_change5"]=daily[c].diff(5)
        cols.extend([c,c+"_change5"])
    return frame.merge(daily,on="date",how="left",validate="many_to_one",sort=False),cols
