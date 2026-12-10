"""Point-in-time SEC filing activity; deterministic metadata, no external AI.

Only forms and acceptance/filing dates are used. No claim of semantic news
understanding. Historical source revisions remain a data-provenance limitation.
"""
import os
import re
import numpy as np
import pandas as pd
import requests
from .core import EVENT_COLS

FORM_KINDS={"8-K":"filing_8k","10-Q":"filing_periodic","10-K":"filing_periodic",
            "4":"filing_insider","13D":"filing_ownership","SC 13D":"filing_ownership",
            "SC 13G":"filing_ownership","13G":"filing_ownership"}
FILING_KINDS=tuple(sorted(set(FORM_KINDS.values())))

def parse_filings(symbol,table):
    rows=[]
    fields=("form","filingDate","accessionNumber")
    if not all(k in table for k in fields):
        raise ValueError("Missing SEC submissions fields")
    if len({len(table[k]) for k in fields})!=1:
        raise ValueError("Inconsistent SEC submissions array lengths")
    for form,day,acc in zip(*(table[k] for k in fields)):
        kind=FORM_KINDS.get(form)
        if kind is None:
            continue
        # Conservative: never expose same-day filings to the daily model.
        available=(pd.Timestamp(day)+pd.Timedelta(days=1)).date().isoformat()
        rows.append({"symbol":symbol.upper(),"available_on":available,"kind":kind,
                     "value":1.,"source":"SEC:"+acc,"event_id":acc})
    return pd.DataFrame(rows,columns=EVENT_COLS)

def collect_filings(symbol,cik,start):
    agent=os.environ.get("SEC_USER_AGENT","").strip()
    if "@" not in agent:
        raise ValueError("SEC_USER_AGENT must contain your actual contact email")
    root="https://data.sec.gov/submissions/"
    with requests.Session() as session:
        session.headers.update({"User-Agent":agent,"Accept":"application/json"})
        def fetch(name):
            if not re.fullmatch(r"CIK\d{10}(?:-submissions-\d+)?\.json",name):
                raise ValueError("Unexpected SEC archive name")
            r=session.get(root+name,timeout=30)
            r.raise_for_status()
            return r.json()
        payload=fetch(f"CIK{int(cik):010d}.json")
        parts=[parse_filings(symbol,payload["filings"]["recent"])]
        for archive in payload["filings"].get("files",[]):
            if archive["filingTo"]>=start:
                parts.append(parse_filings(symbol,fetch(archive["name"])))
        frame=pd.concat(parts,ignore_index=True).drop_duplicates()
        return frame.loc[frame.available_on>=start].sort_values(["available_on","event_id"])

def add_filing_features(frame,events):
    if events is None or events.empty or not events.kind.isin(FILING_KINDS).any():
        return frame,[]
    cols=[]
    for kind in FILING_KINDS:
        for window in (3,14,60):
            col=f"{kind}_count{window}"
            frame[col]=np.nan
            cols.append(col)
    for symbol,g in frame.groupby("symbol",sort=False):
        ev=events.loc[(events.symbol==symbol)&events.kind.isin(FILING_KINDS)]
        if ev.empty:
            continue
        coverage=ev.available_on.min()
        dates=g.date.to_numpy(dtype="datetime64[ns]")
        for kind in FILING_KINDS:
            times=np.sort(ev.loc[ev.kind==kind,"available_on"].to_numpy(dtype="datetime64[ns]"))
            for window in (3,14,60):
                n=np.searchsorted(times,dates,side="right")-np.searchsorted(times,dates-np.timedelta64(window,"D"),side="right")
                # Do not treat lack of pre-archive observations as known zero.
                frame.loc[g.index,f"{kind}_count{window}"]=np.where(dates>=np.datetime64(coverage)+np.timedelta64(window,"D"),n,np.nan)
    return frame,cols
