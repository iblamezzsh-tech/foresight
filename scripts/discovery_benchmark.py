"""Multi-horizon multimodal historical experiment; not prospective evidence."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import pandas as pd
from foresight.core import read_prices,read_events
from foresight.sources import market
from foresight.economic import collect_yields
from foresight.fundamental import collect_fundamentals
from foresight.intelligence import panel
from foresight.signal_discovery import HORIZONS,experiment,add_information,groups
from foresight.sessions import sessions
from foresight.information_v2 import load_bytes
from threadpoolctl import threadpool_limits

COHORTS={"technology":("AAPL","MSFT","NVDA","AMZN","GOOGL","META"),
         "diversified":("JPM","JNJ","PG","XOM","CAT","WMT"),
         "sectors":("XLE","XLF","XLV","XLI","XLP","XLU")}
CIKS={"AAPL":320193,"MSFT":789019,"NVDA":1045810,"AMZN":1018724,"GOOGL":1652044,"META":1326801,
      "JPM":19617,"JNJ":200406,"PG":80424,"XOM":34088,"CAT":18230,"WMT":104169}
CONTEXT=("SPY","QQQ","TLT","HYG")
START="2016-01-01"
END="2026-12-01"
CAL="2021-01-04"
HOLDOUT="2024-01-02"

def write(root,name,obj):
    (root/name).write_text(json.dumps(obj,indent=2,allow_nan=False))

def check(prices,symbols):
    expected=sessions(START,pd.Timestamp(END)-pd.Timedelta(days=1))
    for s in symbols:
        if not pd.DatetimeIndex(prices.loc[prices.symbol==s,"date"]).sort_values().equals(expected):
            raise ValueError("Incomplete fixed history: "+s)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--prices")
    p.add_argument("--events",action="append",default=[])
    p.add_argument("--information")
    p.add_argument("--calibration-start")
    p.add_argument("--holdout-start")
    p.add_argument("--out",default="artifacts/discovery")
    a=p.parse_args()
    root=Path(a.out);root.mkdir(parents=True,exist_ok=True)
    cal,hold=a.calibration_start or CAL,a.holdout_start or HOLDOUT
    records=load_bytes(Path(a.information).read_bytes()) if a.information else []
    evidence={"information_records":len(records),"sources":{},"limitations":["revised_historical_prices","fixed_survivor_cohorts",
              "FRED_latest_vintage_proxy_availability_if_used","SEC_as_filed_not_full_PIT_if_used",
              "overlapping_dates_and_horizons_not_independent","no_prospective_promotion"],"cohorts":{}}
    if a.prices:
        if not a.calibration_start or not a.holdout_start:p.error("CSV requires explicit development and holdout boundaries")
        events=read_events(a.events);cohorts={"user_csv":read_prices(a.prices)}
        evidence["sources"]["events"]="user_supplied" if len(events) else "unavailable"
    else:
        if a.events:p.error("Provider benchmark uses its fixed sources; use --prices for custom inputs")
        pieces=[];failures={}
        try:
            macro=collect_yields(START,END);pieces.append(macro)
            evidence["sources"]["macro"]={"source":"FRED_latest_vintage","rows":len(macro)}
        except Exception as exc:evidence["sources"]["macro"]={"status":"unavailable","error":type(exc).__name__}
        if "@" in os.getenv("SEC_USER_AGENT",""):
            for sym,cik in CIKS.items():
                try:pieces.append(collect_fundamentals(sym,cik))
                except Exception as exc:failures[sym]=type(exc).__name__
            evidence["sources"]["fundamental"]={"status":"attempted","failed_symbols":failures}
        else:evidence["sources"]["fundamental"]={"status":"unavailable","reason":"SEC_USER_AGENT_not_configured"}
        from foresight.core import EVENT_COLS
        events=pd.concat(pieces,ignore_index=True) if pieces else pd.DataFrame(columns=EVENT_COLS)
        context=market(CONTEXT,START,END,bars=True);context.date=pd.to_datetime(context.date);check(context,CONTEXT)
        context.symbol="CTX:"+context.symbol
        cohorts={}
        for name,symbols in COHORTS.items():
            prices=market(symbols,START,END,bars=True);prices.date=pd.to_datetime(prices.date);check(prices,symbols)
            cohorts[name]=pd.concat([prices,context],ignore_index=True)
    events["available_on"]=pd.to_datetime(events.available_on)
    event_bytes=events.to_csv(index=False).encode();(root/"events.csv").write_bytes(event_bytes)
    evidence["events_sha256"]=hashlib.sha256(event_bytes).hexdigest()
    if a.information:evidence["information_sha256"]=hashlib.sha256(Path(a.information).read_bytes()).hexdigest()
    evidence["sources"]["information"]="observed_records" if records else "unavailable"
    for name,prices in cohorts.items():
        raw=prices.sort_values(["symbol","date"]).to_csv(index=False).encode();(root/(name+".csv")).write_bytes(raw)
        entry={"prices_sha256":hashlib.sha256(raw).hexdigest(),"horizons":{}}
        evidence["cohorts"][name]=entry
        for h in HORIZONS:
            with threadpool_limits(limits=1):
                frame,cols=panel(prices,events,h)
                frame,cols=add_information(frame,cols,records)
                result=experiment(frame,cols,h,hold,cal)
            result["input_group_coverage"]={k:{"columns":len(v),"row_coverage":float(frame[v].notna().any(axis=1).mean()) if v else 0.} for k,v in groups(frame,cols).items()}
            entry["horizons"][str(h)]=result
            write(root,"evaluation.json",evidence)
            print("DISCOVERY_RESULT "+name+" "+str(h)+" "+json.dumps(result,allow_nan=False),flush=True)
    print("DISCOVERY_COMPLETE "+json.dumps({"sources":evidence["sources"],"experiments":sum(len(c["horizons"]) for c in evidence["cohorts"].values())}),flush=True)

if __name__=="__main__":main()
