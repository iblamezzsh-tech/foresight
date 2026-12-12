"""Explicit, restartable collection plan; independent failures never erase snapshots."""
from __future__ import annotations

import io
import math
import os
from contextlib import closing
import pandas as pd

from .data_intelligence import utc
from .data_providers import (collect_market,collect_alfred,collect_sec,collect_news,
                             collect_filing_archive)

ADAPTERS={
    "market":("prices","yfinance",collect_market),
    "alfred":("vintages","ALFRED",collect_alfred),
    "sec":("events","SEC",collect_sec),
    "news":("events","AlphaVantage",collect_news),
    "filings":("events","SEC-filings",collect_filing_archive),
}


def collect(w,dataset,adapter,args):
    kind,provider,fn=ADAPTERS[adapter]
    try:
        data,raw,spec=fn(**args)
    except Exception as exc:
        w.failure(dataset,provider,type(exc).__name__)
        raise RuntimeError("Provider collection failed: "+type(exc).__name__) from None
    return w.ingest(dataset,kind,provider,data,raw=raw,spec={**spec,"request":args})


def sync(w,jobs,force=False):
    """Each job is a complete snapshot; resume skips only fresh matching requests.
    No job merges revised historical data silently or marks a partial run good.
    """
    if not isinstance(jobs,list) or not jobs:
        raise ValueError("Expected nonempty job list")
    seen=set()
    for j in jobs:
        if not isinstance(j,dict) or not isinstance(j.get("dataset"),str) or not j["dataset"].strip():
            raise ValueError("Invalid job dataset")
        if j["dataset"] in seen or j.get("adapter") not in ADAPTERS or not isinstance(j.get("args"),dict):
            raise ValueError("Invalid or duplicate collection job")
        age=float(j.get("refresh_hours",0))
        if not math.isfinite(age) or age<0:
            raise ValueError("Invalid refresh_hours")
        seen.add(j["dataset"])
    results=[]
    for j in jobs:
        name=j["dataset"]
        try:
            adapter=j["adapter"]
            blocked=("FRED_API_KEY" if ADAPTERS[adapter][1]=="ALFRED" and not os.environ.get("FRED_API_KEY","").strip() else
                     "SEC_USER_AGENT" if ADAPTERS[adapter][1] in {"SEC","SEC-filings"} and "@" not in os.environ.get("SEC_USER_AGENT","") else None)
            if blocked:
                w.failure(name,ADAPTERS[adapter][1],"missing_configuration:"+blocked)
                results.append({"dataset":name,"status":"blocked","required_env":blocked})
                continue
            if not force:
                try:
                    row,_=w.snapshot(name)
                except ValueError as exc:
                    if str(exc)!="No snapshot observed by cutoff":
                        raise
                else:
                    elapsed=(pd.Timestamp(utc())-pd.Timestamp(row["observed_at"])).total_seconds()/3600
                    kind,provider,_=ADAPTERS[j["adapter"]]
                    with closing(w.connect()) as db:
                        failed=db.execute("SELECT 1 FROM failures WHERE dataset=? AND provider=? AND observed_at>=? LIMIT 1",
                                          (name,provider,row["observed_at"])).fetchone()
                    if failed is None and row["kind"]==kind and row["provider"]==provider and row["spec"].get("request")==j["args"] and elapsed<float(j.get("refresh_hours",0)):
                        results.append({"dataset":name,"status":"fresh","snapshot":row["id"]})
                        continue
            info=collect(w,name,j["adapter"],j["args"])
            results.append({"dataset":name,"status":"collected","snapshot":info["snapshot"]})
        except Exception as exc:
            results.append({"dataset":name,"status":"failed","reason":type(exc).__name__})
    return {"complete":all(x["status"] in {"fresh","collected"} for x in results),"jobs":results}


def forecast(w,registry,model_id,price_dataset,event_datasets,cutoff,max_age_hours=24,research_dir=None,pit_config=None):
    """Use observed snapshots in frozen inference; never promote or settle."""
    from .core import read_prices, read_events
    from .engine import predict_saved
    from .registry import load
    from .sessions import latest_completed
    if not math.isfinite(max_age_hours) or max_age_hours<0:
        raise ValueError("Invalid freshness limit")
    day=latest_completed(pd.Timestamp(utc(cutoff)))
    manifests=[]
    def input_data(name,kind):
        row,data=w.snapshot(name,cutoff)
        age=(pd.Timestamp(row["cutoff"])-pd.Timestamp(row["observed_at"])).total_seconds()/3600
        if row["kind"]!=kind or age>max_age_hours:
            raise ValueError("Wrong dataset kind or stale snapshot: "+name)
        manifests.append({"dataset":name,"snapshot":row["id"],"observed_at":row["observed_at"],
                          "normalized_sha":row["normalized_sha"],"quality":row["quality"]})
        return io.BytesIO(data)
    prices=read_prices(input_data(price_dataset,"prices"))
    if prices.date.max()!=day or not (prices.groupby("symbol").date.max()==day).all():
        raise ValueError("Not all market symbols have the latest completed session")
    events=read_events([input_data(name,"events") for name in event_datasets])
    events=events.loc[events.available_on<=day] if not events.empty else events
    if pit_config is not None:
        pit_config={**pit_config,"warehouse":str(w.path)}
    bundle=load(registry,model_id)
    report=predict_saved(bundle,prices,events,day.date().isoformat(),research_dir,observed_before=cutoff,pit_config=pit_config)
    report["data_intelligence"]={"cutoff":utc(cutoff),"inputs":manifests,
        "evidence":"observed_snapshots_only; historical row-wise PIT not certified"}
    # Existing model semantics remain intact, but the wrapper must not imply
    # institutional certification or approved trading signals.
    for row in report["forecasts"]:
        row["status"]="abstain"
        if "data_source_certification_not_established" not in row["abstention_reasons"]:
            row["abstention_reasons"].append("data_source_certification_not_established")
    if bundle.get("pit_contract",{}).get("price_policy")=="raw_total_return":
        from .data_records import RecordStore
        from .settlement_evidence import capture
        for row in report["forecasts"]:
            row["settlement_reference"]=capture(RecordStore(w),bundle["pit_contract"],row["symbol"],row["as_of"],cutoff)
    from .review_state import apply
    return apply(report,bundle,registry)
