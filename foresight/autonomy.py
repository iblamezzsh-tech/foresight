"""Bounded, opt-in local autonomous research orchestration.

No external AI, brokerage, self-modifying code, or automatic promotion.
Each successful cycle collects, validates, settles, predicts, learns from
recorded feedback, and commits an immutable forecast cohort.
"""
import argparse
import copy
import io
import json
import time
from pathlib import Path
import pandas as pd
from .data_intelligence import Warehouse,utc
from .data_pipeline import sync,forecast
from .core import read_prices
from .ledger import connect,record,settle
from .registry import load
from .sessions import latest_completed,origin_window_open
from .bandit import attach as attach_bandit
from .reasoning import attach as attach_reasoning

def plan_for_day(plan,day):
    jobs=copy.deepcopy(plan)
    for j in jobs:
        if j["args"].get("end")=="latest_completed":
            if j["adapter"]!="market":
                raise ValueError("Dynamic end only supported for inclusive market adapter")
            j["args"]["end"]=day
    return jobs

def cycle(config):
    now=pd.Timestamp.now(tz="UTC")
    latest=latest_completed(now)
    day=latest.date().isoformat()
    if not origin_window_open(latest,now):
        return {"status":"outside_origin_window","origin":day}
    bundle=load(config["registry"],config["model_id"])
    if bundle["synthetic"] or bundle["horizon"]!=3:
        raise ValueError("Autonomous research requires a real three-session model")
    if day<=bundle["holdout_end"]:
        raise ValueError("Origin must follow historical test")
    ledger=config["ledger"]
    db=connect(ledger)
    try:
        existing=db.execute("SELECT symbol FROM forecasts WHERE model_id=? AND origin=? AND horizon=3",
                            (bundle["model_id"],day)).fetchall()
    finally:db.close()
    if existing:
        if {r[0] for r in existing}!=set(bundle["data_universe"]):
            raise ValueError("Partial existing primary cohort; do not backfill")
        return {"status":"already_recorded","origin":day}
    w=Warehouse(config["warehouse"])
    maintenance=None
    if config.get("maintenance"):
        from .data_operations import maintain
        maintenance=maintain(w,config["maintenance"])
        if not maintenance["complete"]:
            return {"status":"maintenance_incomplete","origin":day,"maintenance":maintenance}
    information=None
    if config.get("information_capture"):
        from .information_capture import collect,export
        ic=config["information_capture"]
        information=collect(ic["db"],ic["universe"],yahoo=ic.get("yahoo",False),sec=ic.get("sec",False))
        if not config.get("research_dir"):raise ValueError("Information capture requires research_dir")
        end=pd.Timestamp.now(tz="UTC")
        export(ic["db"],Path(config["research_dir"])/"information.jsonl",end-pd.Timedelta(days=7),end)
    collection=sync(w,plan_for_day(config["jobs"],day))
    if not collection["complete"]:
        return {"status":"collection_failed","origin":day,"collection":collection}
    cutoff=utc()
    if not origin_window_open(latest,pd.Timestamp(cutoff)):
        return {"status":"window_closed_after_collection","origin":day}
    result=forecast(w,config["registry"],config["model_id"],config["price_dataset"],
        config.get("event_datasets",[]),cutoff,config.get("max_age_hours",24),config.get("research_dir"),config.get("pit_config"))
    if result["forecast_as_of"]!=day:
        raise ValueError("Forecast origin changed")
    # Settle on the identical observed price snapshot used by forecast().
    info,raw=w.snapshot(config["price_dataset"],cutoff)
    expected=result["data_intelligence"]["inputs"][0]["snapshot"]
    if info["id"]!=expected:raise ValueError("Price snapshot changed")
    prices=read_prices(io.BytesIO(raw))
    from .data_records import RecordStore
    settlement=settle(ledger,prices,store=RecordStore(w),cutoff=cutoff)
    attach_bandit(ledger,result,bundle,pd.Timestamp.now(tz="UTC"))
    from .adaptive_fusion import attach as attach_fusion
    attach_fusion(ledger,result,bundle,cutoff)
    attach_reasoning(result)
    # Primary, ordinary experts, research candidates and bandit are persisted
    # by one ledger transaction. No primary probability is modified.
    stats=record(ledger,result,bundle)
    research=None
    if config.get("continual_research"):
        from .continual_research import autonomous_audit
        try:
            research=autonomous_audit(prices,ledger,bundle["model_id"],day,cutoff,config["continual_research"]["output_dir"])
        except Exception as exc:
            research={"status":"research_failed_after_record","error_type":type(exc).__name__}
    return {"status":"recorded","continual_research":research,"origin":day,"collection":collection,"settlement":settlement,
            "maintenance":maintenance,"information_capture":information,
            "ledger":stats,"bandit":result["bandit"],"forecast":result}

def run(config,cycles=1,poll_seconds=900):
    if not isinstance(cycles,int) or not 1<=cycles<=96 or not 60<=poll_seconds<=3600:
        raise ValueError("Require 1..96 cycles and 60..3600 seconds between cycles")
    failures=0
    for i in range(cycles):
        try:
            result=cycle(config)
            failures=0 if result["status"] in {"recorded","already_recorded","outside_origin_window"} else failures+1
        except Exception as exc:
            failures+=1
            result={"status":"cycle_failed","error_type":type(exc).__name__,"consecutive_failures":failures}
        yield result
        if i+1<cycles:time.sleep(min(3600,poll_seconds*2**min(failures,4)))

def main(argv=None):
    p=argparse.ArgumentParser(prog="foresight autonomous")
    p.add_argument("--config",required=True)
    p.add_argument("--cycles",type=int,default=1)
    p.add_argument("--poll-seconds",type=int,default=900)
    args=p.parse_args(argv)
    config=json.loads(Path(args.config).read_text(encoding="utf-8"))
    for result in run(config,args.cycles,args.poll_seconds):
        print(json.dumps(result,allow_nan=False),flush=True)
