"""One manual, bounded research cycle on the frozen V0.9 model.

Run using the archived V0.9 source and its exact recorded runtime. The new
challenger consumes actual immutable journal outcomes, not recalculated history.
"""
import json
import sys
from pathlib import Path
import pandas as pd
from foresight.sources import market
from foresight.economic import collect_yields
from foresight.registry import load
from foresight.engine import predict_saved
from foresight.ledger import connect,record,settle
from foresight.sessions import latest_completed,origin_window_open,validate_sessions

# New challenger module is loaded explicitly by the workflow from main.
from foresight.prospective_challenger import challenger_report

MODEL="b2a08f6413ca3637d657a4b3"

def main(root):
    root=Path(root)
    bundle=load(root/"registry",MODEL)
    latest=latest_completed()
    end=(latest+pd.Timedelta(days=1)).date().isoformat()
    symbols=bundle["data_universe"]
    context=[s.removeprefix("CTX:") for s in bundle["context_universe"]]
    p=market(symbols+context,"2016-01-01",end,bars=True)
    p.date=pd.to_datetime(p.date)
    p.loc[p.symbol.isin(context),"symbol"]="CTX:"+p.loc[p.symbol.isin(context),"symbol"]
    validate_sessions(p)
    ledger=root/"experience.db"
    settlement=settle(ledger,p)
    summary={"latest":latest.date().isoformat(),"settlement":settlement}
    if origin_window_open(latest):
        origin=latest.date().isoformat()
        db=connect(ledger)
        try:
            existing=db.execute("SELECT COUNT(*) FROM forecasts WHERE model_id=? AND origin=?",(MODEL,origin)).fetchone()[0]
        finally: db.close()
        if existing:
            if existing!=len(symbols): raise ValueError("Partial existing cohort")
            summary["forecast"]="already_recorded"
        else:
            e=collect_yields("2016-01-01",end);e.available_on=pd.to_datetime(e.available_on)
            f=predict_saved(bundle,p,e)
            if set(x["symbol"] for x in f["forecasts"])!=set(symbols):
                raise ValueError("Incomplete forecast cohort")
            new,candidate=challenger_report(ledger,f,bundle)
            summary["primary"]=record(ledger,f,bundle)
            summary["challenger"]=record(ledger,new,candidate)
            summary["challenger_weights"]=new["weights"]
            summary["matured_cohorts"]=new["matured_cohorts"]
            archive=root/"forecasts";archive.mkdir(exist_ok=True)
            (archive/(origin+".json")).write_text(json.dumps({"primary":f,"challenger":new},indent=2,allow_nan=False))
    else:
        summary["forecast"]="outside_origin_window"
    print("RESEARCH_CYCLE_RESULT "+json.dumps(summary,allow_nan=False))

if __name__=="__main__":
    main(sys.argv[1])
