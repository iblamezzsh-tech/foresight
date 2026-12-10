"""Read-only, matched prospective review of originally recorded information forecasts."""
from __future__ import annotations
import argparse
from contextlib import closing
import json
from pathlib import Path
import sqlite3

import numpy as np
import pandas as pd
from .sessions import origin_window_open,target_session
import pandas_market_calendars as mcal
from functools import lru_cache
from .prediction import evaluate,paired_block_ci
from .stacking import date_weights,weighted_loss
from .information_validation import diagnostics
from .information_v2 import stamp,NAME

BASELINES=("neutral","historical","ticker_prior","momentum","trailing_frequency")
MIN_COHORTS=100
def review(path,model_id,symbols,start,end,cutoff):
    """No outcome reconstruction, no mutations, no automatic promotion."""
    start=pd.Timestamp(start).date().isoformat();end=pd.Timestamp(end).date().isoformat()
    cut=stamp(cutoff)
    if start>end or end>cut.date().isoformat() or cut>pd.Timestamp.now(tz="UTC"):
        raise ValueError("Invalid review window")
    symbols=sorted(set(symbols))
    if not symbols or len(symbols)>100 or not model_id:
        raise ValueError("Explicit model and universe required")
    ids={"primary":model_id,"information":model_id+":research:"+NAME}
    ids.update({n:model_id+":baseline:"+n for n in BASELINES})
    inverse={v:k for k,v in ids.items()}
    uri=Path(path).resolve().as_uri()+"?mode=ro"
    with closing(sqlite3.connect(uri,uri=True)) as db:
        rows=db.execute("SELECT f.model_id,f.symbol,f.origin,f.target,f.created_at,f.p,f.reference_close,"
                        "o.actual_return,o.settled_at FROM forecasts f LEFT JOIN outcomes o "
                        "USING(model_id,symbol,origin,horizon) WHERE f.horizon=3 AND f.origin BETWEEN ? AND ? "
                        "AND f.model_id IN ("+",".join("?" for _ in ids)+")",
                        (start,end,*ids.values())).fetchall()
    groups={};origins=set();invalid=0
    @lru_cache(maxsize=None)
    def maturity(origin):
        target=target_session(origin,3).date().isoformat()
        schedule=mcal.get_calendar("NASDAQ").schedule(start_date=target,end_date=target)
        return target,schedule.iloc[0].market_close
    @lru_cache(maxsize=None)
    def valid_origin(origin,created):
        return origin_window_open(origin,created)
    for mid,sym,origin,target,created,p,ref,ret,settled in rows:
        if sym not in symbols:continue
        origins.add(origin)
        if ret is None or settled is None:continue
        try:
            expected,target_close=maturity(origin)
            if (target!=expected or
                not valid_origin(origin,created) or stamp(created)>cut or stamp(settled)>cut or
                stamp(settled)<=stamp(created) or stamp(settled)<target_close or
                not np.isfinite([p,ref,ret]).all() or not 0<=p<=1 or ref<=0):
                invalid+=1;continue
        except (TypeError,ValueError):invalid+=1;continue
        if inverse[mid]=="neutral" and p!=.5:
            invalid+=1;continue
        groups.setdefault(origin,{}).setdefault(sym,{})[inverse[mid]]=(p,ref,ret,target,created)
    matched=[];excluded={}
    for origin in sorted(origins):
        cohort=groups.get(origin,{})
        if set(cohort)!=set(symbols) or any(set(cohort[s])!=set(ids) for s in symbols):
            excluded[origin]="incomplete_matched_cohort";continue
        records=[]
        for sym in symbols:
            entries=cohort[sym]
            reference=entries["primary"]
            if any(x[3]!=reference[3] or stamp(x[4])!=stamp(reference[4]) or not np.isclose(x[1],reference[1],rtol=1e-10,atol=1e-10)
                   or not np.isclose(x[2],reference[2],rtol=1e-10,atol=1e-10) for x in entries.values()):
                break
            records.append({"date":pd.Timestamp(origin),"symbol":sym,"target":int(reference[2]>0),
                            **{k:v[0] for k,v in entries.items()}})
        if len(records)!=len(symbols):
            excluded[origin]="inconsistent_settlement";continue
        matched.extend(records)
    result={"status":"research_only","model_id":model_id,"symbols":symbols,
            "origin_count":len(origins),"matched_cohorts":len({r["date"] for r in matched}),
            "excluded":excluded,"invalid_rows":invalid,"promotion_eligible":False,
            "blockers":["independent_source_and_model_review_required"]}
    if not matched:
        result["blockers"].append("no_complete_settled_cohorts");return result
    f=pd.DataFrame(matched);y=f.target.to_numpy();w=date_weights(f)
    result["metrics"]={k:{**evaluate(y,f[k].to_numpy()),
                           "date_log_loss":weighted_loss(y,f[k].to_numpy(),w)} for k in ids}
    result["comparisons"]={k:paired_block_ci(f,f.information.to_numpy(),f[k].to_numpy(),3,
                          replicates=2000,alpha=.05/(len(ids)-1)) for k in ids if k!="information"}
    result["reliability"]=diagnostics(y,f.information.to_numpy())
    if result["matched_cohorts"]<MIN_COHORTS:result["blockers"].append("insufficient_prospective_cohorts")
    if any(c["ci95"] is None or c["ci95"][1]>=0 or result["metrics"]["information"]["date_log_loss"]>=result["metrics"][k]["date_log_loss"]
           for k,c in result["comparisons"].items()):
        result["blockers"].append("no_clear_advantage_over_all_references")
    if invalid:result["blockers"].append("invalid_recorded_evidence")
    if excluded:result["blockers"].append("incomplete_or_inconsistent_coverage")
    return result

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--db",required=True);p.add_argument("--model-id",required=True)
    p.add_argument("--symbols",nargs="+",required=True);p.add_argument("--start",required=True)
    p.add_argument("--end",required=True);p.add_argument("--cutoff",required=True)
    a=p.parse_args()
    print(json.dumps(review(a.db,a.model_id,a.symbols,a.start,a.end,a.cutoff),indent=2,allow_nan=False))
if __name__=="__main__":main()
