"""Append-only prospective evaluation; no real-money or order execution."""
from __future__ import annotations

import json
import os
import sqlite3
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from .sessions import latest_completed, target_session, validate_sessions, origin_window_open, sessions
from .prediction import paired_block_ci, evaluate
from .registry import load

SCHEMA = """
CREATE TABLE IF NOT EXISTS forecasts(
 model_id TEXT NOT NULL, symbol TEXT NOT NULL, origin TEXT NOT NULL, target TEXT NOT NULL,
 horizon INTEGER NOT NULL, created_at TEXT NOT NULL, p REAL NOT NULL CHECK(p BETWEEN 0 AND 1),
 reference_close REAL NOT NULL CHECK(reference_close>0), status TEXT NOT NULL,
 PRIMARY KEY(model_id,symbol,origin,horizon)
);
CREATE TABLE IF NOT EXISTS outcomes(
 model_id TEXT NOT NULL, symbol TEXT NOT NULL, origin TEXT NOT NULL, horizon INTEGER NOT NULL,
 settled_at TEXT NOT NULL, actual_return REAL NOT NULL,
 PRIMARY KEY(model_id,symbol,origin,horizon),
 FOREIGN KEY(model_id,symbol,origin,horizon) REFERENCES forecasts(model_id,symbol,origin,horizon)
);
CREATE TABLE IF NOT EXISTS policy_decisions(
 model_id TEXT NOT NULL, origin TEXT NOT NULL, policy TEXT NOT NULL,
 action TEXT NOT NULL, details TEXT NOT NULL,
 PRIMARY KEY(model_id,origin,policy)
);
CREATE TRIGGER IF NOT EXISTS immutable_policy_update BEFORE UPDATE ON policy_decisions BEGIN SELECT RAISE(ABORT,'immutable'); END;
CREATE TRIGGER IF NOT EXISTS immutable_policy_delete BEFORE DELETE ON policy_decisions BEGIN SELECT RAISE(ABORT,'immutable'); END;
CREATE TRIGGER IF NOT EXISTS immutable_f_update BEFORE UPDATE ON forecasts BEGIN SELECT RAISE(ABORT,'immutable'); END;
CREATE TRIGGER IF NOT EXISTS immutable_f_delete BEFORE DELETE ON forecasts BEGIN SELECT RAISE(ABORT,'immutable'); END;
CREATE TRIGGER IF NOT EXISTS immutable_o_update BEFORE UPDATE ON outcomes BEGIN SELECT RAISE(ABORT,'immutable'); END;
CREATE TRIGGER IF NOT EXISTS immutable_o_delete BEFORE DELETE ON outcomes BEGIN SELECT RAISE(ABORT,'immutable'); END;
"""

def connect(path):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    db=sqlite3.connect(path,timeout=20)
    db.execute("PRAGMA foreign_keys=ON")
    db.executescript(SCHEMA)
    return db

def record(path,report,bundle):
    if bundle["synthetic"]:
        raise ValueError("Synthetic models cannot enter prospective evaluation")
    latest=latest_completed().date().isoformat()
    if report["forecast_as_of"]!=latest:
        raise ValueError("Only latest completed market session can enter prospective ledger")
    if bundle["holdout_end"]>=latest:
        raise ValueError("Prospective origin must be after the evaluated holdout")
    now=datetime.now(timezone.utc).isoformat()
    if not origin_window_open(latest, now):
        raise ValueError("Forecast recording closes at next session open")
    db=connect(path)
    inserted=0
    baseline_inserted=0
    expert_inserted=0
    research_inserted=0
    bandit_inserted=0
    try:
        with db:
            for f in report["forecasts"]:
                target=target_session(f["as_of"],bundle["horizon"]).date().isoformat()
                if target!=f["target_session"] or f["as_of"]!=latest:
                    raise ValueError("Invalid forecast horizon or origin")
                entries=[(bundle["model_id"],f["p_up"],f["status"],"model")]
                for name,p in f.get("baseline_probabilities",{}).items():
                    if name not in ("neutral","historical","ticker_prior","momentum","trailing_frequency"):
                        raise ValueError("Unknown baseline")
                    entries.append((bundle["model_id"]+":baseline:"+name,p,"baseline","baseline"))
                for name,p in f.get("expert_probabilities",{}).items():
                    from .stacking import EXPERTS
                    if name not in EXPERTS: raise ValueError("Unknown expert")
                    entries.append((bundle["model_id"]+":expert:"+name,p,"expert","expert"))
                if f.get("research_experts"):
                    from .research_hub import NAMES
                    from .information_v2 import NAME as INFORMATION_NAME
                    for name,entry in f["research_experts"].items():
                        if name not in (*NAMES,INFORMATION_NAME) or entry["weight"]!=0:
                            raise ValueError("Invalid shadow research expert")
                        if entry["status"]=="unavailable" and entry["p_up"] is None:
                            continue
                        if entry["status"]!="shadow_prediction" or entry["p_up"] is None:
                            raise ValueError("Invalid shadow research status")
                        entries.append((bundle["model_id"]+":research:"+name,entry["p_up"],"research","research"))
                if "bandit_shadow" in f:
                    b=f["bandit_shadow"]
                    from .bandit import POLICY
                    action=b["action"]
                    source=(f.get("research_experts",{}).get("deep",{}).get("p_up") if action=="deep" else f.get("expert_probabilities",{}).get(action))
                    if b["policy"]!=POLICY or b["weight"]!=0 or source is None or b["p_up"]!=source:
                        raise ValueError("Invalid bandit shadow")
                    policy=report.get("bandit",{})
                    if policy.get("policy")!=POLICY or policy.get("action")!=action:
                        raise ValueError("Missing consistent policy provenance")
                    detail=json.dumps(policy,sort_keys=True,allow_nan=False)
                    key=(bundle["model_id"],latest,POLICY)
                    prev=db.execute("SELECT action,details FROM policy_decisions WHERE model_id=? AND origin=? AND policy=?",key).fetchone()
                    if prev is not None and prev!=(action,detail):raise ValueError("Attempted policy revision")
                    if prev is None:db.execute("INSERT INTO policy_decisions VALUES(?,?,?,?,?)",(*key,action,detail))
                    entries.append((bundle["model_id"]+":policy:"+POLICY,b["p_up"],"research","bandit"))
                for mid,p,status,category in entries:
                    key=(mid,f["symbol"],latest,bundle["horizon"])
                    current=(p,f["reference_close"],target,status)
                    if not np.isfinite(p) or not 0<=p<=1:
                        raise ValueError("Invalid forecast probability")
                    previous=db.execute("SELECT p,reference_close,target,status FROM forecasts WHERE model_id=? AND symbol=? AND origin=? AND horizon=?",key).fetchone()
                    if previous is not None:
                        if previous!=current:
                            raise ValueError("Attempted revision of immutable forecast")
                        continue
                    db.execute("INSERT INTO forecasts VALUES(?,?,?,?,?,?,?,?,?)",
                        (key[0],key[1],key[2],target,key[3],now,current[0],current[1],current[3]))
                    if category=="baseline": baseline_inserted+=1
                    elif category=="expert": expert_inserted+=1
                    elif category=="research": research_inserted+=1
                    elif category=="bandit": bandit_inserted+=1
                    else: inserted+=1
    finally:
        db.close()
    return {"inserted":inserted,"baseline_inserted":baseline_inserted,"expert_inserted":expert_inserted,"research_inserted":research_inserted,"bandit_inserted":bandit_inserted,"origin":latest}

def settle(path,prices):
    validate_sessions(prices)
    current=latest_completed()
    lookup=prices.set_index(["symbol","date"]).close
    db=connect(path); settled=0; revisions=0; missing=0
    try:
        with db:
            rows=db.execute("""SELECT f.model_id,f.symbol,f.origin,f.target,f.horizon,f.reference_close
              FROM forecasts f LEFT JOIN outcomes o USING(model_id,symbol,origin,horizon)
              WHERE o.model_id IS NULL AND f.target<=?""",(current.date().isoformat(),)).fetchall()
            for mid,symbol,origin,target,horizon,ref in rows:
                a=(symbol,pd.Timestamp(origin)); b=(symbol,pd.Timestamp(target))
                if a not in lookup.index or b not in lookup.index:
                    missing+=1; continue
                observed=float(lookup.loc[a])
                # Historical adjusted prices may be revised. Do not silently
                # mix scales or manufacture a return when origin data changed.
                if not np.isclose(observed,ref,rtol=1e-6,atol=1e-8):
                    revisions+=1; continue
                actual=float(lookup.loc[b]/ref-1)
                db.execute("INSERT INTO outcomes VALUES(?,?,?,?,?,?)",
                           (mid,symbol,origin,horizon,datetime.now(timezone.utc).isoformat(),actual))
                settled+=1
    finally:
        db.close()
    return {"settled":settled,"missing_prices":missing,"origin_price_revisions":revisions}

def compare(path,champion,challenger,start,end,expected_symbols=None):
    if champion==challenger or pd.Timestamp(start)>pd.Timestamp(end):
        raise ValueError("Need two distinct models and an ordered review window")
    start=pd.Timestamp(start).date().isoformat(); end=pd.Timestamp(end).date().isoformat()
    if pd.Timestamp(end)>latest_completed():
        raise ValueError("Review must end on or before the latest completed session")
    db=connect(path)
    try:
        frames=[]
        expected_counts=[]
        for mid in (champion,challenger):
            expected_counts.append(db.execute("SELECT COUNT(*) FROM forecasts WHERE model_id=? AND origin BETWEEN ? AND ? AND target<=?",(mid,start,end,end)).fetchone()[0])
            frames.append(pd.read_sql_query("""SELECT symbol,origin,target,horizon,p,actual_return
               FROM forecasts JOIN outcomes USING(model_id,symbol,origin,horizon)
               WHERE model_id=? AND origin BETWEEN ? AND ? AND target<=?""",
               db,params=(mid,start,end,end)))
    finally:
        db.close()
    left,right=frames
    paired=left.merge(right,on=["symbol","origin","target","horizon"],suffixes=("_old","_new"))
    if paired.empty:
        return {"passed":False,"reason":"no_paired_prospective_outcomes","rows":0}
    if paired.horizon.nunique()!=1 or not np.allclose(paired.actual_return_old,paired.actual_return_new,atol=1e-8,rtol=1e-8):
        raise ValueError("Inconsistent paired outcomes or horizons")
    horizon=int(paired.horizon.iloc[0]); paired["date"]=pd.to_datetime(paired.origin)
    paired["target"]=(paired.actual_return_new>0).astype(int)
    old=paired.p_old.to_numpy(); new=paired.p_new.to_numpy()
    a=evaluate(paired.target,old); b=evaluate(paired.target,new)
    ci=paired_block_ci(paired,new,old,horizon)
    # Require equal evaluated coverage, enough time blocks and lower proper scores.
    coverage=len(paired)==len(left)==len(right)==expected_counts[0]==expected_counts[1]
    expected_dates=sessions(start,end)
    expected_origins=expected_dates[:-horizon] if len(expected_dates)>horizon else expected_dates[:0]
    expected_symbols=set(expected_symbols or paired.symbol.unique())
    expected_keys={(d.date().isoformat(),s) for d in expected_origins for s in expected_symbols}
    observed_keys=set(zip(paired.origin,paired.symbol))
    coverage=coverage and expected_keys==observed_keys
    passed=bool(coverage and paired.date.nunique()>=max(100,8*horizon)
                and ci["ci95"] is not None and ci["ci95"][1]<0
                and b["log_loss"]<a["log_loss"] and b["brier"]<a["brier"])
    return {"passed":passed,"rows":len(paired),"dates":int(paired.date.nunique()),
            "equal_coverage":coverage,"horizon":horizon,"start":start,"end":end,
            "champion_metrics":a,"challenger_metrics":b,"paired_brier":ci}

def atomic_json(path,data):
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    fd,tmp=tempfile.mkstemp(dir=path.parent,prefix=".state-")
    try:
        with os.fdopen(fd,"w",encoding="utf-8") as f:
            json.dump(data,f,allow_nan=False,indent=2)
        os.replace(tmp,path)
    finally:
        if os.path.exists(tmp): os.unlink(tmp)

def promote(registry,ledger,champion,challenger,start,end):
    # Manual reviewed promotion; no unattended trading or code self-modification.
    old,new=load(registry,champion),load(registry,challenger)
    if old["horizon"]!=new["horizon"] or old["synthetic"] or new["synthetic"]:
        raise ValueError("Incompatible model candidates")
    if not new["historical_evidence"] or not new["distribution_evidence"]:
        raise ValueError("Challenger has not passed historical research gates")
    h=new["horizon"]
    path=Path(registry)/f"champion-{h}.json"
    state=json.loads(path.read_text()) if path.exists() else {"active":champion,"history":[],"review_end":""}
    if state["active"]!=champion or pd.Timestamp(start).date().isoformat()<=state["review_end"]:
        raise ValueError("Wrong champion or review window already consumed")
    if pd.Timestamp(start).date().isoformat()<=max(old["holdout_end"],new["holdout_end"]):
        raise ValueError("Review window overlaps historical evaluation")
    if old.get("data_universe")!=new.get("data_universe"):
        raise ValueError("Promotion requires the same declared symbol universe")
    review=compare(ledger,champion,challenger,start,end,new.get("data_universe"))
    state["review_end"]=pd.Timestamp(end).date().isoformat()
    state["review"]=review
    if review["passed"]:
        state["history"].append(champion)
        state["active"]=challenger
    atomic_json(path,state)
    return {"active":state["active"],**review}

def rollback(registry,horizon):
    path=Path(registry)/f"champion-{horizon}.json"
    state=json.loads(path.read_text())
    if not state["history"]:
        raise ValueError("No previous champion")
    prior=state["history"].pop()
    load(registry,prior)
    state["active"]=prior
    # Never rewind the consumed review window.
    atomic_json(path,state)
    return {"active":prior,"review_end":state["review_end"]}

def monitor(path,model_id,window=60):
    """Monitor matured prospective loss, not unobserved outcomes."""
    if window<20:
        raise ValueError("Monitoring window must be at least 20 sessions")
    db=connect(path)
    try:
        frame=pd.read_sql_query("""SELECT origin,p,actual_return FROM forecasts
           JOIN outcomes USING(model_id,symbol,origin,horizon) WHERE model_id=?
           ORDER BY origin""",db,params=(model_id,))
        pending=db.execute("""SELECT COUNT(*) FROM forecasts f
            LEFT JOIN outcomes o USING(model_id,symbol,origin,horizon)
            WHERE f.model_id=? AND o.model_id IS NULL AND f.target<=?""",
            (model_id,latest_completed().date().isoformat())).fetchone()[0]
    finally:
        db.close()
    dates=sorted(frame.origin.unique())
    if len(dates)<2*window:
        return {"dates":len(dates),"unsettled_matured":pending,"status":"insufficient_prospective_history"}
    earlier=frame[frame.origin.isin(dates[-2*window:-window])]
    recent=frame[frame.origin.isin(dates[-window:])]
    def score(x): return evaluate((x.actual_return>0).astype(int),x.p.to_numpy())
    a,b=score(earlier),score(recent)
    return {"dates":len(dates),"previous":a,"recent":b,"unsettled_matured":pending,
            "status":"review_required" if pending or b["brier"]>a["brier"]+.03 or abs(b["mean_probability"]-b["positive_frequency"])>.1 else "no_threshold_alert",
            "warning":"Heuristic monitoring, not proof of concept drift; no automatic promotion."}

def review_baselines(path,bundle,start,end):
    """Evaluate immutable, contemporaneous baseline predictions, not hindsight priors."""
    if bundle["synthetic"]:
        raise ValueError("Synthetic model has no prospective evidence")
    if pd.Timestamp(start).date().isoformat()<=bundle["holdout_end"]:
        raise ValueError("Prospective window must follow historical evaluation")
    names=("neutral","historical","ticker_prior","momentum","trailing_frequency")
    result={n:compare(path,bundle["model_id"]+":baseline:"+n,bundle["model_id"],
                      start,end,bundle["data_universe"]) for n in names}
    # Individual intervals are exploratory; report no automatic approval.
    return {"model_id":bundle["model_id"],"comparisons":result,
            "all_individual_gates_passed":all(r["passed"] for r in result.values()),
            "status":"research_only","warning":"No automatic approval; multiple comparisons and future drift remain."}

def review_experts(path,bundle,start,end):
    """Compare originally recorded expert probabilities, not recomputed history."""
    from .stacking import EXPERTS
    if bundle["synthetic"] or pd.Timestamp(start).date().isoformat()<=bundle["holdout_end"]:
        raise ValueError("Need real prospective dates after the historical evaluation")
    results={n:compare(path,bundle["model_id"]+":baseline:neutral",
                        bundle["model_id"]+":expert:"+n,start,end,bundle["data_universe"])
             for n in EXPERTS}
    return {"model_id":bundle["model_id"],"comparisons":results,
            "status":"research_only","warning":"Exploratory individual comparisons, no automatic promotion."}
