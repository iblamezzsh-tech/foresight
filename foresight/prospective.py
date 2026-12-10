"""Actual recorded-feedback learning, separate from retrospective replay.

A challenger mixture uses only completed cohorts whose original expert
probabilities were recorded before the next session opened. No predictions
are recomputed to train it. No brokerage or automatic promotion.
"""
import math
import numpy as np
import pandas as pd
from .ledger import connect
from .sessions import origin_window_open

POLICY="recorded_mix_v1"
HALF_LIFE=40.
TEMPERATURE=25.
EXPLORATION=.15
MIN_COHORTS=20

def weights_from_records(rows, experts, origin, universe):
    names=tuple(sorted(experts))
    if not names or not universe: raise ValueError("Missing expert or target universe")
    universe=set(universe)
    loss=np.zeros(len(names))
    decay=math.exp2(-1/HALF_LIFE)
    cohorts={}
    checked_windows={}
    for r in rows:
        # Strictly mature before current origin; same-day settlement excluded.
        if r["target"]>=origin or r["origin"]>=origin: continue
        if r["expert"] not in names or r["symbol"] not in universe: continue
        window=(r["origin"],r["created_at"])
        if window not in checked_windows:
            checked_windows[window]=origin_window_open(*window)
        if not checked_windows[window]: continue
        if pd.Timestamp(r["settled_at"]).date()>pd.Timestamp(origin).date(): continue
        key=(r["symbol"],r["expert"])
        bucket=cohorts.setdefault((r["target"],r["origin"]),{})
        if key in bucket: raise ValueError("Duplicate expert outcome")
        bucket[key]=r
    count=0
    expected={(s,n) for s in universe for n in names}
    for _,bucket in sorted(cohorts.items()):
        if set(bucket)!=expected: continue
        errors=[]
        for name in names:
            v=[]
            for symbol in sorted(universe):
                r=bucket[symbol,name]
                outcomes=[bucket[symbol,n]["actual_return"] for n in names]
                if not np.allclose(outcomes,outcomes[0],rtol=1e-8,atol=1e-8):
                    raise ValueError("Inconsistent cohort outcomes")
                p=float(r["p"])
                if not math.isfinite(p) or not 0<=p<=1: raise ValueError("Invalid recorded probability")
                p=np.clip(p,1e-6,1-1e-6)
                v.append(-math.log(p if r["actual_return"]>0 else 1-p))
            errors.append(float(np.mean(v)))
        loss=decay*loss+(1-decay)*np.asarray(errors)
        count+=1
    if count<MIN_COHORTS:
        if "neutral" not in names: raise ValueError("Neutral anchor required")
        return {n:float(n=="neutral") for n in names},count
    raw=np.exp(-TEMPERATURE*(loss-loss.min()))
    w=(1-EXPLORATION)*raw/raw.sum()+EXPLORATION/len(names)
    return dict(zip(names,w.tolist())),count

def recorded_weights(path,model_id,experts,origin,universe):
    db=connect(path)
    try:
        rows=db.execute("""SELECT f.model_id,f.symbol,f.origin,f.target,f.created_at,
           f.p,o.actual_return,o.settled_at FROM forecasts f JOIN outcomes o
           USING(model_id,symbol,origin,horizon) WHERE f.status='expert'
           AND f.target<? AND f.horizon=3""",(origin,)).fetchall()
    finally: db.close()
    prefix=model_id+":expert:"
    keys=("expert","symbol","origin","target","created_at","p","actual_return","settled_at")
    selected=[dict(zip(keys,(r[0][len(prefix):],*r[1:]))) for r in rows if r[0].startswith(prefix)]
    return weights_from_records(selected,experts,origin,universe)

def challenger_report(path,report,bundle):
    from .stacking import EXPERTS
    origin=report["forecast_as_of"]
    universe=bundle["data_universe"]
    if set(f["symbol"] for f in report["forecasts"])!=set(universe):
        raise ValueError("Incomplete target universe")
    weights,cohorts=recorded_weights(path,bundle["model_id"],EXPERTS,origin,universe)
    out=[]
    for f in report["forecasts"]:
        p=f["expert_probabilities"]
        if set(p)!=set(weights): raise ValueError("Incomplete expert probabilities")
        value=sum(weights[k]*p[k] for k in weights)
        out.append({"symbol":f["symbol"],"as_of":origin,"target_session":f["target_session"],
                    "reference_close":f["reference_close"],"p_up":float(value),"status":"abstain"})
    candidate=dict(bundle,model_id=bundle["model_id"]+":"+POLICY)
    return {"forecast_as_of":origin,"forecasts":out,"weights":weights,
            "matured_cohorts":cohorts,"policy":POLICY},candidate
