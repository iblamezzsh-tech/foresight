"""Delayed full-information bandit for research expert selection.

The market is not acted on. Actions select a forecast expert; rewards are
negative Brier loss of genuinely recorded forecasts. All arms' outcomes
are observed, so this is a full-information bandit, not a trading RL agent.
"""
import math
import numpy as np
import pandas as pd
from .ledger import connect
from .sessions import origin_window_open

from .expert_catalog import NAMES, arm_value, shadow_value

POLICY="bandit_v3"
MIN_COHORTS=30
HALF_LIFE=60.
PRIOR_STRENGTH=10.

def select(rows,arms,symbols,origin,now):
    names=tuple(sorted(set(arms)))
    symbols=set(symbols)
    now=pd.Timestamp(now)
    if now.tzinfo is None or "neutral" not in names or not symbols:
        raise ValueError("Invalid policy inputs")
    expected={(s,n) for s in symbols for n in names}
    groups={}; clocks={}
    for r in rows:
        if r["origin"]>=origin or r["target"]>=origin:continue
        key=(r["symbol"],r["arm"])
        if key not in expected:continue
        if pd.Timestamp(r["settled_at"])>=now:continue
        clock=(r["origin"],r["created_at"])
        if clock not in clocks:clocks[clock]=origin_window_open(*clock)
        if not clocks[clock]:continue
        p=float(r["p"]); y=float(r["actual_return"])
        if not math.isfinite(p) or not 0<=p<=1 or not math.isfinite(y):
            raise ValueError("Invalid recorded outcome")
        g=groups.setdefault((r["target"],r["origin"]),{})
        if key in g:raise ValueError("Duplicate recorded arm")
        g[key]=(p,y)
    scores=np.zeros(len(names)); mass=0.; count=0
    decay=math.exp2(-1/HALF_LIFE)
    for _,g in sorted(groups.items()):
        if set(g)!=expected:continue
        errors=[]
        for s in symbols:
            actual=[g[s,n][1] for n in names]
            if not np.allclose(actual,actual[0],atol=1e-8,rtol=1e-8):
                raise ValueError("Inconsistent recorded outcomes")
        for n in names:
            errors.append(np.mean([(g[s,n][0]-float(g[s,n][1]>0))**2 for s in symbols]))
        scores=decay*scores+np.array(errors);mass=decay*mass+1.;count+=1
    estimated=(scores+.25*PRIOR_STRENGTH)/(mass+PRIOR_STRENGTH)
    losses=dict(zip(names,estimated.tolist()))
    # Conservative action selection. Since all arms are observed, no
    # exploration trades or random actions are needed. Penalize weak evidence.
    best=min(names,key=lambda n:(losses[n],n!="neutral",n))
    if count<MIN_COHORTS or losses[best]+.002>=losses["neutral"]:best="neutral"
    return {"policy":POLICY,"action":best,"cohorts":count,"estimated_brier":losses,
            "status":"research_only","reward":"negative_brier"}

def from_ledger(path,model_id,arms,symbols,origin,now):
    db=connect(path)
    try:
        rows=db.execute("""SELECT f.model_id,f.symbol,f.origin,f.target,f.created_at,
           f.p,o.actual_return,o.settled_at FROM forecasts f JOIN outcomes o
           USING(model_id,symbol,origin,horizon) WHERE f.status IN ('expert','research')
           AND f.horizon=3 AND f.target<?""",(origin,)).fetchall()
    finally:db.close()
    prefix=model_id+":expert:"
    keys=("arm","symbol","origin","target","created_at","p","actual_return","settled_at")
    selected=[]
    for r in rows:
        if r[0].startswith(prefix):name=r[0][len(prefix):]
        elif r[0].startswith(model_id+":research:"):name=r[0][len(model_id+":research:"):]
        else:continue
        selected.append(dict(zip(keys,(name,*r[1:]))))
    return select(selected,arms,symbols,origin,now)

def attach(path,report,bundle,now):
    if bundle["horizon"]!=3:raise ValueError("Bandit requires three sessions")
    forecasts=report["forecasts"]
    symbols=bundle["data_universe"]
    if {f["symbol"] for f in forecasts}!=set(symbols) or len(forecasts)!=len(symbols):
        raise ValueError("Incomplete policy cohort")
    arms=set(forecasts[0]["expert_probabilities"])
    if any(set(f["expert_probabilities"])!=arms for f in forecasts):
        raise ValueError("Inconsistent expert set")
    # Only currently complete arms enter this decision. Each candidate is
    # scored on historical cohorts matched with neutral and the full universe.
    # Sparse event arms must not starve the always-available core arms.
    eligible={name for name in NAMES if all(shadow_value(f,name) is not None for f in forecasts)}
    core=sorted(arms)
    policy=from_ledger(path,bundle["model_id"],core,symbols,report["forecast_as_of"],now)
    comparisons={}
    for name in sorted(eligible):
        candidate=from_ledger(path,bundle["model_id"],["neutral",name],symbols,report["forecast_as_of"],now)
        comparisons[name]=candidate
    # For comparable coverage, only select a shadow arm if it wins on the
    # same historical cohorts as the core winner, not a different event subset.
    core_action=policy["action"]
    decisions={}
    for name in sorted(eligible):
        if name==core_action:continue
        matched=from_ledger(path,bundle["model_id"],sorted({"neutral",core_action,name}),
                            symbols,report["forecast_as_of"],now)
        decisions[name]={"compared_to":core_action,**matched}
        if matched["action"]==name and matched["cohorts"]>=MIN_COHORTS:
            core_action=name
    policy=dict(policy,action=core_action,shadow_comparisons=comparisons,
                available_shadow_arms=sorted(eligible),matched_decisions=decisions,
                selection_scope="fixed_order_matched_research_only")
    for f in forecasts:
        f["bandit_shadow"]={"policy":POLICY,"action":core_action,
            "p_up":float(arm_value(f,core_action)),"weight":0.}
    report["bandit"]=policy
    return report
