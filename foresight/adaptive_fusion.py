"""Prospective, matched-cohort learning across recorded expert domains.

No orders, promotion, self-training on predictions, or primary-weight changes.
A fixed learning algorithm is replayed prequentially, using only outcomes
actually settled before each historical forecast was issued.
"""
import hashlib
import json
import math
import numpy as np
import pandas as pd
from .expert_catalog import NAMES, shadow_value
from .sessions import origin_window_open
from .prediction import paired_block_ci

POLICY="adaptive_fusion_v2"
MIN_TRAIN=60
MIN_EVAL=40

def probabilities(row):
    result={"primary":float(row["p_up"])}
    result.update({"expert:"+k:float(v) for k,v in row.get("expert_probabilities",{}).items()})
    for name in NAMES:
        p=shadow_value(row,name)
        if p is not None:result["research:"+name]=p
    if any(not math.isfinite(p) or not 0<=p<=1 for p in result.values()):
        raise ValueError("Invalid fusion probability")
    return result

def _cohorts(rows,symbols,arms,origin,cutoff):
    wanted={(s,a) for s in symbols for a in arms}
    groups={}; clocks={}
    for r in rows:
        key=(r["symbol"],r["arm"])
        if key not in wanted or not r["origin"]<r["target"]<origin:continue
        created=pd.Timestamp(r["created_at"]); settled=pd.Timestamp(r["settled_at"])
        if created.tzinfo is None or settled.tzinfo is None:raise ValueError("Naive experience clock")
        if not created<settled<cutoff:continue
        ck=(r["origin"],r["created_at"])
        if ck not in clocks:clocks[ck]=origin_window_open(*ck)
        if not clocks[ck]:continue
        p=float(r["p"]); actual=float(r["actual_return"])
        if not math.isfinite(p) or not 0<=p<=1 or not math.isfinite(actual):raise ValueError("Invalid experience")
        g=groups.setdefault((r["origin"],r["target"]),{})
        if key in g:raise ValueError("Duplicate experience key")
        g[key]=(p,actual,created,settled)
    output=[]
    for (day,target),g in sorted(groups.items()):
        if set(g)!=wanted:continue
        x=[]; y=[]
        for s in symbols:
            actual=[g[s,a][1] for a in arms]
            if not np.allclose(actual,actual[0],atol=1e-8,rtol=1e-8):raise ValueError("Inconsistent outcomes")
            x.append([g[s,a][0] for a in arms]);y.append(float(actual[0]>0))
        output.append((day,target,x,y,min(v[2] for v in g.values()).isoformat(),
                       max(v[3] for v in g.values()).isoformat()))
    if len({x[0] for x in output})!=len(output):raise ValueError("Inconsistent cohort horizons")
    return output

def _weights(cohorts,arms):
    x=np.asarray([c[2] for c in cohorts]); y=np.asarray([c[3] for c in cohorts])
    loss=((x-y[:,:,None])**2).mean(axis=1)
    decay=np.exp2(-np.arange(len(x)-1,-1,-1)/60.)
    risk=(decay@loss+2.5)/(decay.sum()+10.)
    w=np.exp(-8*(risk-risk.min()));w/=w.sum()
    # Shrink learned mixture to the frozen primary; no single new expert dominates.
    w*=.5;w[arms.index("primary")]+=.5
    return w

def learn(rows,symbols,current_arms,origin,cutoff,horizon=3):
    cutoff=pd.Timestamp(cutoff)
    if cutoff.tzinfo is None or horizon!=3 or not symbols:raise ValueError("Invalid fusion inputs")
    symbols=sorted(set(symbols)); current=set(current_arms)
    core=sorted(a for a in current if a=="primary" or a.startswith("expert:"))
    if not {"primary","expert:neutral"}.issubset(core):raise ValueError("Missing core references")
    result={"policy":POLICY,"action":"primary_fallback","status":"insufficient_matched_experience",
            "weights":{"primary":1.},"primary_weight":0.,"cohorts":0,"validation":None}
    # Freeze eligibility using only the earlier chronological development block.
    # Sparse domains cannot starve the core; no candidate selection on validation.
    cohorts=_cohorts(rows,symbols,core,origin,cutoff)
    result["cohorts"]=len(cohorts)
    if len(cohorts)<MIN_TRAIN+MIN_EVAL+3:return result
    boundary=cohorts[int(.6*len(cohorts))][0]
    boundary_clock=pd.Timestamp(cohorts[int(.6*len(cohorts))][4])
    dev=[r for r in rows if r["target"]<boundary and pd.Timestamp(r["settled_at"])<boundary_clock]
    arms=list(core)
    for a in sorted(current-set(core)):
        if not a.startswith("research:"):continue
        trial=sorted(arms+[a])
        if len(_cohorts(dev,symbols,trial,boundary,boundary_clock))>=MIN_TRAIN:arms=trial
    matched=_cohorts(rows,symbols,arms,origin,cutoff)
    train=[c for c in matched if c[1]<boundary and pd.Timestamp(c[5])<boundary_clock]
    test=[c for c in matched if c[0]>=boundary]
    result.update(arms=arms,development_cohorts=len(train),validation_cohorts=len(test),
                  validation_start=boundary)
    if len(train)<MIN_TRAIN or len(test)<MIN_EVAL:return result
    # Prequential evaluation: replay the same update rule at each origin,
    # with actual receipt clocks, not merely target dates. No future outcomes.
    predictions=[]; counts=[]
    for c in test:
        clock=pd.Timestamp(c[4])
        history=[h for h in matched if h[1]<c[0] and pd.Timestamp(h[5])<clock]
        if len(history)<MIN_TRAIN:raise ValueError("Development cohort disappeared")
        predictions.append(np.asarray(c[2])@_weights(history,arms))
        counts.append(len(history))
    x=np.asarray([c[2] for c in test]);y=np.asarray([c[3] for c in test])
    p=np.asarray(predictions)
    frame=pd.DataFrame({"date":np.repeat([c[0] for c in test],len(symbols)),"target":y.ravel()})
    scores={}
    references=[a for a in ("primary","expert:neutral","expert:historical",
                   "expert:ticker_prior","expert:momentum","expert:trailing_frequency") if a in arms]
    for name in references:
        scores[name]=paired_block_ci(frame,p.ravel(),x[:,:,arms.index(name)].ravel(),horizon,alpha=.05/len(references))
    result["validation"]=scores
    result["validation_protocol"]="prequential_actual_settlement_clock"
    result["validation_history_range"]=[min(counts),max(counts)]
    result["training_sha256"]=hashlib.sha256(json.dumps(matched,separators=(",",":"),allow_nan=False).encode()).hexdigest()
    # Brier improvement is necessary, but reject a candidate that worsens
    # log loss against any baseline (especially overconfident tails).
    def logloss(q):
        q=np.clip(q,1e-6,1-1e-6)
        return float((-y*np.log(q)-(1-y)*np.log1p(-q)).mean())
    result["validation_log_loss"]={"candidate":logloss(p),**{a:logloss(x[:,:,arms.index(a)]) for a in references}}
    if not all(v["ci95"] is not None and v["ci95"][1]<-.001 for v in scores.values()) or any(
        result["validation_log_loss"]["candidate"]>result["validation_log_loss"][a] for a in references):
        result["status"]="validation_gate_failed";return result
    w=_weights(matched,arms)
    result.update(action="learned_mixture",status="shadow_validation_passed",
                  weights={a:float(v) for a,v in zip(arms,w)},live_training_cohorts=len(matched))
    return result

def attach(path,report,bundle,cutoff):
    from .ledger import connect
    if bundle["horizon"]!=3:return report
    forecasts=report["forecasts"]; symbols=sorted(bundle["data_universe"])
    if sorted(f["symbol"] for f in forecasts)!=symbols:raise ValueError("Incomplete fusion cohort")
    values=[probabilities(f) for f in forecasts]
    common=set.intersection(*(set(v) for v in values))
    if not {"primary","expert:neutral"}.issubset(common):return report
    mid=bundle["model_id"]; origin=report["forecast_as_of"]
    db=connect(path)
    try:
        raw=db.execute("""SELECT f.model_id,f.symbol,f.origin,f.target,f.created_at,f.p,o.actual_return,o.settled_at
            FROM forecasts f JOIN outcomes o USING(model_id,symbol,origin,horizon)
            WHERE f.horizon=3 AND f.target<? AND
            (f.model_id=? OR substr(f.model_id,1,?)=?)
            AND f.status IN ('expert','research','abstain','research_signal')""",
            (origin,mid,len(mid)+1,mid+":")).fetchall()
    finally:db.close()
    rows=[]
    for model,*rest in raw:
        arm="primary" if model==mid else model[len(mid)+1:] if model.startswith(mid+":") else ""
        if arm in common:rows.append(dict(zip(("arm","symbol","origin","target","created_at","p","actual_return","settled_at"),(arm,*rest))))
    policy=learn(rows,symbols,common,origin,cutoff)
    for row,v in zip(forecasts,values):
        row["adaptive_fusion"]={"policy":POLICY,"weight":0.,"p_up":sum(v[a]*w for a,w in policy["weights"].items()),"status":policy["status"]}
    report["adaptive_fusion"]=policy
    return report

def validate(row,policy):
    entry=row["adaptive_fusion"];w=policy["weights"];v=probabilities(row)
    if (policy["policy"]!=POLICY or entry["policy"]!=POLICY or entry["weight"]!=0.
        or policy["primary_weight"]!=0. or not w or not set(w).issubset(v)
        or any(not math.isfinite(x) or x<0 for x in w.values())
        or not math.isclose(sum(w.values()),1.,abs_tol=1e-9)
        or entry["status"]!=policy["status"] or not math.isclose(entry["p_up"],sum(v[a]*x for a,x in w.items()),abs_tol=1e-12)):
        raise ValueError("Invalid adaptive fusion provenance")
    if policy["action"]=="primary_fallback":
        if w!={"primary":1.}:raise ValueError("Invalid fusion fallback")
    elif policy["action"]!="learned_mixture" or policy["status"]!="shadow_validation_passed":
        raise ValueError("Unrecognized fusion action")
    elif (w.get("primary",0)<.5-1e-9 or policy.get("validation_protocol")!="prequential_actual_settlement_clock"
          or policy.get("validation_cohorts",0)<MIN_EVAL or policy.get("development_cohorts",0)<MIN_TRAIN
          or not {"primary","expert:neutral"}.issubset(policy.get("validation") or {})
          or not all(s.get("ci95") is not None and s["ci95"][1]<-.001 for s in policy["validation"].values())):
        raise ValueError("Missing fusion gate evidence")
    return entry["p_up"]
