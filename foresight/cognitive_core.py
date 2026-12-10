"""Unified, development-gated multi-domain probability model.

Frozen base estimators + a learned, availability-aware convex meta-learner.
Two prespecified policies are fit on early calibration and judged on later,
purged calibration. The holdout is never used to select weights or enable a
policy. An active policy actually changes the primary research probability.
"""
import math
import numpy as np
import pandas as pd
from .prediction import paired_block_ci,clipped
from .stacking import date_weights,weighted_loss

SCHEMA=1
# Price-derived experts and receipt-clocked information only. Legacy event
# archives and headline journals stay diagnostic, not primary inputs.
ELIGIBLE=("neural_world","factor","deep","transfer","information_v2")
MIN_FIT_DATES=40
MIN_GATE_DATES=30
MIN_REGIME_DATES=30
MIN_PRIMARY=.20
REGIMES=("normal","high_vol","low_vol","risk_on","risk_off","neutral")

def matrix(rows,primary,pred):
    if rows.duplicated(["symbol","date"]).any():raise ValueError("Duplicate cognitive keys")
    primary=np.asarray(primary,dtype=float)
    if primary.shape!=(len(rows),) or not np.isfinite(primary).all() or ((primary<0)|(primary>1)).any():
        raise ValueError("Invalid cognitive reference")
    x=np.repeat(primary[:,None],1+len(ELIGIBLE),axis=1)
    available=np.zeros_like(x,dtype=bool);available[:,0]=True
    keys=rows[["symbol","date"]].reset_index(drop=True)
    for j,name in enumerate(ELIGIBLE,1):
        if name not in pred:continue
        g=pred[name][["symbol","date","p"]]
        if g.duplicated(["symbol","date"]).any():raise ValueError("Duplicate cognitive expert keys")
        q=keys.merge(g,on=["symbol","date"],how="left",validate="one_to_one",sort=False).p.to_numpy(float)
        valid=~np.isnan(q)
        if not np.isfinite(q[valid]).all() or ((q[valid]<0)|(q[valid]>1)).any():
            raise ValueError("Invalid cognitive expert probability")
        x[valid,j]=q[valid];available[valid,j]=True
    return x,available

def _fit(x,y,w,eligible):
    # Learn convex weights by deterministic exponentiated gradients on
    # regularized log loss. Missing arms carry their mass to the reference.
    ids=np.flatnonzero(eligible);a=x[:,ids]
    v=np.ones(len(ids))/len(ids)
    for _ in range(200):
        effective=(1-MIN_PRIMARY)*v
        effective[0]+=MIN_PRIMARY
        p=clipped(a@effective)
        grad=(1-MIN_PRIMARY)*(a.T@(w*(p-y)/(p*(1-p))))
        grad+=.015*(v-np.eye(1,len(v),0)[0])
        v*=np.exp(np.clip(-.2*grad,-20,20));v/=v.sum()
    out=np.zeros(x.shape[1]);out[ids]=(1-MIN_PRIMARY)*v;out[0]+=MIN_PRIMARY
    return out.tolist()

def _learn(rows,x,available,contextual):
    eligible=np.array([True]+[bool(available[:,j].mean()>=.35 and
        rows.loc[available[:,j],"date"].nunique()>=MIN_FIT_DATES) for j in range(1,x.shape[1])])
    y=rows.target.to_numpy();w=date_weights(rows)
    global_weights=_fit(x,y,w,eligible)
    regimes={}
    if contextual and "regime" in rows:
        for name in sorted(rows.regime.dropna().astype(str).unique()):
            mask=rows.regime.astype(str).eq(name).to_numpy()
            part=rows.loc[mask]
            if part.date.nunique()<MIN_REGIME_DATES or part.target.nunique()!=2:continue
            local=_fit(x[mask],y[mask],date_weights(part),eligible)
            # Partial pooling limits regime-specific overfitting.
            shrink=part.date.nunique()/(part.date.nunique()+60.)
            regimes[name]=(shrink*np.asarray(local)+(1-shrink)*np.asarray(global_weights)).tolist()
    return {"global":global_weights,"regimes":regimes}

def _apply(policy,rows,x,available):
    w=np.tile(np.asarray(policy["global"],float),(len(rows),1))
    if "regime" in rows:
        for name,weights in policy["regimes"].items():
            w[rows.regime.astype(str).eq(name).to_numpy()]=weights
    # Missing data means fallback mass, not optimistic renormalization.
    missing=(w*~available).sum(axis=1)
    w*=available;w[:,0]+=missing
    return clipped(np.sum(x*w,axis=1)),w

def fit(early,late,early_primary,late_primary,early_pred,late_pred,horizon=3):
    if horizon!=3:raise ValueError("Cognitive core currently supports three sessions")
    names=["reference",*ELIGIBLE]
    fallback={"global":[1.]+[0.]*len(ELIGIBLE),"regimes":{}}
    state={"schema":SCHEMA,"arms":names,"policy":"reference","weights":fallback,
           "reason":"insufficient_development_evidence","validation":{}}
    if early.empty or late.empty:return state
    if not early.target.isin([0,1]).all() or not late.target.isin([0,1]).all():raise ValueError("Invalid cognitive labels")
    if not (early.label_end<late.date.min()).all():raise ValueError("Unpurged cognitive validation")
    if early.date.nunique()<MIN_FIT_DATES or late.date.nunique()<MIN_GATE_DATES:return state
    ex,ea=matrix(early,early_primary,early_pred);lx,la=matrix(late,late_primary,late_pred)
    if not ea[:,1:].any():state["reason"]="no_eligible_experts";return state
    references={"reference":lx[:,0],"neutral":np.full(len(late),.5)}
    y=late.target.to_numpy();w=date_weights(late);accepted=[]
    state["development_end"]=early.label_end.max().date().isoformat()
    state["validation_start"]=late.date.min().date().isoformat()
    state["validation_end"]=late.label_end.max().date().isoformat()
    state["reason"]="development_gate_failed"
    for name,contextual in (("global",False),("contextual",True)):
        policy=_learn(early,ex,ea,contextual)
        p,weights=_apply(policy,late,lx,la)
        brier={k:paired_block_ci(late,p,q,horizon,alpha=.05/4) for k,q in references.items()}
        logloss=weighted_loss(y,p,w)
        logrefs={k:weighted_loss(y,q,w) for k,q in references.items()}
        # A real improvement must survive the later block, both scoring
        # rules, multiplicity and obvious context-specific degradation.
        bad_regimes=[]
        if "regime" in late:
            for regime,g in late.assign(delta=(p-y)**2-(lx[:,0]-y)**2).groupby("regime"):
                if g.date.nunique()>=MIN_REGIME_DATES and g.groupby("date").delta.mean().mean()>.02:
                    bad_regimes.append(str(regime))
        passed=(all(v["ci95"] is not None and v["ci95"][1]<-.001 for v in brier.values())
                and all(logloss<r-.0001 for r in logrefs.values()) and not bad_regimes)
        state["validation"][name]={"passed":bool(passed),"paired_brier":brier,
            "log_loss":logloss,"reference_log_loss":logrefs,"bad_regimes":bad_regimes,
            "mean_nonreference_weight":float(weights[:,1:].sum(axis=1).mean()),
            "dates":int(late.date.nunique())}
        if passed:accepted.append((logloss+(.001 if contextual else 0),name,policy))
    if accepted:
        _,name,policy=min(accepted,key=lambda r:(r[0],r[1]))
        state.update(policy=name,weights=policy,reason="development_gate_passed")
    return state

def apply(state,rows,primary,pred):
    if state is None:return clipped(primary),[None]*len(rows)
    if state["schema"]!=SCHEMA or state["arms"]!=["reference",*ELIGIBLE]:raise ValueError("Invalid cognitive state")
    if state["policy"] not in ("reference","global","contextual"):raise ValueError("Unknown cognitive policy")
    if state["policy"]!="reference" and not state["validation"].get(state["policy"],{}).get("passed"):
        raise ValueError("Ungated cognitive policy")
    for w in [state["weights"]["global"],*state["weights"]["regimes"].values()]:
        if len(w)!=len(state["arms"]) or not all(math.isfinite(v) and v>=0 for v in w) or not math.isclose(sum(w),1.,abs_tol=1e-9) or w[0]<MIN_PRIMARY-1e-9:
            raise ValueError("Invalid cognitive weights")
        if state["policy"]=="reference" and w!=[1.]+[0.]*len(ELIGIBLE):raise ValueError("Invalid fallback weights")
    x,a=matrix(rows,primary,pred)
    p,w=_apply(state["weights"],rows,x,a)
    details=[]
    for i in range(len(rows)):
        details.append({"schema":SCHEMA,"policy":state["policy"],"reason":state["reason"],
            "reference_p":float(x[i,0]),"effective_weights":{n:float(v) for n,v in zip(state["arms"],w[i]) if v>0},
            "source_probabilities":{n:float(v) for n,v,m in zip(state["arms"],x[i],a[i]) if m},
            "missing_arms":[n for n,m in zip(state["arms"],a[i]) if not m]})
    return p,details

def validate(row,state):
    """Ledger checks frozen policy and actual sources, including fallback mass."""
    d=row["cognitive_core"]
    if not state or d["schema"]!=SCHEMA:raise ValueError("Missing cognitive model provenance")
    from .expert_catalog import shadow_value
    date=pd.Timestamp(row["as_of"])
    keys=pd.DataFrame({"symbol":[row["symbol"]],"date":[date],"regime":[row["regime"]]})
    pred={}
    for name in ELIGIBLE:
        q=shadow_value(row,name)
        if q is not None:pred[name]=keys[["symbol","date"]].assign(p=q)
    p,details=apply(state,keys,[d["reference_p"]],pred)
    expected=details[0]
    if d!=expected or not math.isclose(float(row["p_up"]),float(p[0]),abs_tol=1e-12):
        raise ValueError("Cognitive probability/provenance mismatch")
    return d["reference_p"]
