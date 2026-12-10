"""Real predictive signal research: separate common and asset-specific dynamics.

Fixed model library, purged training, development-only selection, conservative
promotion gate. No final holdout outcome enters parameter or policy selection.
Historical adjusted bars are exploratory, not point-in-time proof.
"""
import math
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge,LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.pipeline import make_pipeline
from threadpoolctl import threadpool_limits
from .prediction import paired_block_ci,clipped,evaluate
from .stacking import date_weights,weighted_loss

SCHEMA=1
MIN_TRAIN=180
MIN_EARLY=40
MIN_GATE=30
# Explicit origin-observable price features; no event, target, label or price
# levels. World-state structural features are consumed through their contract.
LOCAL=("ret1","ret2","ret3","ret5","ret10","ret20","ret40","ret60","vol20","vol5","vol_ratio",
       "shock1","shock3","volume_z20","volume_ratio","reversal3_20","volume_pressure3",
       "drawdown20","drawdown60","trend20_60","return_skew20","return_autocorr20",
       "horizon_up_rate60","horizon_return_mean60","horizon_return_std60",
       "relative_ret5","relative_ret20","relative_ret60","momentum_rank","volatility_rank",
       "relative_volume_rank","overnight_gap","intraday_return","range_pct","close_location")
MARKET=("universe_ret5","universe_vol20","universe_breadth","universe_vol_ratio")
STRUCT=("ws_v3_factor_residual_z","ws_v3_factor_r2","ws_v3_stress_percentile","ws_v3_stress_jump",
        "ws_v3_correlation_concentration","ws_v3_variance_ratio5","ws_v3_peer_relative20",
        "ws_v3_nonoverlap_up_rate","ws_v3_return_ewm_ratio")
MODES=("direct_linear","recent_linear","direct_boost","common_specific")
BLENDS=(.25,.5,.75,1.)

def _columns(frame):
    local=[c for c in (*LOCAL,*STRUCT) if c in frame and frame[c].notna().mean()>=.8 and frame[c].nunique()>1]
    market=[c for c in (*MARKET,*sorted(c for c in frame if c.startswith("ctx_")))
            if c in frame and frame[c].notna().mean()>=.8 and frame[c].nunique()>1]
    return local,market

def _weights(frame,half_life=None):
    w=date_weights(frame)
    if half_life:
        dates=sorted(frame.date.unique());rank={d:i for i,d in enumerate(dates)}
        age=len(dates)-1-frame.date.map(rank).to_numpy()
        w*=np.exp2(-age/half_life)
    return w/w.mean()

def _linear():
    return make_pipeline(SimpleImputer(strategy="median",add_indicator=True),StandardScaler(),
                         LogisticRegression(C=.01,max_iter=600,random_state=42))

def _ridge():
    return make_pipeline(SimpleImputer(strategy="median",add_indicator=True),StandardScaler(),Ridge(alpha=100.))

def _x(frame,cols):
    return frame.reindex(columns=cols).replace([np.inf,-np.inf],np.nan)

def _fit_candidates(train,local,market):
    cols=list(dict.fromkeys(local+market))
    y=train.target.astype(int)
    out={}
    for name,half in (("direct_linear",None),("recent_linear",252)):
        m=_linear().fit(_x(train,cols),y,logisticregression__sample_weight=_weights(train,half))
        out[name]={"model":m,"cols":cols}
    m=HistGradientBoostingClassifier(max_iter=70,max_leaf_nodes=7,max_depth=3,min_samples_leaf=60,
        learning_rate=.04,l2_regularization=10.,early_stopping=False,random_state=42)
    m.fit(_x(train,cols),y,sample_weight=_weights(train))
    out["direct_boost"]={"model":m,"cols":cols}
    # Date-level common component and asset residual. Date weights prevent
    # many correlated stocks from masquerading as independent market labels.
    if market and local:
        f=train.copy()
        f["scaled_return"]=np.clip(f.future_return.to_numpy(float)/np.maximum(f.vol20.to_numpy(float)*np.sqrt(3),.005),-8,8)
        common=f.groupby("date").scaled_return.transform("mean")
        # Common features are contemporaneous market context, aggregated
        # only across the origin cohort. No future returns appear in inputs.
        g=f.groupby("date",sort=True)[market].mean()
        cy=f.groupby("date",sort=True).scaled_return.mean()
        cm=_ridge().fit(g,cy,ridge__sample_weight=np.ones(len(g)))
        sm=_ridge().fit(_x(f,local),f.scaled_return-common,ridge__sample_weight=_weights(f))
        out["common_specific"]={"common":cm,"specific":sm,"market":market,"local":local}
    return out

def _raw(candidate,name,frame):
    if name!="common_specific":
        return candidate["model"].predict_proba(_x(frame,candidate["cols"]))[:,1]
    # Market columns are date-constant by construction in the engine.
    # Rowwise evaluation makes saved inference and subset scoring identical.
    a=candidate["common"].predict(_x(frame,candidate["market"]))
    b=candidate["specific"].predict(_x(frame,candidate["local"]))
    return a+b

def _calibrate(candidate,name,train,early):
    # Common-specific return scale is converted into direction probabilities
    # on a chronological disjoint calibration block.
    raw=_raw(candidate,name,early)
    if name=="common_specific":
        m=LogisticRegression(C=.1,max_iter=500,random_state=42).fit(raw.reshape(-1,1),early.target,
                sample_weight=_weights(early))
        if m.coef_[0,0]<=0:return None
        candidate={**candidate,"calibrator":m}
    return candidate

def _prob(candidate,name,frame):
    raw=_raw(candidate,name,frame)
    if name=="common_specific":
        raw=candidate["calibrator"].predict_proba(raw.reshape(-1,1))[:,1]
    return clipped(raw)

def _available(candidate,rows):
    cols=candidate.get('cols',candidate.get('local',[])+candidate.get('market',[]))
    if not cols or not set(cols).issubset(rows):return np.zeros(len(rows),bool)
    return _x(rows,cols).notna().mean(axis=1).to_numpy()>=.8

def _blend(q,ref,w):
    return clipped((1-w)*np.asarray(ref,float)+w*np.asarray(q,float))

def _validate_rows(train,early,late):
    for f in (train,early,late):
        if f.duplicated(["symbol","date"]).any():raise ValueError("Duplicate signal keys")
        if not f.target.isin([0,1]).all() or not (f.label_end>f.date).all():
            raise ValueError("Invalid signal label contract")
    if not train.empty and not early.empty and not (train.label_end<early.date.min()).all():
        raise ValueError("Signal training overlaps calibration")
    if not early.empty and not late.empty and not (early.label_end<late.date.min()).all():
        raise ValueError("Signal calibration overlaps gate")

def fit(train,early,late,early_ref,late_ref,late_baselines,horizon=3):
    state={"schema":SCHEMA,"policy":"incumbent","reason":"insufficient_development_history","blend":0.,"audit":{}}
    if horizon!=3:return state
    _validate_rows(train,early,late)
    if any(f.target.nunique()!=2 for f in (train,early,late)) or any(f.date.nunique()<n for f,n in
        ((train,MIN_TRAIN),(early,MIN_EARLY),(late,MIN_GATE))):return state
    local,market=_columns(train)
    if len(local)<3:state["reason"]="insufficient_origin_features";return state
    with threadpool_limits(limits=1):
        candidates=_fit_candidates(train,local,market)
        scores={}
        early_w=date_weights(early)
        # The early block is split again for the learned return-to-direction
        # mapping. The second portion selects candidate/blend, not its fit.
        dates=sorted(early.date.unique());boundary=dates[len(dates)//2]
        cal=early[(early.date<boundary)&(early.label_end<boundary)]
        select=early[early.date>=boundary]
        ids=np.flatnonzero(early.date.to_numpy()>=boundary)
        y=select.target.to_numpy();w=date_weights(select);ref=np.asarray(early_ref)[ids]
        if cal.target.nunique()!=2 or select.target.nunique()!=2:return state
        for name in list(candidates):
            cand=_calibrate(candidates[name],name,train,cal)
            if cand is None:del candidates[name];continue
            candidates[name]=cand
            q=_prob(cand,name,select)
            for blend in BLENDS:
                p=_blend(q,ref,np.where(_available(cand,select),blend,0.))
                brier=float(np.sum(w*(p-y)**2))
                ll=weighted_loss(y,p,w)
                scores[(name,blend)]=(brier,ll)
        if not scores:state["reason"]="no_candidate";return state
        selected=min(scores,key=lambda k:(scores[k][0]+.1*scores[k][1]+.0002*k[1],k))
        name,blend=selected
        q=_prob(candidates[name],name,late)
    p=_blend(q,late_ref,np.where(_available(candidates[name],late),blend,0.))
    refs={"incumbent":np.asarray(late_ref,float),"neutral":np.full(len(late),.5)}
    refs.update({k:np.asarray(v,float) for k,v in late_baselines.items() if k!="neutral"})
    y=late.target.to_numpy();w=date_weights(late)
    intervals={k:paired_block_ci(late,p,v,3,alpha=.05/len(refs)) for k,v in refs.items()}
    ll=weighted_loss(y,p,w)
    logrefs={k:weighted_loss(y,v,w) for k,v in refs.items()}
    # No tuning on late block: one candidate, one gate, all baselines.
    passed=all(v["ci95"] is not None and v["ci95"][1]<-.0005 for v in intervals.values()) and all(ll<v for v in logrefs.values())
    state.update(reason="development_gate_passed" if passed else "development_gate_failed",
        selected=name,selected_blend=blend,model=candidates[name],audit={
        "train_label_end":train.label_end.max().date().isoformat(),
        "selection_start":pd.Timestamp(boundary).date().isoformat(),
        "selection_label_end":early.label_end.max().date().isoformat(),
        "gate_start":late.date.min().date().isoformat(),"gate_label_end":late.label_end.max().date().isoformat(),
        "candidate_scores":{f"{k[0]}:{k[1]}":{"brier":v[0],"log_loss":v[1]} for k,v in scores.items()},
        "gate_paired_brier":intervals,"gate_log_loss":ll,"gate_reference_log_loss":logrefs,
        "passed":bool(passed)})
    if passed:state.update(policy="learned_signal",blend=blend)
    return state

def manifest(state):
    if state is None:return None
    return {k:v for k,v in state.items() if k!="model"}

def apply(state,rows,incumbent):
    ref=clipped(incumbent)
    if state is None:return ref,[None]*len(rows)
    if state["schema"]!=SCHEMA:raise ValueError("Unknown signal schema")
    if state["policy"] not in ("incumbent","learned_signal"):raise ValueError("Unknown signal policy")
    if state["policy"]=="learned_signal" and (not state["audit"].get("passed") or state["blend"] not in BLENDS):
        raise ValueError("Ungated signal policy")
    q=ref.copy();available=np.zeros(len(rows),bool)
    if "model" in state:
        model=state["model"]
        available=_available(model,rows)
        if available.any():
            with threadpool_limits(limits=1):q[available]=_prob(model,state["selected"],rows.loc[available])
    weight=np.where(available,state["blend"],0.)
    p=_blend(q,ref,weight)
    detail=[{"schema":SCHEMA,"policy":state["policy"],"reason":state["reason"],"incumbent_p":float(r),
            "candidate_p":float(v) if a else None,"effective_weight":float(w),"available":bool(a)}
            for r,v,w,a in zip(ref,q,weight,available)]
    return p,detail

def validate(row,state):
    d=row["predictive_signal"]
    if d["schema"]!=SCHEMA or d["policy"]!=state["policy"] or d["reason"]!=state["reason"]:
        raise ValueError("Invalid signal provenance")
    if d["available"]!=(d["candidate_p"] is not None):raise ValueError("Invalid signal availability")
    r=d["incumbent_p"];q=d["candidate_p"] if d["available"] else r
    if not all(math.isfinite(v) and 0<=v<=1 for v in (r,q)):raise ValueError("Invalid signal probability")
    w=state["blend"] if d["available"] else 0.
    if state["policy"]=="learned_signal" and (not state["audit"].get("passed") or state["blend"] not in BLENDS):raise ValueError("Ungated signal")
    if state["policy"]=="incumbent" and state["blend"]!=0.:raise ValueError("Invalid incumbent weight")
    if d["effective_weight"]!=w or not math.isclose(float(_blend(q,r,w)),row["p_up"],abs_tol=1e-12):
        raise ValueError("Signal contribution mismatch")
    return r
