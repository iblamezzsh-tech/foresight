"""Multimodal signal discovery with purged walk-forward selection.

No holdout selection, no inferred news receipts, no automatic promotion.
Candidate recipes, horizons and scoring rule are fixed before evaluation.
"""
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits
from .prediction import before,clipped,evaluate,paired_block_ci,fingerprint
from .stacking import date_weights,weighted_loss,fit_baselines,baseline_predictions

HORIZONS=(1,3,5,10,20)
GROUPS=("price","context","macro","fundamental","information")
HALF_LIVES=(None,252)
BLENDS=(.25,.5,1.)
MIN_HISTORY=180
MIN_VALID=80
MIN_COVERAGE=.70

def groups(frame,cols):
    from .information_v2 import COLUMNS
    out={g:[] for g in GROUPS}
    for c in dict.fromkeys(cols):
        if c not in frame:continue
        if c.startswith("info_") and c[5:] in COLUMNS:g="information"
        elif c.startswith("macro_") or c.startswith("pit_macro:"):g="macro"
        elif c.startswith(("fund_","filing_")) or c in ("margin","pit_financial_margin"):g="fundamental"
        elif c.startswith(("ctx_","relative_","universe_","ws_v3_factor_","ws_v3_correlation_","ws_v3_peer_")):g="context"
        elif c in ("close","open","high","low","volume","revenue","net_income","news_mean7","news_count7"):continue
        elif c.startswith(("ret","vol","ma_ratio","drawdown","trend","shock","reversal","downside","gap_","intraday","range_","close_location","momentum_rank","horizon_","recent_up","return_","seq_","ws_v2_","ws_v3_","pit_ret","pit_vol")):g="price"
        else:continue
        out[g].append(c)
    return out

def add_information(frame,cols,records,observed_before=None):
    if not records:return frame,list(cols)
    from .information_v2 import panel,COLUMNS
    f=panel(records,frame[["symbol","date"]],observed_before=observed_before)
    names={c:"info_"+c for c in COLUMNS}
    if set(names.values())&set(frame):raise ValueError("Duplicate information columns")
    f=f[["symbol","date",*COLUMNS]].rename(columns=names)
    return frame.merge(f,on=["symbol","date"],how="left",validate="one_to_one",sort=False),list(cols)+list(names.values())

def _recipes(frame,cols):
    g=groups(frame,cols)
    # Sparse information remains explicit; require support, not a fabricated zero.
    g={k:[c for c in v if frame[c].notna().mean()>=.05 and frame[c].nunique()>1] for k,v in g.items()}
    sets={"price":("price",),"price_context":("price","context"),
          "price_macro":("price","macro"),"price_fundamental":("price","fundamental"),
          "price_information":("price","information"),"joint":GROUPS}
    out={}
    for name,gs in sets.items():
        if name!="joint" and any(not g[k] for k in gs):continue
        cs=list(dict.fromkeys(c for k in gs for c in g[k]))
        if len(cs)<3:continue
        for half in HALF_LIVES:
            out[name+":"+str(half)]={"features":cs,"groups":[k for k in gs if g[k]],"half_life":half}
    return out

def _x(f,cols):
    return f[cols].replace([np.inf,-np.inf],np.nan)

def _fit(f,spec):
    cs=[c for c in spec["features"] if f[c].notna().any() and f[c].nunique()>1]
    if len(cs)<3 or f.target.nunique()!=2:return None
    w=date_weights(f)
    if spec["half_life"]:
        dates=pd.DatetimeIndex(sorted(f.date.unique()))
        ages=len(dates)-1-dates.get_indexer(f.date)
        w*=np.exp2(-ages/spec["half_life"])
    model=make_pipeline(SimpleImputer(strategy="median",add_indicator=True,keep_empty_features=True),
                        StandardScaler(),LogisticRegression(C=.015,max_iter=600,random_state=42))
    with threadpool_limits(limits=1):
        model.fit(_x(f,cs),f.target.astype(int),logisticregression__sample_weight=w/w.mean())
    return {**spec,"features":cs,"model":model}

def _raw(model,f,reference):
    r=np.asarray(reference,float)
    if model is None or not set(model["features"]).issubset(f):return r.copy(),np.zeros(len(f),bool)
    x=_x(f,model["features"])
    good=x.notna().mean(axis=1).to_numpy()>=MIN_COVERAGE
    # For multimodal models require actual input in every participating
    # non-price modality on each row, rather than treating absence as news.
    for group,cs in groups(f,model["features"]).items():
        if group!="price" and group in model["groups"]:
            good &= x[cs].notna().any(axis=1).to_numpy() if cs else False
    p=r.copy()
    if good.any():
        with threadpool_limits(limits=1):p[good]=model["model"].predict_proba(x.loc[good])[:,1]
    return clipped(p),good

def _loss(f,p):
    w=date_weights(f);y=f.target.to_numpy()
    return {"brier":float(np.sum(w*(p-y)**2)),"log_loss":weighted_loss(y,p,w)}

def _calibration(q,y,w):
    # Fit a shrunken logit offset/slope on an earlier block only. Never
    # reinterpret inverse rankings as a discovered signal.
    z=np.log(clipped(q)/(1-clipped(q)))
    model=LogisticRegression(C=.05,max_iter=400,random_state=42)
    model.fit(z[:,None],y,sample_weight=w/w.mean())
    return (float(model.intercept_[0]),float(np.clip(model.coef_[0,0],0.,1.5)))

def _adjust(q,cal):
    z=np.log(clipped(q)/(1-clipped(q)))
    return clipped(1/(1+np.exp(-np.clip(cal[0]+cal[1]*z,-30,30))))

def _validate(f):
    if f.duplicated(["symbol","date"]).any() or not f.target.isin([0,1]).all() or not (f.label_end>f.date).all():
        raise ValueError("Invalid discovery training keys/labels")

def fit(train,early,late,cols,horizon,early_reference=None,late_reference=None):
    state={"schema":1,"horizon":horizon,"policy":"reference","reason":"insufficient_development","blend":0.,"audit":{}}
    if horizon not in HORIZONS:return state
    for f in (train,early,late):_validate(f)
    if min(len(train),len(early),len(late))==0:return state
    if not (train.label_end<early.date.min()).all() or not (early.label_end<late.date.min()).all():
        raise ValueError("Unpurged discovery partitions")
    if train.date.nunique()<MIN_HISTORY or early.date.nunique()<60 or late.date.nunique()<max(MIN_VALID,8*horizon):
        return state
    if any(f.target.nunique()!=2 for f in (train,early,late)):return state
    bas=fit_baselines(train)
    er=baseline_predictions(bas,early);lr=baseline_predictions(bas,late)
    ref_e=er["historical"] if early_reference is None else np.asarray(early_reference,float)
    ref_l=lr["historical"] if late_reference is None else np.asarray(late_reference,float)
    dates=pd.DatetimeIndex(sorted(train.date.unique()))
    # Feature availability and recipe definitions are frozen on the earliest
    # fitting slice; later folds only score and refit the same recipes.
    initial=before(train,dates[int(.50*len(dates))])
    recipes=_recipes(initial,cols)
    folds=[]
    for a,b in ((.50,.67),(.67,.83),(.83,1.)):
        start=dates[int(a*len(dates))]
        stop=dates[int(b*len(dates))] if b<1 else early.date.min()
        tr=before(train,start)
        va=train[(train.date>=start)&(train.label_end<stop)]
        if va.date.nunique()<20 or tr.target.nunique()!=2:continue
        folds.append((tr,va))
    scores={}
    for name,spec in recipes.items():
        metrics=[];coverage=[]
        for tr,va in folds:
            m=_fit(tr,spec)
            prior=float(np.sum(date_weights(tr)*tr.target.to_numpy()))
            ref=np.full(len(va),prior)
            p,good=_raw(m,va,ref)
            metrics.append(_loss(va,p));coverage.append(float(good.mean()))
        if len(metrics)!=3:continue
        scores[name]={"brier":float(np.mean([x["brier"] for x in metrics])),
                      "log_loss":float(np.mean([x["log_loss"] for x in metrics])),
                      "coverage":float(np.mean(coverage))}
    eligible=[k for k,v in scores.items() if v["coverage"]>=.20]
    state["audit"]["walkforward"]=scores
    if not eligible:state["reason"]="no_supported_recipe";return state
    # Only one candidate reaches later calibration, selected by the three
    # chronological development folds; holdout cannot pick a recipe.
    name=min(eligible,key=lambda k:(scores[k]["brier"]+.1*scores[k]["log_loss"],k))
    model=_fit(train,recipes[name])
    if model is None:return state
    d=pd.DatetimeIndex(sorted(early.date.unique()));cut=d[len(d)//2]
    ca=before(early,cut);se=early[early.date>=cut]
    if ca.target.nunique()!=2 or se.target.nunique()!=2:return state
    q,good=_raw(model,early,ref_e)
    ci=np.flatnonzero(early.date.isin(ca.date.unique()).to_numpy() & (early.label_end<cut).to_numpy() & good)
    si=np.flatnonzero((early.date>=cut).to_numpy())
    if len(ci)<30 or len(np.unique(early.target.to_numpy()[ci]))!=2:return state
    calibration=_calibration(q[ci],early.target.to_numpy()[ci],date_weights(early.iloc[ci]))
    candidates={}
    for mode in ("identity","calibrated"):
        v=q if mode=="identity" else _adjust(q,calibration)
        for blend in BLENDS:
            p=np.where(good,ref_e+blend*(v-ref_e),ref_e)
            metrics=_loss(se,p[si])
            candidates[(mode,blend)]=metrics
    mode,blend=min(candidates,key=lambda k:(candidates[k]["brier"]+.1*candidates[k]["log_loss"],k))
    q,good=_raw(model,late,ref_l)
    if mode=="calibrated":q=_adjust(q,calibration)
    p=np.where(good,ref_l+blend*(q-ref_l),ref_l)
    refs={**lr,"incumbent":ref_l}
    gate={k:paired_block_ci(late,p,v,horizon,alpha=.05/(len(refs)*len(HORIZONS))) for k,v in refs.items()}
    losses=_loss(late,p)
    # Also require no material loss in any sufficiently represented regime.
    bad=[]
    if "regime" in late:
        for key,part in late.assign(delta=(p-late.target.to_numpy())**2-(ref_l-late.target.to_numpy())**2).groupby("regime"):
            if part.date.nunique()>=20 and part.groupby("date").delta.mean().mean()>.005:bad.append(str(key))
    passed=bool(good.mean()>=.20 and not bad and all(v["ci95"] is not None and v["ci95"][1]<-.0005 for v in gate.values())
        and all(losses["log_loss"]<_loss(late,v)["log_loss"] for v in refs.values()))
    state.update(model=model,selected=name,calibration_mode=mode,calibration=calibration,selected_blend=blend,
        policy="learned_signal" if passed else "reference",blend=blend if passed else 0.,
        reason="development_gate_passed" if passed else "development_gate_failed")
    state["audit"].update({"train_label_end":train.label_end.max().date().isoformat(),
        "calibration_end":ca.label_end.max().date().isoformat(),"selection_start":se.date.min().date().isoformat(),
        "gate_start":late.date.min().date().isoformat(),"gate_label_end":late.label_end.max().date().isoformat(),
        "gate":gate,"gate_metrics":losses,"gate_coverage":float(good.mean()),"bad_regimes":bad,"passed":passed,
        "calibration_choices":{f"{k[0]}:{k[1]}":v for k,v in candidates.items()}})
    return state

def manifest(state):
    return {k:v for k,v in state.items() if k!="model"}|({"features":state["model"]["features"],"groups":state["model"]["groups"]} if "model" in state else {})

def apply(state,frame,reference):
    r=clipped(reference)
    if state["schema"]!=1 or state["policy"] not in ("reference","learned_signal"):raise ValueError("Invalid discovery policy")
    if state["policy"]=="learned_signal" and (not state["audit"].get("passed") or state["blend"] not in BLENDS):
        raise ValueError("Ungated signal")
    if state["policy"]=="reference" and state["blend"]!=0.:raise ValueError("Invalid fallback")
    q,good=_raw(state.get("model"),frame,r)
    if state.get("calibration_mode")=="calibrated":q=_adjust(q,state["calibration"])
    q=np.where(good,q,r)
    p=clipped(r+state["blend"]*(q-r))
    return p,q,good

def experiment(frame,cols,horizon,holdout_start,calibration_start):
    a,b=pd.Timestamp(calibration_start),pd.Timestamp(holdout_start)
    if a>=b:raise ValueError("Invalid chronological boundaries")
    f=frame.dropna(subset=["target","label_end","ret60","vol20"])
    tr=before(f,a);dev=f[(f.date>=a)&(f.label_end<b)]
    dates=pd.DatetimeIndex(sorted(dev.date.unique()))
    if len(dates)<200:raise ValueError("Insufficient development dates")
    cut=dates[int(.55*len(dates))]
    early=before(dev,cut);late=dev[dev.date>=cut];test=f[f.date>=b]
    if test.date.nunique()<max(80,8*horizon):raise ValueError("Insufficient holdout dates")
    state=fit(tr,early,late,cols,horizon)
    bas=fit_baselines(tr);refs=baseline_predictions(bas,test)
    p,q,good=apply(state,test,refs["historical"])
    # Report unblended candidate, including fallback rows, and all baselines.
    return {"state":manifest(state),"rows":len(test),"dates":int(test.date.nunique()),
        "keys_sha256":fingerprint(test[["symbol","date","label_end","target"]].reset_index(drop=True)),
        "coverage":float(good.mean()),"final":evaluate(test.target,p),"candidate":evaluate(test.target,q),
        "baselines":{k:evaluate(test.target,v) for k,v in refs.items()},
        "paired_candidate":{k:paired_block_ci(test,q,v,horizon,alpha=.05/(len(refs)*len(HORIZONS))) for k,v in refs.items()},
        "paired_final":{k:paired_block_ci(test,p,v,horizon,alpha=.05/(len(refs)*len(HORIZONS))) for k,v in refs.items()},
        "scope":"historical_exploratory_not_prospective"}

def align(frame,rows):
    extra=[c for c in frame if c.startswith("info_")]
    if not extra:return rows
    return rows.merge(frame[["symbol","date",*extra]],on=["symbol","date"],how="left",validate="one_to_one",sort=False)

def details(state,rows,reference):
    p,q,good=apply(state,rows,reference)
    return p,[{"schema":1,"policy":state["policy"],"reason":state["reason"],
        "incumbent_p":float(r),"candidate_p":float(v) if a else None,
        "effective_weight":float(state["blend"]) if a else 0.,"available":bool(a)}
        for r,v,a in zip(clipped(reference),q,good)]

def validate(row,state):
    import math
    d=row["signal_discovery"]
    if d["schema"]!=1 or d["policy"]!=state["policy"] or d["reason"]!=state["reason"]:
        raise ValueError("Invalid discovery provenance")
    if state["policy"]=="learned_signal" and (not state["audit"].get("passed") or state["blend"] not in BLENDS):
        raise ValueError("Ungated discovery")
    if state["policy"] not in ("reference","learned_signal") or (state["policy"]=="reference" and state["blend"]!=0.):
        raise ValueError("Invalid discovery policy")
    r=d["incumbent_p"];q=d["candidate_p"]
    if d["available"]!=(q is not None):raise ValueError("Invalid candidate availability")
    if not math.isfinite(r) or not 0<=r<=1 or (q is not None and (not math.isfinite(q) or not 0<=q<=1)):
        raise ValueError("Invalid candidate probability")
    w=state["blend"] if q is not None else 0.
    if d["effective_weight"]!=w or not math.isclose(float(clipped(r+w*((q if q is not None else r)-r))),row["p_up"],abs_tol=1e-12):
        raise ValueError("Discovery contribution mismatch")
    return r
