"""Pre-registered observational scenario study; never a causal identification claim.

Uses lagged controls, an ordered purged split, overlap trimming and date-block
uncertainty. The estimand is a model-adjusted contrast on the retained sample.
Historical adjusted bars may be revised; this is retrospective research only.
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

CONTROLS=("ret5","ret20","vol20")
EXPOSURES=(("positive_daily_return","ret1",0.),("high_relative_volume","volume_ratio",1.))
MIN_TRAIN=100
MIN_EVAL=40

def _fit(x,y,weights):
    model=make_pipeline(StandardScaler(),LogisticRegression(C=.1,max_iter=1000,random_state=42))
    return model.fit(x,y,logisticregression__sample_weight=weights)

def _weights(frame):
    w=1/frame.groupby("date").date.transform("size").to_numpy(float)
    return w/w.mean()

def _interval(values,horizon):
    n=len(values); block=max(10,2*horizon)
    if n<4*block:return None
    rng=np.random.default_rng(42)
    starts=rng.integers(0,n-block+1,size=(500,int(np.ceil(n/block))))
    ids=(starts[:,:,None]+np.arange(block)).reshape(500,-1)[:,:n]
    # Two fixed hypotheses: Bonferroni 97.5% marginal intervals.
    return np.quantile(values[ids].mean(axis=1),[.0125,.9875]).tolist()

def _balance(x,a,e):
    """IPW standardized mean differences and effective sample size by arm."""
    result={}; ess={}
    for k in (0,1):
        w=np.where(a==k,1/(e if k else 1-e),0.)
        ess[str(k)]=float(w.sum()**2/(w@w))
    for j,c in enumerate(CONTROLS):
        v=x[:,j]
        means=[]; variances=[]
        for k in (0,1):
            w=np.where(a==k,1/(e if k else 1-e),0.);w/=w.sum()
            mu=float(w@v);means.append(mu);variances.append(float(w@((v-mu)**2)))
        pooled=np.sqrt(np.mean(variances))
        result[c]=float((means[1]-means[0])/pooled) if pooled>1e-12 else None
    return result,ess

def study(panel,origin,horizon):
    origin=pd.Timestamp(origin)
    required={"symbol","date","label_end","target",*CONTROLS}
    result={"status":"retrospective_observational_only","origin":origin.date().isoformat(),
            "identification":"not_established","assumptions":["unmeasured_confounding_possible",
            "no_intervention_or_instrument","historical_data_may_be_revised",
            "serial_dependence_and_market_interference_possible"],"studies":{}}
    if not required.issubset(panel):
        result["status"]="missing_input";return result
    f=panel.loc[panel.date<origin].sort_values(["symbol","date"]).copy()
    if f.duplicated(["symbol","date"]).any():raise ValueError("Duplicate scenario study keys")
    # Controls measured strictly before exposure; never use same-day descendants.
    controls=["prior_"+c for c in CONTROLS]
    f[controls]=f.groupby("symbol",sort=False)[list(CONTROLS)].shift(1)
    # Negative-control outcome predates the exposure. An association can
    # reveal residual dependence, but its absence never identifies causality.
    if "ret1" in f:f["placebo_prior_up"]=(f.groupby("symbol",sort=False).ret1.shift(2)>0).astype(float).where(f.groupby("symbol",sort=False).ret1.shift(2).notna())
    f=f.loc[(f.label_end<origin)&(f.label_end>f.date)&f.target.isin([0,1])]
    f=f.replace([np.inf,-np.inf],np.nan).dropna(subset=controls)
    dates=sorted(f.date.unique())[-504:]
    f=f[f.date.isin(dates)]
    for name,col,threshold in EXPOSURES:
        entry={"status":"insufficient_evidence","exposure":col,"threshold":threshold,
               "controls":controls,"estimate":None,"interval97_5":None}
        result["studies"][name]=entry
        if col not in f or len(dates)<MIN_TRAIN+MIN_EVAL:continue
        s=f.dropna(subset=[col]).copy()
        s["a"]=(s[col]>threshold).astype(int)
        boundary=dates[int(.65*len(dates))]
        train=s[(s.date<boundary)&(s.label_end<boundary)]
        valid=s[s.date>=boundary]
        if train.date.nunique()<MIN_TRAIN or valid.date.nunique()<MIN_EVAL:continue
        if train.a.nunique()!=2 or train.target.nunique()!=2 or valid.a.nunique()!=2:continue
        if min(train.a.value_counts())<30:continue
        if any(len(g)<30 or g.target.nunique()!=2 for _,g in train.groupby("a")):continue
        x=train[controls].to_numpy(float)
        prop=_fit(x,train.a,_weights(train))
        models={}
        for a in (0,1):
            part=train[train.a==a]
            models[a]=_fit(part[controls].to_numpy(float),part.target,_weights(part))
        xv=valid[controls].to_numpy(float)
        e=prop.predict_proba(xv)[:,1]
        keep=(e>=.1)&(e<=.9)
        retained=valid.loc[keep].copy()
        entry.update(train_dates=int(train.date.nunique()),evaluation_dates=int(valid.date.nunique()),
                     evaluation_start=pd.Timestamp(boundary).date().isoformat(),
                     train_label_end=train.label_end.max().date().isoformat(),
                     overlap_fraction=float(keep.mean()),retained_rows=int(keep.sum()))
        if keep.mean()<.7 or retained.date.nunique()<MIN_EVAL or retained.a.nunique()!=2 or min(retained.a.value_counts())<20:
            entry["status"]="poor_overlap_or_support";continue
        a=retained.a.to_numpy(float); y=retained.target.to_numpy(float)
        m0=models[0].predict_proba(xv[keep])[:,1]
        m1=models[1].predict_proba(xv[keep])[:,1]
        e=e[keep]
        balance,ess=_balance(xv[keep],a,e)
        entry.update(weighted_control_balance=balance,effective_sample_size=ess)
        if min(ess.values())<20 or any(v is not None and abs(v)>.5 for v in balance.values()):
            entry["status"]="residual_imbalance_or_low_effective_sample";continue
        pseudo=m1-m0+a*(y-m1)/e-(1-a)*(y-m0)/(1-e)
        if "placebo_prior_up" in retained and retained.placebo_prior_up.notna().all():
            z=retained.placebo_prior_up.to_numpy(float)
            # Stabilized IPW contrast on pre-exposure outcome, date blocks.
            q=a*z/e-(1-a)*z/(1-e)
            placebo=pd.Series(q,index=retained.date).groupby(level=0).mean().to_numpy()
            pi=_interval(placebo,horizon)
            entry["negative_control"]={"estimate":float(placebo.mean()),"interval97_5":pi,
                "warning":bool(pi and (pi[0]>0 or pi[1]<0)),
                "scope":"pre_exposure_association_not_causal_identification"}
        # Quantify sensitivity to assumed additive residual confounding on
        # probability scale; illustrative bias bounds, not identified effects.
        naive=float(y[a==1].mean()-y[a==0].mean())
        entry["unadjusted_row_contrast"]=naive
        day=pd.Series(pseudo,index=retained.date).groupby(level=0).mean().to_numpy()
        interval=_interval(day,horizon)
        warning=entry.get("negative_control",{}).get("warning",False)
        entry.update(status="adjusted_association_only",estimate=float(day.mean()),interval97_5=interval,
                     interpretation="negative_control_warning_do_not_use_as_causal_evidence" if warning else "observational_not_identified",
                     outcome="probability_of_positive_future_return",
                     retained_dates=len(day),uncertainty="date_block_bootstrap_fixed_nuisance_models",
                     interval_excludes_zero=bool(interval and (interval[0]>0 or interval[1]<0)),
                     additive_bias_sensitivity={str(b):[float(day.mean()-b),float(day.mean()+b)] for b in (.02,.05,.1)})
    return result
