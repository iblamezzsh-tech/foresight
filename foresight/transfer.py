"""Purged, multi-period transfer validation for three-session direction.

Separate training, model-selection and final-test symbol groups. Fixed
context instruments, no target-universe aggregate and no future outcomes
as features. An exploratory retrospective research engine, not a live signal.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits
from .factor_research import factor_panel, fit_lr, COLS
from .prediction import clipped, evaluate, paired_block_ci
from .evaluation import date_scores
from .stacking import date_weights, weighted_loss
from .sessions import validate_sessions

CONTEXT=("QQQ","SPY","IWM","TLT","HYG","XLE","XLF","XLV")
BASELINES=("neutral","historical","trailing","momentum","regime_prior")
YEARS=(2022,2023,2024,2025)
TEST_YEAR=2026
EXTRA=("stock_shock","residual_shock","residual_reversal","market_shock","volume_reaction")
def panel(prices):
    p=prices.copy()
    p.date=pd.to_datetime(p.date)
    validate_sessions(p)
    if not set(CONTEXT).issubset(p.symbol.unique()):
        raise ValueError("Incomplete context universe")
    f=factor_panel(p.loc[~p.symbol.isin(CONTEXT[1:])])
    for sym in CONTEXT[1:]:
        g=p.loc[p.symbol==sym].sort_values("date").copy()
        cols=[]
        for lag in (1,5,20):
            c=f"context_{sym}_{lag}"
            g[c]=g.close.pct_change(lag,fill_method=None)
            cols.append(c)
        f=f.merge(g[["date"]+cols],on="date",how="left",validate="many_to_one")
    f["stock_shock"]=f.s_ret1/f.s_vol20.replace(0,np.nan)
    f["residual_shock"]=f.resid1/f.resid_vol20.replace(0,np.nan)
    f["residual_reversal"]=f.resid3/(f.resid_vol20.replace(0,np.nan)*np.sqrt(3))
    f["market_shock"]=f.m_ret1/f.m_vol20.replace(0,np.nan)
    f["volume_reaction"]=f.residual_shock*f.volume_z20
    f["regime"]=np.select([f.m_vol_ratio>1.3,f.m_ret20>.03,f.m_ret20<-.03],
                          ["volatile","up","down"],default="range")
    cols=COLS+list(EXTRA)+[c for c in f if c.startswith("context_")]
    return f.replace([np.inf,-np.inf],np.nan),cols

def validate_groups(train,dev,test):
    sets=[set(x) for x in (train,dev,test)]
    if any(not s for s in sets) or any(sets[i]&sets[j] for i,j in ((0,1),(0,2),(1,2))):
        raise ValueError("Training, development and test symbols must be disjoint")

def eligible(frame):
    return frame.dropna(subset=["target","label_end","beta60","resid_vol20","m_vol20"])

def fold(frame,train_symbols,eval_symbols,year):
    start=pd.Timestamp(year=year,month=1,day=1)
    end=pd.Timestamp(year=year+1,month=1,day=1)
    train=frame.loc[frame.symbol.isin(train_symbols)&(frame.date<start)&(frame.label_end<start)]
    test=frame.loc[frame.symbol.isin(eval_symbols)&(frame.date>=start)&(frame.label_end<end)]
    for g,n in ((train,250),(test,120)):
        if g.date.nunique()<n or g.target.nunique()!=2:
            raise ValueError(f"Insufficient fold data: {year}")
    if set(test.symbol)!=set(eval_symbols): raise ValueError("Incomplete evaluation universe")
    return train,test

def fit(train,cols):
    # A training-only filter removes entirely missing and constant features.
    # Some sklearn binning versions fail on empty columns. Never use eval data.
    cols=[c for c in cols if train[c].notna().sum()>=30 and train[c].nunique(dropna=True)>1]
    if not cols: raise ValueError("No supported variable training features")
    w=date_weights(train)
    prior=float(np.sum(w*train.target.to_numpy()))
    # Pool regimes with a strong prior of 100 equivalent dates.
    daily=train.groupby(["date","regime"],as_index=False).target.mean()
    regime={k:float((g.target.sum()+100*prior)/(len(g)+100)) for k,g in daily.groupby("regime")}
    recent=train.loc[train.date>=train.date.max()-pd.Timedelta(days=730)]
    if recent.date.nunique()<200 or recent.target.nunique()!=2:recent=train
    tree=HistGradientBoostingClassifier(max_iter=70,max_leaf_nodes=7,
        min_samples_leaf=100,l2_regularization=12,early_stopping=False,random_state=42)
    tree.fit(train[cols],train.target.astype(int),sample_weight=w*len(train))
    return {"prior":prior,"regime":regime,"cols":cols,
            "momentum":fit_lr(train,["s_ret5","s_ret20","s_vol20"],"target",.03),
            "linear":fit_lr(train,cols,"target",.01),
            "recent":fit_lr(recent,cols,"target",.005),"tree":tree}

def predict(state,frame):
    prior=state["prior"]
    p={"neutral":np.full(len(frame),.5),"historical":np.full(len(frame),prior),
       "trailing":clipped(.5*frame.trailing_frequency.fillna(prior).to_numpy()+.5*prior),
       "regime_prior":clipped(frame.regime.map(state["regime"]).fillna(prior).to_numpy()),
       "momentum":clipped(state["momentum"].predict_proba(frame[["s_ret5","s_ret20","s_vol20"]])[:,1])}
    for name in ("linear","recent","tree"):
        p[name]=clipped(state[name].predict_proba(frame[state["cols"]])[:,1])
    p["ensemble"]=(p["linear"]+p["recent"]+p["tree"])/3
    for name in ("linear","recent","tree","ensemble"):
        p[name+"_shrink"]=.25*p[name]+.75*p["regime_prior"]
    return p

def choose(folds):
    """Select on transfer-development folds, not training-symbol validation.

    Optimize mean loss with a downside penalty. A complex policy must beat
    the fixed best baseline in at least 3/4 periods, by a meaningful margin.
    """
    if len(folds)!=4:raise ValueError("Require four development folds")
    names=tuple(folds[0])
    if any(set(f)!=set(names) for f in folds):raise ValueError("Incompatible folds")
    a={n:np.array([f[n] for f in folds],dtype=float) for n in names}
    if not all(np.isfinite(v).all() for v in a.values()):raise ValueError("Nonfinite scores")
    baseline=min(BASELINES,key=lambda n:(a[n].mean()+.25*a[n].std(),n))
    scores={n:float(a[n].mean()+.25*a[n].std()) for n in names}
    accepted=[n for n in names if n not in BASELINES and
              np.sum(a[n]<a[baseline])>=3 and (a[baseline]-a[n]).mean()>=.001 and
              (a[n]-a[baseline]).max()<=.005]
    selected=min([baseline]+accepted,key=lambda n:(scores[n]+(.0005 if n in accepted else 0),n))
    return selected,{"reference":baseline,"accepted":accepted,"robust_scores":scores,
                     "fold_log_loss":{n:v.tolist() for n,v in a.items()}}

def score(frame,p):
    return {**evaluate(frame.target,p),**date_scores(frame,p)}

def experiment(frame,cols,train_symbols,dev_symbols,test_symbols):
    validate_groups(train_symbols,dev_symbols,test_symbols)
    data=eligible(frame)
    folds=[]; details=[]
    with threadpool_limits(limits=1):
        for year in YEARS:
            train,dev=fold(data,train_symbols,dev_symbols,year)
            state=fit(train,cols)
            pred=predict(state,dev)
            scores={n:weighted_loss(dev.target.to_numpy(),p,date_weights(dev)) for n,p in pred.items()}
            folds.append(scores)
            details.append({"year":year,"train_rows":len(train),"eval_rows":len(dev),
                            "train_label_end":train.label_end.max().date().isoformat(),
                            "eval_start":dev.date.min().date().isoformat()})
        selected,selection=choose(folds)
        train,test=fold(data,train_symbols,test_symbols,TEST_YEAR)
        state=fit(train,cols)
        p=predict(state,test)
        final=p[selected]
        metrics={n:score(test,v) for n,v in p.items()}
        comparisons={n:paired_block_ci(test,final,p[n],3,replicates=2000,alpha=.05/len(BASELINES))
                     for n in BASELINES}
        # A baseline is a fallback, never evidence of new predictive skill.
        gate=selected not in BASELINES and all(
            v["ci95"] is not None and v["ci95"][1]<0 and
            metrics[selected]["date_log_loss"]<metrics[n]["date_log_loss"]
            for n,v in comparisons.items())
        by_regime={}
        for n,idx in test.groupby("regime").indices.items():
            g=test.iloc[idx]
            by_regime[n]={"rows":len(g),"dates":int(g.date.nunique()),
                          "model":score(g,final[idx]),
                          "reference":score(g,p[selection["reference"]][idx])}
        by_symbol={}
        for n,idx in test.groupby("symbol").indices.items():
            g=test.iloc[idx]
            by_symbol[n]={"model":score(g,final[idx]),"reference":score(g,p[selection["reference"]][idx])}
        return {"selected":selected,"selection":selection,"folds":details,"metrics":metrics,
                "test_rows":len(test),"test_dates":int(test.date.nunique()),
                "test_symbols":sorted(test.symbol.unique()),"test_start":test.date.min().date().isoformat(),
                "test_label_end":test.label_end.max().date().isoformat(),"features":cols,
                "by_regime":by_regime,"by_symbol":by_symbol,"paired_brier":comparisons,
                "statistical_gate":bool(gate),"status":"research_only"}
