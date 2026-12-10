"""Coherent empirical predictive distribution for signed three-session returns.

A classifier determines mass above zero. Conditional magnitude distributions
are estimated solely from matured training returns. All reported functionals
come from the same weighted discrete distribution, not independent regressors.
"""
import numpy as np
from .distribution import scale, distribution_metrics
from .prediction import clipped

GRID=(np.arange(64)+.5)/64

def fit_atoms(train,horizon,mode,recent):
    dates=sorted(train.date.unique())
    sample=train.loc[train.date>=dates[-min(504,len(dates))]] if recent else train
    y=sample.future_return.to_numpy(dtype=float)
    if mode=="scaled":
        y=y/scale(sample,horizon)
    neg=y[y<=0]; pos=y[y>0]
    if min(len(neg),len(pos))<30:
        return None
    return {"negative":np.quantile(neg,GRID).tolist(),
            "positive":np.quantile(pos,GRID).tolist(),
            "mode":mode,"recent":recent,"multiplier":1.}

def atoms(state,frame,p,horizon):
    p=clipped(p)
    n=len(p)
    factor=scale(frame,horizon) if state["mode"]=="scaled" else np.ones(n)
    factor=factor*state["multiplier"]
    values=np.maximum(factor[:,None]*np.array(state["negative"]+state["positive"])[None,:],-1.)
    weights=np.concatenate([np.repeat(((1-p)/64)[:,None],64,axis=1),
                            np.repeat((p/64)[:,None],64,axis=1)],axis=1)
    return values,weights

def summarize(values,weights):
    cdf=np.cumsum(weights,axis=1)
    q=np.column_stack([values[np.arange(len(values)),np.argmax(cdf>=prob,axis=1)]
                       for prob in (.05,.5,.95)])
    return {"q":q,"mean":np.sum(values*weights,axis=1),
            "p_up":np.sum(weights*(values>0),axis=1),
            "p_loss_3pct":np.sum(weights*(values<=-.03),axis=1),
            "p_gain_3pct":np.sum(weights*(values>=.03),axis=1)}

def crps(y,values,weights):
    # Sorted weighted atoms: E|X-y| - 0.5 E|X-X'|.
    c=np.cumsum(weights,axis=1)
    half_pair=np.sum(weights*values*(2*c-weights-1),axis=1)
    return np.sum(weights*np.abs(values-np.asarray(y)[:,None]),axis=1)-half_pair

def date_mean(frame,x):
    import pandas as pd
    return float(pd.Series(x).groupby(frame.date.to_numpy()).mean().mean())

def fit_unified(train,early,late,p_early,p_late,horizon):
    candidates=[]
    for mode in ("static","scaled"):
        for recent in (False,True):
            state=fit_atoms(train,horizon,mode,recent)
            if state is None: continue
            v,w=atoms(state,early,p_early,horizon)
            loss=date_mean(early,crps(early.future_return,v,w))
            candidates.append((loss+.0001*recent,state))
    if not candidates:
        raise ValueError("Insufficient signed return samples")
    state=min(candidates,key=lambda pair:pair[0])[1]
    scores={}
    for mult in (.8,1.,1.25,1.5):
        state["multiplier"]=mult
        v,w=atoms(state,late,p_late,horizon)
        scores[mult]=date_mean(late,crps(late.future_return,v,w))
    state["multiplier"]=min(scores,key=lambda m:(scores[m]+.0001*abs(m-1),m))
    return state,{"early_candidates":[{"mode":x["mode"],"recent":x["recent"],"score":float(s)} for s,x in candidates],
                  "late_scale_scores":scores}

def forecast(state,frame,p,horizon):
    v,w=atoms(state,frame,p,horizon)
    return summarize(v,w)

def score(state,frame,p,horizon):
    v,w=atoms(state,frame,p,horizon)
    s=summarize(v,w)
    return {**distribution_metrics(frame.future_return,s["q"],s["mean"]),
            "crps":date_mean(frame,crps(frame.future_return,v,w))}
