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
    tail=np.array([state.get("negative_multiplier",1.)]*64+[state.get("positive_multiplier",1.)]*64)
    values=np.maximum(factor[:,None]*np.array(state["negative"]+state["positive"])[None,:]*tail[None,:],-1.)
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
    # Calibrate both signed magnitudes without altering direction mass. A
    # finite grid chooses on development only; coverage and proper scoring
    # are checked together rather than rewarding gratuitously wide intervals.
    grid=(.55,.7,.85,1.,1.2,1.45,1.75,2.)
    scores={};diagnostics={}
    y=late.future_return.to_numpy(float)
    for neg in grid:
        for pos in grid:
            state.update(negative_multiplier=neg,positive_multiplier=pos)
            v,w=atoms(state,late,p_late,horizon)
            q=summarize(v,w)["q"]
            loss=date_mean(late,crps(y,v,w))
            lower=date_mean(late,y<q[:,0]);upper=date_mean(late,y>q[:,2])
            key=f"{neg}:{pos}"
            scores[key]=loss
            diagnostics[key]={"lower_miss":lower,"upper_miss":upper,"coverage90":1-lower-upper,
                              "interval_width":date_mean(late,q[:,2]-q[:,0])}
    best=min(scores.values())
    # Among near-optimal proper scores, prefer the nominal tail balance.
    # A hard cap prevents sacrificing sharpness purely for coverage.
    acceptable=[k for k,v in scores.items() if v<=best*1.03+1e-6]
    chosen=min(acceptable,key=lambda k:(abs(diagnostics[k]["lower_miss"]-.05)+abs(diagnostics[k]["upper_miss"]-.05),scores[k],k))
    neg,pos=map(float,chosen.split(":"))
    state.update(negative_multiplier=neg,positive_multiplier=pos)
    state["calibration_coverage90"]=diagnostics[chosen]["coverage90"]
    # Unscaled signed atoms are a real candidate, not only a test reference.
    # Keep simpler raw magnitude estimates when the tuned distribution loses
    # on the same development rows. Direction probabilities stay unchanged.
    def risk(s):
        v,w=atoms(s,late,p_late,horizon);q=summarize(v,w)["q"]
        lower=date_mean(late,y<q[:,0]);upper=date_mean(late,y>q[:,2])
        interval=q[:,2]-q[:,0]+20*np.maximum(q[:,0]-y,0)+20*np.maximum(y-q[:,2],0)
        return {"crps":date_mean(late,crps(y,v,w)),"coverage90":1-lower-upper,
                "interval_score":date_mean(late,interval)}
    tuned=risk(state); reference=fit_atoms(train,horizon,"scaled",False)
    static=fit_atoms(train,horizon,"static",False)
    alternatives=[(name,s,risk(s)) for name,s in (("scaled_reference",reference),("static_reference",static)) if s is not None]
    acceptable=[(name,s,m) for name,s,m in alternatives if m["crps"]<=tuned["crps"] and m["interval_score"]<=tuned["interval_score"] and abs(m["coverage90"]-.9)<=abs(tuned["coverage90"]-.9)]
    selected="tuned"
    if acceptable:
        selected,state,stats=min(acceptable,key=lambda x:(x[2]["crps"],x[2]["interval_score"],x[0]))
        state.update(negative_multiplier=1.,positive_multiplier=1.,calibration_coverage90=stats["coverage90"])
    return state,{"early_candidates":[{"mode":x["mode"],"recent":x["recent"],"score":float(s)} for s,x in candidates],
                  "late_scale_scores":scores,"late_tail_calibration":diagnostics,"selected_tail_scale":chosen,"selected_distribution":selected,"development_tuned_risk":tuned,
                  "development_reference_risk":{n:m for n,_,m in alternatives}}

def forecast(state,frame,p,horizon):
    v,w=atoms(state,frame,p,horizon)
    return summarize(v,w)

def score(state,frame,p,horizon):
    v,w=atoms(state,frame,p,horizon)
    s=summarize(v,w)
    return {**distribution_metrics(frame.future_return,s["q"],s["mean"]),
            "crps":date_mean(frame,crps(frame.future_return,v,w))}
