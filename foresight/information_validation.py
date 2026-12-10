"""Purged internal calibration, ablation and evidence diagnostics for V2."""
from __future__ import annotations
import numpy as np
from sklearn.linear_model import LogisticRegression
from .stacking import date_weights, weighted_loss
from .prediction import clipped, logit

MIN_CAL_DATES=25

def fit_policy(frame, fit_base, predict_variants):
    """Three chronological blocks with labels ending before each next block.

    If data is too short, preserve a clearly marked uncalibrated research
    candidate rather than inventing calibration results.
    """
    if "label_end" not in frame:
        return None
    dates=sorted(frame.date.unique())
    if len(dates)<160:
        return None
    a,b=dates[int(len(dates)*.65)],dates[int(len(dates)*.83)]
    tr=frame[(frame.date<a)&(frame.label_end<a)]
    cal=frame[(frame.date>=a)&(frame.date<b)&(frame.label_end<b)]
    dev=frame[frame.date>=b]
    if any(g.date.nunique()<MIN_CAL_DATES or g.target.nunique()!=2 for g in (cal,dev)):
        return None
    base=fit_base(tr)
    if base is None:
        return None
    pc=predict_variants(base,cal)
    pd=predict_variants(base,dev)
    w=date_weights(cal)
    wd=date_weights(dev)
    calibrators={}
    losses={}
    for variant in sorted(pc):
        calibrator=LogisticRegression(C=.1,max_iter=1000,random_state=42)
        calibrator.fit(logit(pc[variant]),cal.target.astype(int),sample_weight=w*len(cal))
        calibrators[variant]=calibrator
        raw=pd[variant]
        calibrated=clipped(calibrator.predict_proba(logit(raw))[:,1])
        options={"identity":raw,"sigmoid":calibrated,
                 "half_sigmoid":.5*(raw+calibrated),"neutral_shrink":.5*raw+.25}
        losses.update({variant+":"+k:weighted_loss(dev.target.to_numpy(),v,wd) for k,v in options.items()})
    choice=min(losses,key=lambda k:(losses[k]+(.001 if not k.endswith(":identity") else 0),k))
    variant,method=choice.split(":")
    return {**base,"variant":variant,"calibrator":calibrators[variant],"calibration_method":method,
            "calibration_status":"chronological_selection",
            "calibration_details":{"fit_dates":int(tr.date.nunique()),
                "calibration_dates":int(cal.date.nunique()),"selection_dates":int(dev.date.nunique()),
                "fit_label_end":str(tr.label_end.max().date()),
                "calibration_start":str(cal.date.min().date()),
                "calibration_label_end":str(cal.label_end.max().date()),
                "selection_start":str(dev.date.min().date()),
                "selection_log_loss":losses}}

def apply(state,p):
    method=state.get("calibration_method","identity")
    if method=="neutral_shrink":
        return clipped(.5*p+.25)
    if method=="identity":
        return clipped(p)
    c=state["calibrator"].predict_proba(logit(p))[:,1]
    return clipped(c if method=="sigmoid" else .5*(c+p))

def diagnostics(y,p):
    """Fixed-bin reliability, proper scores, no selection on evaluation data."""
    y=np.asarray(y,dtype=float);p=np.asarray(p,dtype=float)
    if len(y)!=len(p) or not len(y) or not np.isfinite(p).all() or ((p<0)|(p>1)).any():
        raise ValueError("Invalid calibration observations")
    result=[];ece=0.
    for i in range(10):
        mask=(p>=i/10)&((p<(i+1)/10) if i<9 else (p<=1))
        if not mask.any():continue
        mean=float(p[mask].mean());rate=float(y[mask].mean());n=int(mask.sum())
        ece+=n/len(p)*abs(mean-rate)
        result.append(dict(lower=i/10,upper=(i+1)/10,rows=n,mean_probability=mean,observed_rate=rate))
    return dict(ece=float(ece),bins=result,rows=len(y))
