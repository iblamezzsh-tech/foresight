"""Low-variance expert stacking; trained only on pre-holdout observations."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from .prediction import clipped, logit, dates_of, before

EXPERTS=("ensemble","neutral","historical","ticker_prior","momentum","trailing_frequency","short_context","temporal_linear","temporal_neural")
MOMENTUM_COLS=["ret5","ret20","vol20"]

def fit_baselines(train):
    prior=float(train.target.mean())
    stats=train.groupby("symbol").target.agg(["sum","count"])
    ticker=((stats["sum"]+30*prior)/(stats["count"]+30)).to_dict()
    momentum=make_pipeline(SimpleImputer(strategy="median"),StandardScaler(),
                           LogisticRegression(C=.1,max_iter=1000,random_state=42))
    momentum.fit(train[MOMENTUM_COLS],train.target.astype(int))
    return {"prior":prior,"ticker":ticker,"momentum":momentum}

def baseline_predictions(state,frame):
    prior=state["prior"]
    return {"historical":np.full(len(frame),prior),"neutral":np.full(len(frame),.5),
            "ticker_prior":frame.symbol.map(state["ticker"]).fillna(prior).to_numpy(),
            "momentum":state["momentum"].predict_proba(frame[MOMENTUM_COLS])[:,1],
            "trailing_frequency":clipped(frame.horizon_up_rate60.fillna(prior).to_numpy())}

def date_weights(frame):
    count=frame.groupby("date").date.transform("size").to_numpy(dtype=float)
    w=1/count
    return w/w.sum()

def weighted_loss(y,p,w):
    p=clipped(p)
    return float(np.sum(w*(-np.where(y==1,np.log(p),np.log1p(-p)))))

def mix_experts(pred,weights):
    return clipped(sum(weights[k]*pred[k] for k in weights))

def learn_stack(frame,pred):
    """Small prespecified library of convex blends, with a complexity penalty.

    Simple historical/momentum experts can receive all weight. Do not require
    weak nonlinear models to contribute. All choices use development data.
    """
    y=frame.target.to_numpy(); w=date_weights(frame)
    candidates=[]
    for key in EXPERTS:
        if key in pred:
            candidates.append({key:1.})
    for base in ("historical","ticker_prior","momentum"):
        for weight in (.1,.25,.5,.75):
            candidates.append({base:1-weight,"ensemble":weight})
    if "short_context" in pred:
        for base in ("historical","momentum","ticker_prior"):
            for weight in (.1,.25,.5,.75):
                candidates.append({base:1-weight,"short_context":weight})
    if "neutral" in pred:
        for expert in ("historical","ticker_prior","momentum","ensemble","short_context","temporal_linear","temporal_neural"):
            if expert in pred:
                candidates.append({"neutral":.75,expert:.25})
                candidates.append({"neutral":.5,expert:.5})
    for expert in ("temporal_linear","temporal_neural"):
        if expert in pred:
            candidates.extend([{"historical":1-w,expert:w} for w in (.1,.25,.5,.75)])
    candidates.append({"historical":.5,"momentum":.5})
    candidates.append({"historical":.5,"ticker_prior":.25,"momentum":.25})
    def score(weights):
        return weighted_loss(y,mix_experts(pred,weights),w)+.001*(len(weights)-1)
    best=min(candidates,key=score)
    return best,{"candidates":len(candidates),"selection_log_loss":weighted_loss(y,mix_experts(pred,best),w),
                 "expert_log_loss":{k:weighted_loss(y,pred[k],w) for k in EXPERTS if k in pred}}

def calibration_parts(cal):
    dates=dates_of(cal)
    cut=dates[int(len(dates)*.65)]
    early=before(cal,cut)
    late=cal.loc[cal.date>=cut]
    if len(early)<30 or len(late)<20 or early.target.nunique()!=2:
        raise ValueError("Insufficient independent calibration blocks")
    return early,late

def fit_calibration_policy(early,late,early_p,late_p):
    """Fit sigmoid on early calibration, select identity/shrinkage on late.

    No holdout outcomes or features are used to choose a mapping.
    """
    from .intelligence import fit_calibrator
    calibrator=fit_calibrator(early_p,early.target.astype(int).to_numpy())
    y=late.target.to_numpy(); w=date_weights(late)
    candidates={"identity":late_p}
    if calibrator is not None:
        c=calibrator.predict_proba(logit(late_p))[:,1]
        candidates.update({"sigmoid":c,"half_sigmoid":.5*(c+late_p)})
    scores={k:weighted_loss(y,v,w) for k,v in candidates.items()}
    method=min(scores,key=lambda k:(scores[k]+(.001 if k!="identity" else 0),k))
    return calibrator,method,scores

def apply_calibration(raw,calibrator,method):
    if method=="identity" or calibrator is None:
        return clipped(raw)
    p=calibrator.predict_proba(logit(raw))[:,1]
    return clipped(p if method=="sigmoid" else .5*(p+raw))

def fit_short_expert(train,cols):
    """Strongly regularized short-horizon linear expert, half-life 252 sessions."""
    names=[c for c in cols if c in {"ret1","ret2","ret3","ret5","shock1","shock3",
           "vol3_20","reversal3_20","volume_pressure3","recent_up_fraction10",
           "vol20","volume_z20","relative_ret5","horizon_up_rate60"}
           or c.startswith(("ctx_","relative_qqq_","filing_","macro_","fund_"))
           or c in {"overnight_gap","intraday_return","range_pct","close_location",
                    "range_ratio5_20","gap_mean5","intraday_mean5","range_vol20",
                    "gap_reversal","intraday_pressure3"}]
    names=[c for c in names if train[c].notna().mean()>=.5 and train[c].nunique()>1]
    if not names:
        return {"model":None,"features":[],"prior":float(train.target.mean())}
    dates=dates_of(train)
    rank=pd.Series(np.arange(len(dates)),index=dates)
    age=len(dates)-1-train.date.map(rank).to_numpy()
    weights=date_weights(train)*np.exp2(-age/252)
    weights=weights/weights.mean()
    model=make_pipeline(SimpleImputer(strategy="median",add_indicator=True),
                         StandardScaler(),
                         LogisticRegression(C=.025,max_iter=1000,random_state=42))
    model.fit(train[names],train.target.astype(int),logisticregression__sample_weight=weights)
    return {"model":model,"features":names,"prior":float(train.target.mean())}

def short_prediction(state,frame):
    if state["model"] is None:
        return np.full(len(frame),state["prior"])
    return clipped(state["model"].predict_proba(frame[state["features"]])[:,1])
