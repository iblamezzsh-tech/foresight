"""Locked chronological feature-family ablation; research evidence only."""
from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from .prediction import before, paired_block_ci, fingerprint
from .stacking import date_weights
from .world_state_v3 import SPECS

def _fit(train,valid,cols):
    # Fixed estimator and feature coverage policy; no held-out fitting.
    names=[c for c in cols if train[c].notna().mean()>=.6 and train[c].nunique(dropna=True)>1]
    if not names:return np.full(len(valid),np.sum(date_weights(train)*train.target)),names
    m=make_pipeline(SimpleImputer(strategy="median",add_indicator=True),StandardScaler(),
                    LogisticRegression(C=.02,max_iter=1000,random_state=42))
    m.fit(train[names],train.target.astype(int),logisticregression__sample_weight=date_weights(train)*len(train))
    return m.predict_proba(valid[names])[:,1],names

def _score(frame,p):
    p=np.clip(p,1e-6,1-1e-6)
    y=frame.target.to_numpy()
    w=date_weights(frame)
    return {"brier":float(np.sum(w*(p-y)**2)),
            "log_loss":float(np.sum(w*(-y*np.log(p)-(1-y)*np.log1p(-p))))}

def ablate(frame,cols,horizon,holdout_start,*,minimum_train_dates=250,minimum_test_dates=60):
    """Fixed test cutoff, matched rows, no tuning on evaluation data.

    Compare each V3 family added to the V2 baseline, and V3 all families.
    Bootstrap date-block intervals are multiplicity-adjusted; no promotion.
    """
    if not 1<=horizon<=60:raise ValueError("Invalid horizon")
    cutoff=pd.Timestamp(holdout_start)
    frame=frame.dropna(subset=["target","label_end","ret60","vol20"]).sort_values(["date","symbol"]).reset_index(drop=True)
    if frame.duplicated(["date","symbol"]).any():raise ValueError("Duplicate evaluation keys")
    train=before(frame,cutoff);test=frame.loc[frame.date>=cutoff]
    if train.date.nunique()<minimum_train_dates or test.date.nunique()<minimum_test_dates or train.target.nunique()!=2:
        raise ValueError("Insufficient purged training or holdout")
    base=[c for c in cols if not c.startswith(("ws_v3_","seq_"))]
    groups={family:[c for c in cols if c.startswith("ws_v3_") and SPECS.get(c[6:],(None,None))[0]==family]
            for family in sorted({x[0] for x in SPECS.values()})}
    groups={k:v for k,v in groups.items() if v}
    groups["all_v3"]=[c for c in cols if c.startswith("ws_v3_")]
    p0,selected=_fit(train,test,base)
    baseline=_score(test,p0)
    rows={}
    for name,added in groups.items():
        p,used=_fit(train,test,base+added)
        score=_score(test,p)
        ci=paired_block_ci(test,p,p0,horizon,replicates=1000,alpha=.05/max(1,len(groups)))
        active=[c for c in used if c in added]
        rows[name]={"metrics":score,"active_features":active,"paired_brier":ci,
                    "historical_gate":bool(active and ci["ci95"] is not None and ci["ci95"][1]<0 and score["log_loss"]<baseline["log_loss"] and score["brier"]<baseline["brier"])}
    return {"status":"research_only","holdout_start":cutoff.date().isoformat(),
            "train_label_end":train.label_end.max().date().isoformat(),"train_dates":int(train.date.nunique()),
            "test_dates":int(test.date.nunique()),"evaluation_keys_sha256":fingerprint(test[["date","symbol","label_end","target"]]),
            "baseline":baseline,"baseline_features":selected,"families":rows,
            "limitations":["Single locked retrospective holdout; no prospective evidence.",
                           "Daily source vintages and universe membership are not independently certified.",
                           "Feature-family addition, not proof of causal economic relationships."]}
