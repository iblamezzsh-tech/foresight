"""Bounded, prospective-style discovery of predictive (not causal) hypotheses.

Candidate thresholds/directions are learned only on development observations.
Later matched evaluation uses complete sessions and adjusts multiplicity.
"""
import numpy as np
import pandas as pd
from .prediction import paired_block_ci
from .neural_world import FEATURES
from itertools import combinations

MIN_DATES=60
MAX_HYPOTHESES=5

def discover(train,cutoff):
    cutoff=pd.Timestamp(cutoff)
    f=train.loc[(train.date<cutoff)&(train.label_end<cutoff)&train.target.isin([0,1])].copy()
    if f.duplicated(["symbol","date"]).any():raise ValueError("Duplicate hypothesis keys")
    if f.date.nunique()<MIN_DATES:return []
    candidates=[]
    for col in FEATURES:
        g=f.dropna(subset=[col])
        if g.date.nunique()<MIN_DATES or g[col].nunique()<4:continue
        threshold=float(g[col].median())
        sides=g[col]>threshold
        if sides.nunique()!=2:continue
        # Date-balanced conditional frequency with prior shrinkage.
        n=[]; p=[]
        for side in (False,True):
            d=g.loc[sides==side].groupby("date").target.mean()
            n.append(len(d));p.append(float((d.sum()+5)/(len(d)+10)))
        if min(n)<30:continue
        baseline=float((g.groupby("date").target.mean().sum()+5)/(g.date.nunique()+10))
        pred=np.where(sides,p[1],p[0])
        loss=pd.Series((pred-g.target.to_numpy())**2-(baseline-g.target.to_numpy())**2,index=g.date).groupby(level=0).mean()
        candidates.append({"feature":col,"threshold":threshold,"p_low":p[0],"p_high":p[1],
            "development_brier_improvement":float(-loss.mean()),"baseline":baseline,
            "trained_until":g.label_end.max().date().isoformat()})
    # Bounded second-order hypotheses on the best development features.
    # No final evaluation labels are used to choose the feature pair or cut.
    top=sorted(candidates,key=lambda c:(-c["development_brier_improvement"],c["feature"]))[:6]
    for a,b in combinations(top,2):
        g=f.dropna(subset=[a["feature"],b["feature"]])
        side=(g[a["feature"]]>a["threshold"])&(g[b["feature"]]>b["threshold"])
        counts=[];rates=[]
        for k in (False,True):
            d=g.loc[side==k].groupby("date").target.mean();counts.append(len(d));rates.append(float((d.sum()+5)/(len(d)+10)))
        if min(counts)<30:continue
        base=float((g.groupby("date").target.mean().sum()+5)/(g.date.nunique()+10))
        loss=pd.Series((np.where(side,rates[1],rates[0])-g.target.to_numpy())**2-(base-g.target.to_numpy())**2,index=g.date).groupby(level=0).mean()
        candidates.append({"feature":a["feature"],"threshold":a["threshold"],"second_feature":b["feature"],"second_threshold":b["threshold"],"p_low":rates[0],"p_high":rates[1],"development_brier_improvement":float(-loss.mean()),"baseline":base,"trained_until":g.label_end.max().date().isoformat()})
    return sorted((c for c in candidates if c["development_brier_improvement"]>0),
                  key=lambda c:(-c["development_brier_improvement"],c["feature"]))[:MAX_HYPOTHESES]

def evaluate(hypotheses,test,horizon=3):
    if not hypotheses:return []
    out=[]
    for h in hypotheses:
        required=[h["feature"],"target"]+([h["second_feature"]] if "second_feature" in h else [])
        f=test.dropna(subset=required).copy()
        if f.empty or f.date.nunique()<MIN_DATES:
            out.append({**h,"status":"insufficient_evaluation"});continue
        if (f.date<=pd.Timestamp(h["trained_until"])).any():raise ValueError("Hypothesis evaluation overlaps training")
        side=f[h["feature"]]>h["threshold"]
        if "second_feature" in h:side=side&(f[h["second_feature"]]>h["second_threshold"])
        p=np.where(side,h["p_high"],h["p_low"])
        base=np.full(len(f),h["baseline"])
        stats=paired_block_ci(f,p,base,horizon,alpha=.05/len(hypotheses))
        passed=stats["ci95"] is not None and stats["ci95"][1]<0
        out.append({**h,"status":"exploratory_predictive_association" if passed else "not_supported",
                    "paired_brier":stats,"scope":"not_causal_not_prospective"})
    return out

def explain(hypotheses,frame):
    f=frame
    rows={}
    for r in f.itertuples(index=False):
        values=[]
        for h in hypotheses:
            v=getattr(r,h["feature"],np.nan)
            if not np.isfinite(v):continue
            match=v>h["threshold"]; extra={}
            if "second_feature" in h:
                second=getattr(r,h["second_feature"],np.nan)
                if not np.isfinite(second):continue
                match=match and second>h["second_threshold"]
                extra={"second_feature":h["second_feature"],"second_value":float(second),"second_threshold":h["second_threshold"]}
            side="high" if match else "low"
            values.append({"feature":h["feature"],"value":float(v),"threshold":h["threshold"],**extra,
                           "side":side,"development_probability":h["p_"+side],
                           "status":"unvalidated_inference_hypothesis"})
        rows[(r.symbol,r.date)]=values
    return rows
