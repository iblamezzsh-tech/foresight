"""Model diagnostics, empirical support and pointwise sensitivity."""
import numpy as np
import pandas as pd
from .intelligence import probability


def reference_profile(train,cols):
    profile={}
    for col in cols:
        values=train[col].dropna()
        if len(values)<20:
            continue
        lo,mid,hi=values.quantile([.01,.5,.99]).tolist()
        profile[col]={"low":float(lo),"median":float(mid),"high":float(hi),
                      "missing_rate":float(train[col].isna().mean())}
    return profile


def support(profile,row):
    observed=0; out=[]; missing=[]
    for col,p in profile.items():
        value=row[col]
        if pd.isna(value):
            if p["missing_rate"]<.2:
                missing.append(col)
            continue
        observed+=1
        if value<p["low"] or value>p["high"]:
            out.append(col)
    return {"outliers":out,"unexpected_missing":missing,
            "outlier_fraction":len(out)/max(1,observed),
            "observed_features":observed}


def sensitivity(bundle,row,base):
    # Replace one feature at a time with training median. This is a local
    # sensitivity probe, not additive SHAP or causal attribution.
    frames=[]; names=[]
    for col,ref in bundle["profile"].items():
        if pd.isna(row.iloc[0][col]):
            continue
        copy=row.copy()
        copy[col]=ref["median"]
        frames.append(copy); names.append(col)
    if not frames:
        return []
    p,_=probability(bundle,pd.concat(frames,ignore_index=True))
    effects=[{"feature":n,"probability_delta":float(base-v)} for n,v in zip(names,p)]
    return sorted(effects,key=lambda x:abs(x["probability_delta"]),reverse=True)[:8]


def drift_report(profile,frame):
    result={}
    for col,ref in profile.items():
        x=frame[col].dropna()
        if x.empty:
            result[col]={"missing_rate":1.,"outside_training_range":None}
        else:
            result[col]={"missing_rate":float(frame[col].isna().mean()),
                         "outside_training_range":float(((x<ref["low"])|(x>ref["high"])).mean())}
    return result

def grouped_sensitivity(bundle,row,base):
    """Median replacement within related feature blocks, not causal attribution."""
    groups={}
    for col,ref in bundle["profile"].items():
        if pd.isna(row.iloc[0][col]): continue
        name=("rates" if col.startswith("macro_") else
              "fundamentals" if col.startswith("fund_") or col in ("revenue","net_income","margin") else
              "filings" if col.startswith("filing_") else
              "news" if col.startswith("news_") else
              "market_context" if col.startswith(("ctx_","relative_qqq_","universe_")) else
              "stock_history")
        groups.setdefault(name,[]).append((col,ref["median"]))
    frames=[]; names=[]
    for name,values in groups.items():
        copy=row.copy()
        for col,val in values: copy[col]=val
        frames.append(copy);names.append(name)
    if not frames: return []
    p,_=probability(bundle,pd.concat(frames,ignore_index=True))
    return [{"group":n,"probability_delta":float(base-v),"features":len(groups[n])}
            for n,v in zip(names,p)]
