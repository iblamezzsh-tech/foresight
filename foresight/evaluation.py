"""Proper probability scores, regime diagnostics, and selective forecast audit."""
import numpy as np
import pandas as pd
from .prediction import clipped, evaluate, reliability
from .distribution import distribution_metrics
from .diagnostics import support

def date_scores(frame,p):
    y=frame.target.to_numpy(); p=clipped(p)
    rows=pd.DataFrame({"date":frame.date.to_numpy(),"brier":(p-y)**2,
                       "log_loss":-np.where(y==1,np.log(p),np.log1p(-p))})
    means=rows.groupby("date").mean().mean()
    return {"date_brier":float(means.brier),"date_log_loss":float(means.log_loss)}

def probability_support(y,p):
    return {str(min(9,int(round(r["lower"]*10)))):r for r in reliability(y,p)}

def conditional_metrics(test,p,q,mean,baselines):
    result={}
    for field in ("regime","symbol"):
        group={}
        for value in test[field].unique():
            mask=(test[field]==value).to_numpy(); sub=test.loc[mask]
            group[str(value)]={"rows":len(sub),"dates":int(sub.date.nunique()),
                "classification":evaluate(sub.target,p[mask]),
                "distribution":distribution_metrics(sub.future_return,q[mask],mean[mask]),
                "baselines":{name:date_scores(sub,values[mask]) for name,values in baselines.items()}}
        result[field]=group
    return result

def decision_diagnostics(test,p,spread,bundle):
    # Evaluate fixed pointwise gates only. Do NOT treat this as performance
    # of the global approval gate or tune thresholds using this holdout.
    mask=(abs(p-.5)>=.05)&(spread<=.2)
    supported=[]
    for _,row in test.iterrows():
        s=support(bundle["profile"],row)
        ok=s["outlier_fraction"]<=.2 and not s["unexpected_missing"]
        if bundle.get("financial_features",bundle["event_features"]):
            ok=ok and pd.notna(row.revenue) and pd.notna(row.net_income)
        supported.append(ok)
    mask=mask&np.asarray(supported,dtype=bool)
    return {"eligible_rows":int(mask.sum()),"total_rows":len(test),"coverage":float(mask.mean()),
            "eligible_dates":int(test.loc[mask,"date"].nunique()),
            "conditional_scores":evaluate(test.loc[mask,"target"],p[mask]) if mask.any() else None,
            "scope":"Fixed pointwise gates only; not the final empirical-bin/global approval policy."}
