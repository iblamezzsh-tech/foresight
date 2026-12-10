"""CPU temporal experts trained from scratch, on causal trailing sequences.

A regularized distributed-lag classifier and a small nonlinear MLP consume
ordered, volatility-normalized daily observations. No pretrained weights.
"""
import warnings
import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from .prediction import clipped

NAMES=("temporal_linear","temporal_neural")
CHANNELS=("ret1","volume_z20","intraday_return","overnight_gap","relative_qqq_ret1")
LAGS={"ret1":12,"volume_z20":6,"intraday_return":6,"overnight_gap":6,"relative_qqq_ret1":6}

def add_sequences(frame):
    frame=frame.sort_values(["symbol","date"]).reset_index(drop=True)
    result={}
    for channel in CHANNELS:
        if channel not in frame: continue
        x=frame[channel]
        if channel!="volume_z20":
            x=x/frame.vol20.replace(0,np.nan)
        x=x.clip(-8,8)
        grouped=x.groupby(frame.symbol,sort=False)
        for lag in range(LAGS[channel]):
            result[f"seq_{channel}_{lag:02d}"]=grouped.shift(lag)
    return pd.concat([frame,pd.DataFrame(result,index=frame.index)],axis=1),list(result)

def fit_temporal(frame,cols):
    names=[c for c in cols if c.startswith("seq_") and frame[c].notna().mean()>=.8 and frame[c].nunique()>1]
    prior=float(frame.target.mean())
    if not names or frame.target.nunique()!=2:
        return {"features":names,"models":{},"prior":prior,"neural_converged":False}
    x=frame[names]
    y=frame.target.astype(int)
    # No random early-stopping validation: fixed architecture/iteration budget.
    linear=make_pipeline(SimpleImputer(strategy="median"),StandardScaler(),
                         LogisticRegression(C=.01,max_iter=1000,random_state=42))
    neural=make_pipeline(SimpleImputer(strategy="median"),StandardScaler(),
                         MLPClassifier(hidden_layer_sizes=(12,),activation="tanh",
                             alpha=10.,learning_rate_init=.001,max_iter=60,
                             batch_size=128,early_stopping=False,random_state=42))
    linear.fit(x,y)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always",ConvergenceWarning)
        neural.fit(x,y)
    converged=not any(issubclass(w.category,ConvergenceWarning) for w in caught)
    return {"features":names,"models":{"temporal_linear":linear,"temporal_neural":neural},
            "prior":prior,"neural_converged":converged}

def temporal_predictions(state,frame):
    result={}
    for name in NAMES:
        model=state["models"].get(name)
        result[name]=clipped(model.predict_proba(frame[state["features"]])[:,1]) if model is not None else np.full(len(frame),state["prior"])
    return result
