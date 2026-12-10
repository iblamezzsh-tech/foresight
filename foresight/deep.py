"""Bounded CPU deep expert; no pretrained model or new dependencies."""
import warnings
import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from threadpoolctl import threadpool_limits
from .factor_research import COLS

ARCH=(48,24,12)
SCHEMA=1

def fit_deep(frame):
    cols=[c for c in COLS if c in frame and frame[c].notna().mean()>=.8
          and frame[c].nunique()>1]
    if not cols or frame.date.nunique()<100 or frame.target.nunique()!=2:
        return None
    # A fixed architecture; test data never drive early stopping.
    ordered=frame.sort_values(["date","symbol"])
    model=make_pipeline(SimpleImputer(strategy="median"),StandardScaler(),
        MLPClassifier(hidden_layer_sizes=ARCH,activation="relu",alpha=5.,
            batch_size=128,max_iter=100,early_stopping=False,random_state=42,
            learning_rate_init=.001))
    with threadpool_limits(limits=1),warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always",ConvergenceWarning)
        model.fit(ordered[cols],ordered.target.astype(int))
    return {"schema":SCHEMA,"model":model,"features":cols,"architecture":list(ARCH),
        "converged":not any(issubclass(w.category,ConvergenceWarning) for w in seen),
        "iterations":int(model[-1].n_iter_)}

def predict_deep(state,frame):
    if state["schema"]!=SCHEMA:raise ValueError("Unsupported deep schema")
    with threadpool_limits(limits=1):
        p=state["model"].predict_proba(frame[state["features"]])[:,1]
    if not np.isfinite(p).all():raise ValueError("Nonfinite deep probability")
    return np.clip(p,1e-6,1-1e-6)
