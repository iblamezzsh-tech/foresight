"""Chronological neural architecture selection, reservoir state and episodic memory.

CPU-only, deterministic, no learned information from evaluation dates. The
outer neural-world calibration is reserved for residuals and uncertainty.
"""
import numpy as np
import pandas as pd
from sklearn.neural_network import MLPRegressor
from sklearn.linear_model import Ridge
from sklearn.neighbors import KNeighborsRegressor, NearestNeighbors
from sklearn.preprocessing import StandardScaler
from sklearn.exceptions import ConvergenceWarning
from threadpoolctl import threadpool_limits
import warnings

SEED=42
MODES=("reference","reservoir_ridge","reservoir_neural","episodic_memory","trained_recurrent")
WINDOWS=(None,252)
HIDDEN=24
LAGS=(10,5,3,2,1,0)
STATE=("r1","r5","r20","vol20","volume_log_relative")
MIN_INNER=60
MIN_SELECT=35

def _encoder(cols):
    rng=np.random.default_rng(SEED)
    a=rng.normal(0,.35,(len(STATE),HIDDEN))
    b=rng.normal(0,1/np.sqrt(HIDDEN),(HIDDEN,HIDDEN))
    b*=.8/max(abs(np.linalg.eigvals(b)))
    idx=np.array([[cols.index(f"{c}_lag{k}") for c in STATE] for k in LAGS])
    return {"a":a,"b":b,"index":idx}

def _representation(x,encoder):
    h=np.zeros((len(x),HIDDEN)); states=[]
    for idx in encoder["index"]:
        h=.35*h+.65*np.tanh(x[:,idx]@encoder["a"]+h@encoder["b"])
        states.append(h)
    return np.column_stack([x,h,np.mean(states,axis=0),h-states[0]])

def _date_weights(frame):
    w=1/frame.groupby("date").date.transform("size").to_numpy(float)
    return w/w.mean()

def _fit(frame,cols,outputs,mode,window):
    if window is not None:
        frame=frame[frame.date.isin(sorted(frame.date.unique())[-window:])]
    frame=frame.sort_values(["date","symbol"])
    xs=StandardScaler().fit(frame[cols].to_numpy(float))
    ys=StandardScaler().fit(frame[list(outputs)].to_numpy(float))
    x=np.clip(xs.transform(frame[cols].to_numpy(float)),-12,12)
    y=ys.transform(frame[list(outputs)].to_numpy(float))
    enc=_encoder(list(cols))
    z=x if mode in ("reference","trained_recurrent") else _representation(x,enc)
    with threadpool_limits(limits=1),warnings.catch_warnings():
        warnings.simplefilter("ignore",ConvergenceWarning)
        if mode=="trained_recurrent":
            from .recurrent import RecurrentTransition
            model=RecurrentTransition(enc["index"]).fit(z,y)
        elif mode=="reservoir_ridge":
            model=Ridge(alpha=25.).fit(z,y,sample_weight=_date_weights(frame))
        elif mode=="episodic_memory":
            # Deterministic thinning across the full retained history.
            ids=np.linspace(0,len(z)-1,min(4096,len(z)),dtype=int)
            model=KNeighborsRegressor(n_neighbors=min(40,len(ids)),weights="distance",algorithm="brute",n_jobs=1).fit(z[ids],y[ids])
        else:
            arch=(48,24,12) if mode=="reference" else (64,32,16)
            model=MLPRegressor(hidden_layer_sizes=arch,activation="tanh",alpha=2.,
                 batch_size=128,max_iter=100,early_stopping=False,random_state=SEED).fit(z,y)
    return {"mode":mode,"window":window,"cols":list(cols),"encoder":enc,
            "x_scaler":xs,"y_scaler":ys,"model":model,"train_dates":int(frame.date.nunique()),
            "trained_until":frame.label_end.max().date().isoformat()}

def _predict(state,frame):
    x=np.clip(state["x_scaler"].transform(frame[state["cols"]].to_numpy(float)),-12,12)
    z=x if state["mode"] in ("reference","trained_recurrent") else _representation(x,state["encoder"])
    with threadpool_limits(limits=1):
        return state["y_scaler"].inverse_transform(state["model"].predict(z))

def _loss(frame,p,outputs,scale):
    y=frame[list(outputs)].to_numpy(float)
    delta=np.mean(np.abs(y-p)/scale,axis=1)
    return float(pd.Series(delta,index=frame.date).groupby(level=0).mean().mean())

def select(train,cols,outputs):
    """Fixed search budget; architecture and history window picked pre-calibration."""
    dates=sorted(train.date.unique())
    cut=dates[int(.70*len(dates))]
    fit=train[(train.date<cut)&(train.label_end<cut)]
    select=train[train.date>=cut]
    if fit.date.nunique()<MIN_INNER or select.date.nunique()<MIN_SELECT:return None
    scale=np.maximum(fit[list(outputs)].std().to_numpy(float),1e-6)
    candidates=[]
    scores={}
    for mode in MODES:
        for window in WINDOWS:
            if window is not None and fit.date.nunique()<window+40:continue
            state=_fit(fit,cols,outputs,mode,window)
            p=_predict(state,select)
            loss=_loss(select,p,outputs,scale)
            direction=float(pd.Series((p[:,2]>0)!=select.target.to_numpy(),index=select.date).groupby(level=0).mean().mean())
            key=mode+":"+str(window)
            scores[key]={"scaled_mae":loss,"direction_error":direction}
            candidates.append((loss,mode,window,key,direction))
    ref=scores["reference:None"]
    # Require both magnitude and direction not to degrade; retain baseline if
    # no alternative clears a fixed complexity margin. No final-cal/test labels.
    eligible=[x for x in candidates if x[1]!="reference" or x[2] is not None]
    eligible=[x for x in eligible if x[0]<ref["scaled_mae"]*.99 and x[4]<=ref["direction_error"]+.005]
    chosen=min(eligible,key=lambda x:(x[0],x[3])) if eligible else next(x for x in candidates if x[3]=="reference:None")
    state=_fit(train,cols,outputs,chosen[1],chosen[2])
    state["selection"]={"mode":chosen[1],"window":chosen[2],"scores":scores,
                        "selection_start":pd.Timestamp(cut).date().isoformat(),
                        "selection_label_end":select.label_end.max().date().isoformat(),
                        "fit_label_end":fit.label_end.max().date().isoformat(),
                        "scope":"inner_development_only"}
    # A compact independent retrieval memory always exists for diagnostics;
    # stored dates and labels are strictly matured training observations.
    ordered=train.sort_values(["date","symbol"])
    ids=np.linspace(0,len(ordered)-1,min(len(ordered),4096),dtype=int)
    memory=ordered.iloc[ids]
    x=np.clip(state["x_scaler"].transform(memory[list(cols)].to_numpy(float)),-12,12)
    z=_representation(x,state["encoder"])
    state["memory"]={"index":NearestNeighbors(n_neighbors=min(32,len(z)),algorithm="brute",n_jobs=1).fit(z),
        "dates":[d.date().isoformat() for d in memory.date],"symbols":memory.symbol.tolist(),
        "label_end":[d.date().isoformat() for d in memory.label_end],"target":memory.target.astype(int).tolist()}
    return state

def predict(state,frame):
    return _predict(state,frame)

def recall(state,frame):
    if (frame.date<=pd.Timestamp(state["trained_until"])).any():raise ValueError("Memory queried before training maturity")
    x=np.clip(state["x_scaler"].transform(frame[state["cols"]].to_numpy(float)),-12,12)
    z=_representation(x,state["encoder"])
    m=state["memory"]
    with threadpool_limits(limits=1):dist,ids=m["index"].kneighbors(z)
    result=[]
    for ds,ix in zip(dist,ids):
        # Similar observations are not independent evidence. Date-average.
        unique={}
        for j,d in zip(ix,ds):
            unique.setdefault(m["dates"][j],[]).append(m["target"][j])
        rate=float(np.mean([np.mean(v) for v in unique.values()]))
        result.append({"nearest_distance":float(ds[0]),"mean_distance":float(ds.mean()),
             "matched_dates":len(unique),"observed_positive_frequency":rate,
             "examples":[{"symbol":m["symbols"][j],"origin":m["dates"][j],"label_end":m["label_end"][j],
                          "positive":m["target"][j],"distance":float(d)} for j,d in zip(ix[:3],ds[:3])],
             "scope":"training_analogues_not_independent_evidence"})
    return result
