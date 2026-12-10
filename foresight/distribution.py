"""Volatility-scaled return forecast with conservative empirical reference."""
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

QUANTILES=(.05,.5,.95)

def scale(frame,horizon):
    # Known origin volatility, not realized future volatility.
    return np.maximum(frame.vol20.to_numpy(dtype=float)*np.sqrt(horizon),.005)

def raw_quantiles(models,frame,cols):
    return np.sort(np.column_stack([models[str(q)].predict(frame[cols]) for q in QUANTILES]),axis=1)

def interval_score(y,q):
    return float(np.mean(q[:,2]-q[:,0]+20*np.maximum(q[:,0]-y,0)+20*np.maximum(y-q[:,2],0)))

def reference_predictions(state,frame,horizon):
    s=scale(frame,horizon)
    return np.maximum(s[:,None]*np.asarray(state["reference_quantiles"]),-1),np.maximum(s*state["reference_mean"],-1)

def blended(state,frame,cols,horizon):
    s=scale(frame,horizon)
    ref,mean_ref=reference_predictions(state,frame,horizon)
    raw=raw_quantiles(state["estimators"],frame,cols)*s[:,None]
    mean=state["estimators"]["mean"].predict(frame[cols])*s
    w=state["blend_weight"]
    # Mean and quantiles are separately estimated functionals, not a full CDF.
    return np.maximum((1-w)*ref+w*raw,-1),np.maximum((1-w)*mean_ref+w*mean,-1)

def fit_distribution(train,early,late,cols,horizon):
    models={}
    y=train.future_return.to_numpy()/scale(train,horizon)
    for q in QUANTILES:
        models[str(q)]=HistGradientBoostingRegressor(loss="quantile",quantile=q,
            max_iter=60,max_leaf_nodes=7,min_samples_leaf=40,l2_regularization=5.,
            early_stopping=False,random_state=42).fit(train[cols],y)
    models["mean"]=HistGradientBoostingRegressor(loss="squared_error",max_iter=60,
        max_leaf_nodes=7,min_samples_leaf=40,l2_regularization=5.,
        early_stopping=False,random_state=42).fit(train[cols],np.clip(y,-5,5))
    state={"estimators":models,"reference_quantiles":np.quantile(y,QUANTILES).tolist(),
           "reference_mean":float(np.mean(y)),"blend_weight":0.}
    # Development-only selection; prefer reference unless a model improves
    # interval score on the earlier calibration block.
    scores={}
    for w in (0.,.25,.5,1.):
        state["blend_weight"]=w
        q,_=blended(state,early,cols,horizon)
        scores[w]=interval_score(early.future_return.to_numpy(),q)
    state["blend_weight"]=min(scores,key=lambda w:(scores[w]+.001*w,w))
    q,_=blended(state,late,cols,horizon)
    actual=late.future_return.to_numpy()
    residual=np.maximum.reduce([q[:,0]-actual,actual-q[:,2],np.zeros(len(actual))])/scale(late,horizon)
    rank=min(len(residual)-1,int(np.ceil((len(residual)+1)*.9))-1)
    padding=float(np.sort(residual)[max(0,rank)])
    return state,padding,np.quantile(train.future_return,QUANTILES).tolist()

def predict_distribution(bundle,frame):
    q,mean=blended(bundle["return_models"],frame,bundle["features"],bundle["horizon"])
    padding=bundle["interval_padding"]*scale(frame,bundle["horizon"])
    q[:,0]-=padding; q[:,2]+=padding
    return np.maximum(q,-1.),mean

def distribution_metrics(y,q,mean):
    y=np.asarray(y)
    return {"mae_mean":float(np.mean(np.abs(y-mean))),
            "mae_median":float(np.mean(np.abs(y-q[:,1]))),
            "coverage90":float(np.mean((y>=q[:,0])&(y<=q[:,2]))),
            "mean_interval_width":float(np.mean(q[:,2]-q[:,0])),
            "interval_score":interval_score(y,q)}
