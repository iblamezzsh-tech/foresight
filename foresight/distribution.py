"""Return magnitude and empirical, time-ordered interval calibration."""
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

QUANTILES=(.05,.5,.95)


def fit_distribution(train, calibration, cols):
    models={}
    for q in QUANTILES:
        models[str(q)]=HistGradientBoostingRegressor(loss="quantile",quantile=q,
            max_iter=80,max_leaf_nodes=15,min_samples_leaf=30,l2_regularization=3.,
            early_stopping=False,random_state=42).fit(train[cols],train.future_return)
    models["mean"]=HistGradientBoostingRegressor(loss="squared_error",max_iter=80,
        max_leaf_nodes=15,min_samples_leaf=30,l2_regularization=3.,
        early_stopping=False,random_state=42).fit(train[cols],train.future_return)
    raw=raw_quantiles(models,calibration,cols)
    y=calibration.future_return.to_numpy()
    residual=np.maximum.reduce([raw[:,0]-y,y-raw[:,2],np.zeros(len(y))])
    # Split-conformal style expansion; time dependence invalidates the usual
    # exchangeability guarantee. Report empirical test coverage instead.
    rank=min(len(residual)-1,int(np.ceil((len(residual)+1)*.9))-1)
    padding=float(np.sort(residual)[max(0,rank)])
    baseline=np.quantile(train.future_return,[.05,.5,.95]).tolist()
    return models,padding,baseline


def raw_quantiles(models,frame,cols):
    return np.sort(np.column_stack([models[str(q)].predict(frame[cols]) for q in QUANTILES]),axis=1)


def predict_distribution(bundle,frame):
    models=bundle["return_models"]; cols=bundle["features"]
    q=raw_quantiles(models,frame,cols)
    q[:,0]-=bundle["interval_padding"]; q[:,2]+=bundle["interval_padding"]
    q=np.maximum(q,-1.)
    mean=np.maximum(models["mean"].predict(frame[cols]),-1.)
    return q,mean


def distribution_metrics(y,q,mean):
    y=np.asarray(y)
    return {"mae_mean":float(np.mean(np.abs(y-mean))),
            "mae_median":float(np.mean(np.abs(y-q[:,1]))),
            "coverage90":float(np.mean((y>=q[:,0])&(y<=q[:,2]))),
            "mean_interval_width":float(np.mean(q[:,2]-q[:,0])),
            "interval_score":float(np.mean(q[:,2]-q[:,0]+20*np.maximum(q[:,0]-y,0)+20*np.maximum(y-q[:,2],0)))}
