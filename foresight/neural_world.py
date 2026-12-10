"""CPU neural transition model for three-session equity scenarios.

Learn future observable state vectors from trailing state windows, not hand
assigned labels. Calibration residuals are disjoint from network fitting.
Scenarios are empirical conditional approximations, not identified interventions.
"""
from __future__ import annotations
import warnings
import numpy as np
import pandas as pd
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.exceptions import ConvergenceWarning
from threadpoolctl import threadpool_limits
from .context import split_context
from .sessions import validate_sessions

SCHEMA=1
ARCH=(48,24,12)
LAGS=(0,1,2,3,5,10)
STATE=("r1","r5","r20","vol20","volume_log_relative")
FEATURES=tuple(f"{c}_lag{k}" for k in LAGS for c in STATE)
OUTPUTS=("future_r1_scaled","future_r2_scaled","future_r3_scaled","future_volume_change","future_volatility_ratio")
MIN_FIT_DATES=100
MIN_CAL_DATES=40

def panel(prices):
    targets,context=split_context(prices)
    validate_sessions(prices)
    parts=[]
    for _,raw in targets.groupby("symbol",sort=True):
        g=raw.sort_values("date").copy()
        log=np.log(g.close)
        r=log.diff()
        vol=r.rolling(20).std()
        lv=np.log1p(g.volume)
        state=pd.DataFrame({"r1":r,"r5":log.diff(5),"r20":log.diff(20),"vol20":vol,
                            "volume_log_relative":lv-lv.rolling(20).mean()},index=g.index)
        scale=vol.clip(lower=.0005)
        out=g[["symbol","date"]].copy()
        for k in LAGS:
            for c in STATE:out[f"{c}_lag{k}"]=state[c].shift(k)
        out["origin_scale"]=scale
        out["label_end"]=g.date.shift(-3)
        out["target"]=(g.close.shift(-3)>g.close).astype(float).where(out.label_end.notna())
        for k in (1,2,3):out[f"future_r{k}_scaled"]=(log.shift(-k)-log)/scale
        out["future_volume_change"]=lv.shift(-3)-lv
        out["future_volatility_ratio"]=np.log(vol.shift(-3).clip(lower=.0005)/scale)
        parts.append(out)
    result=pd.concat(parts,ignore_index=True).replace([np.inf,-np.inf],np.nan)
    # Fixed optional market state, aligned on the origin only; no imputation
    # of missing context and no use of future market observations.
    for sym in ("CTX:QQQ","CTX:SPY","CTX:TLT","CTX:HYG"):
        c=context[context.symbol==sym].sort_values("date")
        if c.empty:continue
        log=np.log(c.close)
        name=sym[4:].lower()
        x=pd.DataFrame({"date":c.date,f"ctx_{name}_r1":log.diff(),
                        f"ctx_{name}_r5":log.diff(5),f"ctx_{name}_vol20":log.diff().rolling(20).std()})
        result=result.merge(x,on="date",how="left",validate="many_to_one")
    return result

def _features(frame,cols):
    return frame[list(cols)].to_numpy(float)

def fit(frame):
    required={"symbol","date","label_end","target","origin_scale",*FEATURES,*OUTPUTS}
    if not required.issubset(frame):raise ValueError("Missing world model inputs")
    f=frame.sort_values(["date","symbol"]).dropna(subset=[*FEATURES,*OUTPUTS,"label_end"]).copy()
    if f.duplicated(["symbol","date"]).any():raise ValueError("Duplicate world model keys")
    dates=sorted(f.date.unique())
    if len(dates)<MIN_FIT_DATES+MIN_CAL_DATES+3:return None
    boundary=dates[int(.7*len(dates))]
    train=f[(f.date<boundary)&(f.label_end<boundary)]
    cal=f[f.date>=boundary]
    cols=list(FEATURES)
    cols.extend(c for c in sorted(f) if c.startswith("ctx_") and train[c].notna().mean()>=.95)
    train=train.dropna(subset=cols);cal=cal.dropna(subset=cols)
    if train.date.nunique()<MIN_FIT_DATES or cal.date.nunique()<MIN_CAL_DATES:return None
    if train.target.nunique()!=2 or cal.target.nunique()!=2:return None
    # Cap CPU/memory deterministically while retaining all symbols on a day.
    train=train[train.date.isin(sorted(train.date.unique())[-1000:])]
    cal=cal[cal.date.isin(sorted(cal.date.unique())[-400:])]
    xs=StandardScaler().fit(_features(train,cols))
    ys=StandardScaler().fit(train[list(OUTPUTS)].to_numpy(float))
    x=xs.transform(_features(train,cols))
    y=ys.transform(train[list(OUTPUTS)].to_numpy(float))
    model=MLPRegressor(hidden_layer_sizes=ARCH,activation="tanh",alpha=2.,
                       batch_size=128,max_iter=100,early_stopping=False,random_state=42)
    with threadpool_limits(limits=1),warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always",ConvergenceWarning)
        model.fit(x,y)
        fitted=ys.inverse_transform(model.predict(xs.transform(_features(cal,cols))))
    from . import adaptive_world as adaptive
    dynamic=adaptive.select(train,cols,OUTPUTS)
    if dynamic is not None and (dynamic["mode"]!="reference" or dynamic["window"] is not None):
        fitted=adaptive.predict(dynamic,cal)
    actual=cal[list(OUTPUTS)].to_numpy(float)
    residual=actual-fitted
    if not np.isfinite(residual).all():raise ValueError("Nonfinite world calibration")
    # Equal mass per date, rather than overweighting larger cross sections.
    counts=cal.groupby("date").date.transform("size").to_numpy(float)
    weight=1/counts;weight/=weight.sum()
    # Joint residuals preserve cross-output dependence. Fixed deterministic
    # weighted resampling bounds per-forecast work.
    rng=np.random.default_rng(42)
    ids=rng.choice(len(residual),size=512,replace=True,p=weight)
    # Conditional residual sampling by origin volatility, with shrinkage to
    # pooled residuals. Calibrated on a separate chronological block.
    vol_cut=float(train.origin_scale.median())
    pools={}
    for name,mask in (("low",cal.origin_scale<=vol_cut),("high",cal.origin_scale>vol_cut)):
        if cal.loc[mask,"date"].nunique()<40:continue
        ix=np.flatnonzero(mask);w=weight[ix]/weight[ix].sum()
        local=rng.choice(ix,size=256,replace=True,p=w)
        pools[name]=np.concatenate([residual[local],residual[ids[:256]]])
    ood=None
    if dynamic is not None:
        recalled=adaptive.recall(dynamic,cal)
        ood=float(np.quantile([v["mean_distance"] for v in recalled],.95))
    from .hypothesis_lab import discover
    hypotheses=discover(train,boundary)
    return {"adaptive":dynamic,"residual_pools":pools,"volatility_cut":vol_cut,"memory_distance95":ood,
            "hypotheses":hypotheses,"schema":SCHEMA,"model":model,"x_scaler":xs,"y_scaler":ys,
            "features":cols,"residuals":residual[ids],"architecture":list(ARCH),
            "train_dates":int(train.date.nunique()),"calibration_dates":int(cal.date.nunique()),
            "train_label_end":train.label_end.max().date().isoformat(),
            "calibration_start":cal.date.min().date().isoformat(),
            "calibration_label_end":cal.label_end.max().date().isoformat(),
            "converged":not any(issubclass(w.category,ConvergenceWarning) for w in seen),
            "iterations":int(model.n_iter_),
            "calibration_mae_scaled":np.average(np.abs(residual),axis=0,weights=weight).tolist()}

def predict(state,frame):
    if state["schema"]!=SCHEMA:raise ValueError("Unknown neural world schema")
    cols=state["features"]
    if not set(cols).issubset(frame):return pd.DataFrame(columns=["symbol","date","p"])
    f=frame.dropna(subset=[*cols,"origin_scale"])
    if f.empty:return pd.DataFrame(columns=["symbol","date","p"])
    if (f.date<=pd.Timestamp(state["calibration_label_end"])).any():
        raise ValueError("World prediction precedes matured calibration")
    x=_features(f,cols)
    with threadpool_limits(limits=1):
        means=state["y_scaler"].inverse_transform(state["model"].predict(state["x_scaler"].transform(x)))
    from . import adaptive_world as adaptive
    dynamic=state.get("adaptive")
    recalled=[None]*len(f)
    if dynamic is not None:
        if dynamic["mode"]!="reference" or dynamic["window"] is not None:means=adaptive.predict(dynamic,f)
        recalled=adaptive.recall(dynamic,f)
    from .hypothesis_lab import explain
    explanations=explain(state.get("hypotheses",[]),f)
    outputs=[]
    for i,(_,r) in enumerate(f.iterrows()):
        regime="low" if r.origin_scale<=state.get("volatility_cut",float("inf")) else "high"
        residual=state.get("residual_pools",{}).get(regime,state["residuals"])
        memory=recalled[i]
        ood=bool(memory is not None and state.get("memory_distance95") is not None and memory["mean_distance"]>state["memory_distance95"])
        # Do not extrapolate a confident transition outside observed support.
        # Mean shrinkage is deterministic and applied before all risk functionals.
        mean=means[i] if not ood else .5*means[i]
        samples=mean+residual
        # Cumulative log-return path shares a joint residual draw. Bound
        # numerical exponentiation, expose tails as empirical not guarantees.
        paths=np.expm1(np.clip(samples[:,:3]*r.origin_scale,-20,20))
        end=paths[:,2]
        p=(np.count_nonzero(end>0)+1)/(len(end)+2)
        q=np.quantile(paths,[.05,.5,.95],axis=0)
        outputs.append({"symbol":r.symbol,"date":r.date,"p":float(p),
            "scenario":{"semantics":"observational_neural_transition_not_causal",
                        "hypotheses":explanations[(r.symbol,r.date)],
                        "architecture":dynamic["mode"] if dynamic is not None else "reference",
                        "training_window":dynamic["window"] if dynamic is not None else None,
                        "residual_regime":regime if regime in state.get("residual_pools",{}) else "pooled",
                        "out_of_distribution":ood,"memory":memory,
                        "samples":len(end),"return_path_quantiles":{"p05":q[0].tolist(),"p50":q[1].tolist(),"p95":q[2].tolist()},
                        "expected_return":float(end.mean()),"p_loss_3pct":float((end<=-.03).mean()),
                        "p_gain_3pct":float((end>=.03).mean()),
                        "expected_log_volume_change":float(samples[:,3].mean()),
                        "expected_log_volatility_ratio":float(samples[:,4].mean())}})
    return pd.DataFrame(outputs)
