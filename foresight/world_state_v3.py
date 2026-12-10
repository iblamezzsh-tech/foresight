"""Section 03 V3: strictly trailing structural features and diagnostics.

V2 stays immutable for old model replay. Fixed factor identities prevent
future-dependent selection. All state scores are descriptive, not forecasts.
"""
from __future__ import annotations
import hashlib
import json
import numpy as np
import pandas as pd
from .world_state import COLUMNS as V2_COLUMNS, contract as v2_contract

VERSION=3
MARKER="ws_v3_factor_beta_equity"
EPS=1e-12
FACTORS=("equity","duration","credit")
MARKET=("SPY","TLT","HYG","QQQ","IWM","SMH","XLE","XLF","XLV")
SPECS={
    "factor_beta_equity":("factor",61),"factor_beta_duration":("factor",61),
    "factor_beta_credit":("factor",61),"factor_residual":("factor",61),
    "factor_residual_z":("factor",81),"factor_r2":("factor",61),
    "factor_coverage":("factor",61),"factor_condition":("factor",61),
    "correlation_concentration":("systemic",61),"correlation_mean":("systemic",61),
    "correlation_change":("systemic",81),"correlation_coverage":("systemic",61),
    "tail_expected_shortfall":("pattern",61),"upside_downside_ratio":("pattern",61),
    "volatility_of_volatility":("pattern",81),"variance_ratio5":("pattern",65),
    "drawdown_duration60":("pattern",60),"shock3_standardized":("pattern",65),
    "volume_drought":("liquidity",61),"zero_volume_share20":("liquidity",20),
    "trend_direction":("state",21),"stress_percentile":("state",81),
    "stress_jump":("state",81),"breadth_coverage":("universe",21),
    "peer_relative20":("universe",21),"peer_breadth":("universe",21),
    "state_input_coverage":("quality",81),"reference_source":("quality",1),
    "nonoverlap_up_rate":("temporal",121),"nonoverlap_sample_count":("temporal",121),
    "return_ewm_ratio":("temporal",None)
}
COLUMNS=tuple("ws_v3_"+name for name in SPECS)
ALL_COLUMNS=tuple(V2_COLUMNS)+COLUMNS

def contract():
    legacy=v2_contract()
    features=[{"name":"ws_v3_"+name,"family":family,"lookback_sessions":lookback,
               "availability":"completed_session_close","missing_policy":"nan",
               "source":"explicit_context_and_target" if family in ("factor","systemic") else "target_and_state_panel",
               "version":VERSION} for name,(family,lookback) in SPECS.items()]
    payload={"version":VERSION,"base_contract_sha256":legacy["sha256"],
             "features":legacy["features"]+features,"factor_identities":list(FACTORS),
             "ridge_penalty":.10,"factor_minimum":60,"source_certified":False,
             "lookback_note":"None denotes recursive history; horizon-dependent windows use up to 121 observations"}
    return {**payload,"sha256":hashlib.sha256(json.dumps(payload,sort_keys=True,separators=(",",":")).encode()).hexdigest()}

def schema_version(cols):
    if MARKER in cols:return 3
    if "ws_v2_breadth" in cols:return 2
    return 1

def safe_div(a,b):
    return a/b.where(b.abs()>EPS)

def context_matrix(context):
    if context.empty:return pd.DataFrame(columns=MARKET,index=pd.DatetimeIndex([]),dtype=float)
    close=context.assign(symbol=context.symbol.str.removeprefix("CTX:")).pivot(index="date",columns="symbol",values="close")
    # Compute per instrument on the observed union calendar; a missing bar
    # invalidates its adjacent return rather than silently spanning sessions.
    return close.sort_index().reindex(columns=MARKET).pct_change(fill_method=None)

def _ridge(r, factors):
    """Prior 60 aligned complete rows, standardized ridge, current residual.

    A fixed 3-factor design and positive ridge ensure well-conditioned solves.
    Uses batched rolling moments, not a per-row model fitting library.
    """
    x=factors.copy()
    x.columns=list(FACTORS)
    joint=pd.concat([r.rename("y"),x],axis=1)
    good=joint.notna().all(axis=1)
    z=joint.where(good,axis=0).shift(1)
    roll=z.rolling(60,min_periods=60)
    mean=roll.mean()
    var=roll.var()
    n=len(z)
    result=pd.DataFrame(np.nan,index=r.index,columns=["factor_beta_"+s for s in FACTORS]+
                        ["factor_residual","factor_r2","factor_coverage","factor_condition"])
    result["factor_coverage"]=good.shift(1,fill_value=False).rolling(60,min_periods=60).mean()
    valid=(var[list(FACTORS)]>EPS).all(axis=1)&(var.y>EPS)
    ids=np.flatnonzero(valid.to_numpy())
    if not len(ids):return result
    std=np.sqrt(var.loc[:,list(FACTORS)].to_numpy()[ids])
    cov=np.zeros((len(ids),3,3)); cross=np.zeros((len(ids),3))
    for i,a in enumerate(FACTORS):
        cross[:,i]=z[a].rolling(60).cov(z.y).to_numpy()[ids]/std[:,i]
        for j,b in enumerate(FACTORS):
            cov[:,i,j]=z[a].rolling(60).cov(z[b]).to_numpy()[ids]/(std[:,i]*std[:,j])
    cov=(cov+cov.transpose(0,2,1))/2
    ridge=cov+.10*np.eye(3)[None,:,:]
    coef=np.linalg.solve(ridge,cross[...,None])[...,0]
    beta=coef/std
    fitted=mean.y.to_numpy()[ids]+np.sum((x.to_numpy()[ids]-mean[list(FACTORS)].to_numpy()[ids])*beta,axis=1)
    explained=2*np.sum(coef*cross,axis=1)-np.einsum("bi,bij,bj->b",coef,cov,coef)
    result.iloc[ids,:3]=beta
    result.iloc[ids,result.columns.get_loc("factor_residual")]=r.to_numpy()[ids]-fitted
    result.iloc[ids,result.columns.get_loc("factor_r2")]=np.clip(explained/var.y.to_numpy()[ids],0,1)
    result.iloc[ids,result.columns.get_loc("factor_condition")]=np.linalg.cond(ridge)
    return result

def systemic(matrix):
    # A fixed four-instrument equity/credit/duration panel. Complete-window
    # policy is deliberate: changing asset coverage cannot masquerade as drift.
    names=["SPY","QQQ","TLT","HYG"]
    x=matrix[names]
    out=pd.DataFrame(np.nan,index=x.index,columns=["correlation_concentration","correlation_mean","correlation_change","correlation_coverage"])
    good=x.notna().all(axis=1)
    out["correlation_coverage"]=good.rolling(60,min_periods=60).mean()
    arr=x.to_numpy()
    for i in range(59,len(arr)):
        w=arr[i-59:i+1]
        if not np.isfinite(w).all() or np.any(w.std(axis=0)<=EPS):continue
        corr=np.corrcoef(w,rowvar=False)
        # 10% shrink towards identity; normalized dominant eigenvalue.
        corr=.9*corr+.1*np.eye(len(names))
        out.iloc[i,0]=np.linalg.eigvalsh(corr)[-1]/len(names)
        out.iloc[i,1]=np.abs(corr[np.triu_indices(len(names),1)]).mean()
    out["correlation_change"]=out.correlation_mean-out.correlation_mean.shift(20)
    return out

def build(frame,context,horizon):
    if not isinstance(horizon,int) or not 1<=horizon<=60:raise ValueError("Invalid horizon")
    if frame.empty or frame.duplicated(["symbol","date"]).any():raise ValueError("Invalid world-state keys")
    out=frame.sort_values(["symbol","date"]).reset_index(drop=True)
    values=pd.DataFrame(np.nan,index=out.index,columns=COLUMNS)
    def put(name,v):values["ws_v3_"+name]=v
    g=out.groupby("symbol",sort=False)
    roll=lambda c,n,fn:g[c].transform(lambda x:getattr(x.rolling(n),fn)())
    put("tail_expected_shortfall",g.ret1.transform(lambda x:x.rolling(60).apply(lambda a:np.sort(a)[:3].mean(),raw=True)))
    up=g.ret1.transform(lambda x:np.sqrt(x.clip(lower=0).pow(2).rolling(60).mean()))
    down=g.ret1.transform(lambda x:np.sqrt(x.clip(upper=0).pow(2).rolling(60).mean()))
    put("upside_downside_ratio",safe_div(up,down))
    put("volatility_of_volatility",roll("vol20",60,"std"))
    # Variance ratio in log-return units (overlapping estimator, descriptive).
    log=np.log1p(out.ret1)
    log5=log.groupby(out.symbol).transform(lambda x:x.rolling(5).sum())
    var5=log5.groupby(out.symbol).transform(lambda x:x.rolling(60).var())
    var1=log.groupby(out.symbol).transform(lambda x:x.rolling(60).var())
    put("variance_ratio5",safe_div(var5,5*var1))
    put("drawdown_duration60",g.close.transform(lambda x:x.rolling(60).apply(lambda a:len(a)-1-np.flatnonzero(a==a.max())[-1],raw=True)))
    prior3=g.ret3.transform(lambda x:x.shift(3).rolling(60).std())
    prior_mean=g.ret3.transform(lambda x:x.shift(3).rolling(60).mean())
    put("shock3_standardized",safe_div(out.ret3-prior_mean,prior3))
    volbase=g.volume.transform(lambda x:x.shift(1).rolling(60).median())
    put("volume_drought",safe_div(out.volume,volbase))
    put("zero_volume_share20",(out.volume==0).astype(float).groupby(out.symbol).transform(lambda x:x.rolling(20).mean()))
    put("return_ewm_ratio",safe_div(out.ws_v2_return_ewm8-out.ws_v2_return_ewm32,out.ws_v2_vol_ewm16))
    # Count nonoverlapping, already matured horizon intervals relative to each
    # origin; use trailing 120 sessions, no future labels or independence claim.
    past=g.close.pct_change(horizon,fill_method=None)
    hist=pd.concat([past.groupby(out.symbol).shift(i*horizon) for i in range(max(2,120//horizon))],axis=1)
    count=hist.notna().sum(axis=1)
    put("nonoverlap_sample_count",count.astype(float))
    put("nonoverlap_up_rate",((hist.gt(0).sum(axis=1)+1)/(count+2)).where(count>=max(2,min(10,120//horizon))))
    matrix=context_matrix(context)
    factor=pd.DataFrame({"equity":matrix.SPY,"duration":matrix.TLT,"credit":matrix.HYG-matrix.TLT})
    for _,idx in g.groups.items():
        dates=out.loc[idx,"date"]
        aligned=factor.reindex(pd.DatetimeIndex(dates)).set_axis(idx)
        data=_ridge(out.loc[idx,"ret1"],aligned)
        residual=data.factor_residual
        prior=residual.shift(1).rolling(20)
        data["factor_residual_z"]=safe_div(residual-prior.mean(),prior.std())
        for name in data:values.loc[idx,"ws_v3_"+name]=data[name].to_numpy()
    sys=systemic(matrix)
    for name in sys:put(name,out.date.map(sys[name]))
    # Reference source is observable at each date: 0=universe proxy,
    # 1=SPY/QQQ latched, even when that instrument subsequently goes missing.
    present=context.loc[context.symbol.isin(["CTX:SPY","CTX:QQQ"]),"date"]
    source=(out.date>=present.min()).astype(float) if not present.empty else pd.Series(0.,index=out.index)
    # V2 latches on target dates; avoid context-only history affecting V3 keys.
    if not present.empty:
        first=present[present.isin(out.date)]
        source=(out.date>=first.min()).astype(float) if not first.empty else pd.Series(0.,index=out.index)
    put("reference_source",source)
    put("trend_direction",out.ws_v2_trend_score)
    # Date-level stress percentile, prior empirical distribution only.
    days=out.drop_duplicates("date").set_index("date").sort_index()
    stress=days.ws_v2_stress_score
    pct=stress.rolling(61,min_periods=31).apply(lambda a:np.mean(a[:-1][np.isfinite(a[:-1])]<=a[-1]) if np.isfinite(a[-1]) else np.nan,raw=True)
    put("stress_percentile",out.date.map(pct))
    put("stress_jump",out.date.map(stress-stress.shift(1)))
    d=out.groupby("date")
    valid=d.ret20.transform("count"); total=d.ret20.transform("size")
    put("breadth_coverage",valid/total)
    put("peer_relative20",out.ret20-out.ws_v2_peer_ret20)
    ups=(out.ret20>0).astype(float).where(out.ret20.notna())
    peers=valid-out.ret20.notna().astype(int)
    put("peer_breadth",safe_div(ups.groupby(out.date).transform("sum")-ups.fillna(0),peers).where(peers>=2))
    inputs=["ws_v2_trend_score","ws_v2_stress_score","ws_v2_regime_entropy","ws_v2_breadth"]
    put("state_input_coverage",out[inputs].notna().mean(axis=1))
    return pd.concat([out,values.replace([np.inf,-np.inf],np.nan)],axis=1),list(COLUMNS)

def profile(frame,columns=ALL_COLUMNS):
    """Training-only empirical distribution and missingness, no label input."""
    result={}
    for c in columns:
        x=frame[c].replace([np.inf,-np.inf],np.nan).dropna().to_numpy()
        if len(x)<30:continue
        edges=np.unique(np.quantile(x,np.arange(1,10)/10))
        edges=edges[(edges>x.min())&(edges<x.max())]
        if not len(edges):continue
        counts=np.histogram(x,bins=np.r_[-np.inf,edges,np.inf])[0]
        result[c]={"edges":edges.tolist(),"counts":counts.tolist(),
                   "missing":float(1-len(x)/len(frame)),"n":int(len(x))}
    return result

def drift(reference,frame):
    """PSI with training-frozen bins, additive half-count smoothing."""
    result={}
    for c,p in reference.items():
        x=frame[c].replace([np.inf,-np.inf],np.nan).dropna().to_numpy()
        score=None
        if len(x)>=20:
            a=np.asarray(p["counts"],float)+.5
            b=np.histogram(x,bins=np.r_[-np.inf,p["edges"],np.inf])[0]+.5
            a/=a.sum();b/=b.sum()
            score=float(np.sum((b-a)*np.log(b/a)))
        result[c]={"psi":score,"missing_delta":float(1-len(x)/max(1,len(frame))-p["missing"]),"n":len(x)}
    return result

def select(frame,cols):
    """Train-only coverage across chronological blocks and redundancy filter."""
    date=frame.date
    blocks=np.array_split(np.sort(date.unique()),3)
    candidates=[]
    for c in cols:
        if c.startswith("seq_"):continue
        x=frame[c].replace([np.inf,-np.inf],np.nan)
        if x.nunique(dropna=True)<2:continue
        threshold=.6 if c.startswith(("ws_v2_","ws_v3_")) else .1
        if x.notna().mean()<threshold:continue
        if any(len(b) and x[date.isin(b)].notna().mean()<threshold for b in blocks):continue
        candidates.append(c)
    corr=frame[candidates].corr(min_periods=50).abs()
    keep=[]
    for c in candidates:
        if not any(corr.loc[c,k]>.995 for k in keep):keep.append(c)
    if not keep:raise ValueError("No stable training features")
    return keep
