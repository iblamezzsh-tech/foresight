"""Versioned, close-time world-state features. No target/label inputs.

All windows are trailing; reference instruments are explicit. Scores and
filtered state weights are descriptive, not calibrated event probabilities.
Missing evidence stays missing. Daily inputs do not certify source vintages.
"""
from __future__ import annotations
from dataclasses import dataclass, asdict
import hashlib
import json
import numpy as np
import pandas as pd

VERSION = 2
MARKER = "ws_v2_breadth"
STATES = ("uptrend", "downtrend", "range", "volatile", "recovery")
EPS = 1e-12
REFERENCES = ("SPY", "QQQ", "IWM", "TLT", "HYG", "SMH", "XLE", "XLF", "XLV")

@dataclass(frozen=True)
class Feature:
    name: str
    family: str
    lookback: int
    source: str
    availability: str = "completed_session_close"
    missing_policy: str = "nan"
    version: int = VERSION

def specs():
    groups = {
        "pattern": {"downside_rms20":20,"shock1_prior":21,"shock3_prior":23,
                    "volume_surprise20":21,"volatility_60":61,"volatility_ratio20_60":61,
                    "trend_efficiency20":21,"return_kurtosis60":61,
                    "tail_loss60":61,"sign_entropy20":21,"change_score20":41,
                    "liquidity_proxy20":21,"horizon_effective_n60":120},
        "universe": {"breadth":20,"peer_ret20":20,"peer_count":20,"dispersion20":20,
                     "universe_count":20},
        "cross_asset": {"reference_ret20":21,"reference_vol20":21,"reference_coverage":2,
                        "beta60":62,"residual1":62,"correlation60":61,
                        "correlation_shift":61,"credit_duration":6,"small_large":6,
                        "sector_rotation":6,"sector_dispersion":6,
                        "equity_bond_corr60":61,"risk_asset_corr60":61},
        "regime": {"trend_score":81,"stress_score":81,"regime_entropy":81,
                   "state_confidence":81,"state_age":81,"transition_risk":81,
                   **{"p_"+s:81 for s in STATES}},
        "temporal": {"return_ewm8":25,"return_ewm32":97,"vol_ewm16":49,
                     "momentum_acceleration":21}
    }
    return tuple(Feature("ws_v2_"+n,f,w,{"cross_asset":"explicit_context_and_target",
        "universe":"observed_target_universe","regime":"reference_or_observed_universe"}.get(f,"target_bars"))
        for f,items in groups.items() for n,w in items.items())

CONTRACT = specs()
COLUMNS = tuple(s.name for s in CONTRACT)

def contract():
    payload=[asdict(s) for s in CONTRACT]
    return {"version":VERSION,"features":payload,
            "sha256":hashlib.sha256(json.dumps(payload,sort_keys=True,separators=(",",":")).encode()).hexdigest()}

def div(a,b):
    return a / b.where(b.abs()>EPS)

def robust_z(x,window=60,minimum=30):
    # Benchmark uses prior observations only. IQR scaling is robust to spikes.
    prev=x.shift(1).rolling(window,min_periods=minimum)
    return div(x-prev.median(),(prev.quantile(.75)-prev.quantile(.25))/1.349).clip(-8,8)

def _state_filter(trend,stress,rebound):
    rows=[]; prev=None; last=None; age=0
    # Persistence is a fixed research prior, not a fitted transition matrix.
    k=len(STATES); transition=np.full((k,k),.10/(k-1))
    np.fill_diagonal(transition,.90)
    for t,s,r in zip(trend,stress,rebound):
        if not np.isfinite([t,s,r]).all():
            rows.append([np.nan]*(k+4)+["unknown"]);prev=None;last=None;age=0
            continue
        logits=np.array([t-.35*max(s,0),-t-.35*max(s,0),
                         .8-abs(t)-.35*max(s,0),s-.15*abs(t),
                         r-.35*abs(t)-.2*max(s,0)])
        likelihood=np.exp(logits-logits.max())
        prior=np.full(k,1/k) if prev is None else prev@transition
        p=prior*likelihood;p/=p.sum()
        state=STATES[int(p.argmax())]
        entropy=float(-np.sum(p*np.log(np.maximum(p,EPS)))/np.log(k))
        change=np.nan if prev is None else float(1-np.minimum(prev,p).sum())
        age=age+1 if state==last else 1
        rows.append([*p,entropy,float(p.max()),float(age),change,state])
        prev=p;last=state
    return pd.DataFrame(rows,index=trend.index,columns=[*["p_"+s for s in STATES],
        "regime_entropy","state_confidence","state_age","transition_risk","regime"])

def build(frame, context, horizon):
    """Return a stable numeric schema, preserving row keys and label columns.

    Requires an ordered, validated close-time legacy feature panel. Context
    instrument selection never depends on future returns or future coverage.
    """
    if not 1<=horizon<=60: raise ValueError("Invalid horizon")
    if frame.empty or frame.duplicated(["symbol","date"]).any():
        raise ValueError("Empty or duplicate world-state keys")
    out=frame.sort_values(["symbol","date"]).reset_index(drop=True).copy()
    if context.duplicated(["symbol","date"]).any(): raise ValueError("Duplicate context keys")
    values=pd.DataFrame(index=out.index,columns=COLUMNS,dtype=float)
    def put(name,x): values["ws_v2_"+name]=x
    # Per-symbol trailing features (no use of future_return or target).
    g=out.groupby("symbol",sort=False)
    rolling=lambda c,n,fn:g[c].transform(lambda x:getattr(x.rolling(n),fn)())
    previous_vol=g.ret1.transform(lambda x:x.shift(1).rolling(20).std())
    put("downside_rms20",g.ret1.transform(lambda x:np.sqrt(x.clip(upper=0).pow(2).rolling(20).mean())))
    put("shock1_prior",div(out.ret1,previous_vol))
    prior3=g.ret3.transform(lambda x:x.shift(3).rolling(20).std())
    put("shock3_prior",div(out.ret3,prior3))
    vm=g.volume.transform(lambda x:x.shift(1).rolling(20).mean())
    vs=g.volume.transform(lambda x:x.shift(1).rolling(20).std())
    put("volume_surprise20",div(out.volume-vm,vs))
    vol60=rolling("ret1",60,"std")
    put("volatility_60",vol60);put("volatility_ratio20_60",div(out.vol20,vol60))
    path=g.ret1.transform(lambda x:np.log1p(x).abs().rolling(20).sum())
    put("trend_efficiency20",div(np.log1p(out.ret20).abs(),path).clip(0,1))
    put("return_kurtosis60",rolling("ret1",60,"kurt"))
    put("tail_loss60",g.ret1.transform(lambda x:x.rolling(60).quantile(.05)))
    up=(out.ret1>0).astype(float).where(out.ret1.notna())
    frac=up.groupby(out.symbol).transform(lambda x:x.rolling(20).mean())
    put("sign_entropy20",-(frac*np.log2(frac.clip(lower=EPS))+(1-frac)*np.log2((1-frac).clip(lower=EPS))))
    mean=g.ret1.transform(lambda x:x.rolling(20).mean())
    old=g.ret1.transform(lambda x:x.shift(20).rolling(20).mean())
    put("change_score20",div(mean-old,vol60)*np.sqrt(20))
    # Relative-volume liquidity proxy is scale invariant, not dollar liquidity.
    relvol=div(out.volume,g.volume.transform(lambda x:x.shift(1).rolling(20).mean()))
    proxy=div(out.ret1.abs(),relvol)
    put("liquidity_proxy20",proxy.groupby(out.symbol).transform(lambda x:x.rolling(20,min_periods=15).median()))
    count=g.ret1.transform(lambda x:x.rolling(60,min_periods=30).count())
    put("horizon_effective_n60",np.floor(count/horizon))
    for span,name in ((8,"return_ewm8"),(32,"return_ewm32")):
        put(name,g.ret1.transform(lambda x:x.ewm(span=span,min_periods=span,adjust=False).mean()))
    put("vol_ewm16",g.ret1.transform(lambda x:x.ewm(span=16,min_periods=16,adjust=False).std()))
    put("momentum_acceleration",out.ret5-out.ret20/4)
    # Observed universe is explicitly NOT a point-in-time index membership feed.
    # Leave-one-out peers, minimum two peers; no future symbol count.
    d=out.groupby("date",sort=True)
    valid=d.ret20.transform("count")
    total=d.ret20.transform("sum")
    n=valid-out.ret20.notna().astype(int)
    put("peer_count",n.astype(float))
    put("peer_ret20",div(total-out.ret20.fillna(0),n.astype(float)).where(n>=2))
    put("universe_count",valid.astype(float))
    breadth=(out.ret20>0).astype(float).where(out.ret20.notna())
    put("breadth",breadth.groupby(out.date).transform("mean").where(valid>=3))
    put("dispersion20",d.ret20.transform("std").where(valid>=3))
    days=pd.DatetimeIndex(sorted(out.date.unique()))
    # Explicit reference matrix, fixed schema, missing dates never forward filled.
    matrix=pd.DataFrame(index=days,columns=REFERENCES,dtype=float)
    closes=matrix.copy()
    for symbol,raw in context.groupby("symbol",sort=False):
        name=symbol.removeprefix("CTX:")
        if name not in REFERENCES: raise ValueError("Unsupported world-state context")
        s=raw.sort_values("date").set_index("date").close.astype(float)
        closes[name]=s.reindex(days)
        matrix[name]=s.pct_change(fill_method=None).reindex(days)
    # A missing latched instrument remains missing.
    # Latch to the first observed reference; simultaneous starts prefer SPY.
    # Never switch later or let a future instrument change earlier rows.
    available=closes[["SPY","QQQ"]].notna()
    first=available.any(axis=1)
    reference=None
    if first.any():
        start=first[first].index[0]
        reference="SPY" if available.loc[start,"SPY"] else "QQQ"
    seen=first.cummax()
    reference_ret=matrix[reference].where(seen) if reference else pd.Series(np.nan,index=days)
    reference_close=closes[reference].where(seen) if reference else pd.Series(np.nan,index=days)
    ref20=reference_close.pct_change(20,fill_method=None)
    refvol=reference_ret.rolling(20).std()
    def day(name,x): put(name,out.date.map(x))
    day("reference_ret20",ref20);day("reference_vol20",refvol)
    day("reference_coverage",matrix.notna().sum(axis=1)/len(REFERENCES))
    # Pairwise beta and correlation use aligned same-session observations.
    for _,idx in out.groupby("symbol",sort=False).groups.items():
        r=out.loc[idx,"ret1"];m=out.loc[idx,"date"].map(reference_ret)
        cov=r.rolling(60,min_periods=60).cov(m)
        var=m.rolling(60,min_periods=60).var()
        beta=div(cov,var).clip(-5,5)
        corr=r.rolling(60,min_periods=60).corr(m).clip(-1,1)
        short=r.rolling(20,min_periods=20).corr(m).clip(-1,1)
        values.loc[idx,"ws_v2_beta60"]=beta.shift(1).to_numpy()
        values.loc[idx,"ws_v2_residual1"]=(r-beta.shift(1)*m).to_numpy()
        values.loc[idx,"ws_v2_correlation60"]=corr.to_numpy()
        values.loc[idx,"ws_v2_correlation_shift"]=(short-corr.shift(1)).to_numpy()
    ret5=closes.pct_change(5,fill_method=None)
    day("credit_duration",ret5.HYG-ret5.TLT)
    day("small_large",ret5.IWM-ret5.SPY)
    sector=ret5[["SMH","XLE","XLF","XLV"]]
    day("sector_rotation",(sector.max(axis=1)-sector.min(axis=1)).where(sector.count(axis=1)>=3))
    day("sector_dispersion",sector.std(axis=1).where(sector.count(axis=1)>=3))
    day("equity_bond_corr60",matrix.SPY.rolling(60).corr(matrix.TLT).clip(-1,1))
    day("risk_asset_corr60",matrix.SPY.rolling(60).corr(matrix.HYG).clip(-1,1))
    # Proxy only before an explicit reference has first been observed.
    count_by_day=d.ret20.count().reindex(days)
    proxy_trend=d.ret20.median().reindex(days).where(count_by_day>=3)
    proxy_risk=d.vol20.median().reindex(days).where(d.vol20.count().reindex(days)>=3)
    trend_raw=ref20.where(seen,proxy_trend)
    risk_raw=refvol.where(seen,proxy_risk)
    # Do not mix different benchmark histories across the first reference.
    segment=seen.astype(int)
    trend=div(trend_raw,risk_raw.groupby(segment).transform(lambda x:x.shift(1).rolling(60,min_periods=30).median())*np.sqrt(20)).clip(-8,8)
    stress=risk_raw.groupby(segment).transform(robust_z)
    rebound=trend_raw.groupby(segment).transform(lambda x:robust_z(x.diff(5)))
    day("trend_score",trend);day("stress_score",stress)
    state=_state_filter(trend,stress,rebound)
    for col in state.columns:
        if col!="regime":day(col,state[col])
    out["regime"]=out.date.map(state.regime).fillna("unknown")
    values=values.replace([np.inf,-np.inf],np.nan)
    return pd.concat([out,values],axis=1),list(COLUMNS)

def drift_reference(frame,columns=COLUMNS):
    """Fit training-only quantile reference; no labels."""
    result={}
    for c in columns:
        x=frame[c].replace([np.inf,-np.inf],np.nan).dropna()
        if len(x)<30:continue
        result[c]={"quantiles":x.quantile([.1,.25,.5,.75,.9]).tolist(),
                   "missing":float(1-len(x)/len(frame))}
    return result

def drift(reference,frame):
    """Quantile displacement (robust scale), missingness; not a p-value."""
    result={}
    for c,ref in reference.items():
        x=frame[c].replace([np.inf,-np.inf],np.nan).dropna()
        q=np.array(ref["quantiles"]);scale=q[3]-q[1]
        delta=None if len(x)<20 or scale<=EPS else float(np.mean(np.abs(x.quantile([.1,.25,.5,.75,.9]).to_numpy()-q))/scale)
        result[c]={"quantile_shift":delta,"missing_delta":float(1-len(x)/max(1,len(frame))-ref["missing"]),
                   "observations":len(x)}
    return result
