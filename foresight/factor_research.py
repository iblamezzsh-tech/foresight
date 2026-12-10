"""Three-session conditional market/stock probability experiment.

Factorize P(stock up) over the two possible future market-direction states.
Future market direction is a training label only, never a forecast feature.
No target-universe cross-sectional statistics: held-out symbols do not
influence training features. All parameter selection precedes the test.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from .prediction import clipped, evaluate, paired_block_ci
from .sessions import validate_sessions
from .stacking import date_weights, weighted_loss
from .evaluation import date_scores

HORIZON=3
MARKET_COLS=["m_ret1","m_ret3","m_ret5","m_ret20","m_vol20","m_vol_ratio"]
STOCK_COLS=["s_ret1","s_ret3","s_ret5","s_ret20","s_vol20","s_vol_ratio",
            "beta60","resid1","resid3","resid20","resid_vol20","volume_z20",
            "overnight","intraday","range_pct","trailing_frequency"]
COLS=MARKET_COLS+STOCK_COLS

def price_features(g,prefix):
    g=g.sort_values("date").copy()
    for lag in (1,3,5,20):
        g[f"{prefix}_ret{lag}"]=g.close.pct_change(lag,fill_method=None)
    r=g[f"{prefix}_ret1"]
    g[f"{prefix}_vol20"]=r.rolling(20).std()
    g[f"{prefix}_vol_ratio"]=r.rolling(5).std()/g[f"{prefix}_vol20"].replace(0,np.nan)
    future=g.close.shift(-HORIZON)
    g["label_end"]=g.date.shift(-HORIZON)
    g["target"]=(future>g.close).astype(float).where(future.notna())
    return g

def factor_panel(prices,market_symbol="QQQ"):
    prices=prices.copy()
    prices.date=pd.to_datetime(prices.date)
    if not np.isfinite(prices[["close","volume"]]).all().all() or (prices.close<=0).any() or (prices.volume<0).any():
        raise ValueError("Invalid prices")
    validate_sessions(prices)
    from .observations import validate_bars
    prices=validate_bars(prices)
    m=price_features(prices.loc[prices.symbol==market_symbol],"m")
    if m.empty: raise ValueError("Required market reference missing")
    m=m[["date","label_end","target"]+MARKET_COLS].rename(columns={"label_end":"market_label_end","target":"market_target"})
    parts=[]
    for symbol,raw in prices.loc[prices.symbol!=market_symbol].groupby("symbol",sort=True):
        g=price_features(raw,"s").merge(m,on="date",how="left",validate="one_to_one")
        r=g.s_ret1; market=g.m_ret1
        beta=r.rolling(60).cov(market)/market.rolling(60).var().replace(0,np.nan)
        # The previous day's beta is used for residuals, so it cannot absorb today's shock.
        g["beta60"]=beta.clip(-3,5)
        resid=r-beta.shift(1).clip(-3,5)*market
        g["resid1"]=resid
        g["resid3"]=resid.rolling(3).sum()
        g["resid20"]=resid.rolling(20).sum()
        g["resid_vol20"]=resid.rolling(20).std()
        g["volume_z20"]=(g.volume-g.volume.rolling(20).mean())/g.volume.rolling(20).std().replace(0,np.nan)
        trailing=g.close.pct_change(HORIZON,fill_method=None)
        up=(trailing>0).astype(float).where(trailing.notna())
        g["trailing_frequency"]=(up.rolling(60,min_periods=30).sum()+5)/(up.rolling(60,min_periods=30).count()+10)
        g["overnight"]=g.open/g.close.shift(1)-1 if "open" in g else np.nan
        g["intraday"]=g.close/g.open-1 if "open" in g else np.nan
        g["range_pct"]=(g.high-g.low)/g.open if "open" in g else np.nan
        # Explicitly reject mismatched maturity for any labeled stock observation.
        labeled=g.label_end.notna()
        if (g.loc[labeled,"label_end"]!=g.loc[labeled,"market_label_end"]).any():
            raise ValueError("Stock/market session maturity mismatch")
        parts.append(g)
    if not parts: raise ValueError("No target stocks")
    return pd.concat(parts,ignore_index=True).replace([np.inf,-np.inf],np.nan)

def split(frame,train_symbols,test_symbols,development_start,test_start):
    if set(train_symbols)&set(test_symbols): raise ValueError("Holdout symbols overlap training")
    d=pd.Timestamp(development_start); t=pd.Timestamp(test_start)
    if d>=t: raise ValueError("Invalid date boundaries")
    clean=frame.dropna(subset=["beta60","resid_vol20","market_target","target","label_end"])
    train=clean.loc[clean.symbol.isin(train_symbols)&(clean.date<d)&(clean.label_end<d)]
    dev=clean.loc[clean.symbol.isin(train_symbols)&(clean.date>=d)&(clean.label_end<t)]
    test=clean.loc[clean.symbol.isin(test_symbols)&(clean.date>=t)]
    for name,part,minimum in (("train",train,250),("development",dev,100),("test",test,100)):
        if part.date.nunique()<minimum or part.target.nunique()!=2 or part.market_target.nunique()!=2:
            raise ValueError("Insufficient "+name+" dates/classes")
    return train,dev,test

def fit_lr(frame,cols,target,C):
    model=make_pipeline(SimpleImputer(strategy="median",keep_empty_features=True),
                         StandardScaler(),LogisticRegression(C=C,max_iter=1000,random_state=42))
    w=date_weights(frame)*len(frame)
    model.fit(frame[cols],frame[target].astype(int),logisticregression__sample_weight=w)
    return model

def fit_candidate(train):
    market=train.drop_duplicates("date")
    if market.market_target.nunique()!=2: raise ValueError("Missing market outcome class")
    return {"market":fit_lr(market,MARKET_COLS,"market_target",.02),
            "conditional":fit_lr(train,COLS+["market_target"],"target",.02),
            "direct":fit_lr(train,COLS,"target",.02),
            "momentum":fit_lr(train,["s_ret5","s_ret20","s_vol20"],"target",.1),
            "prior":float(np.sum(date_weights(train)*train.target.to_numpy()))}

def marginalize(p_market,p_up,p_down):
    return clipped(np.asarray(p_market)*np.asarray(p_up)+(1-np.asarray(p_market))*np.asarray(p_down))

def predictions(state,frame):
    p_market=clipped(state["market"].predict_proba(frame[MARKET_COLS])[:,1])
    # Overwrite the outcome column in BOTH hypothetical states, independent of actual future outcomes.
    up=state["conditional"].predict_proba(frame.assign(market_target=1)[COLS+["market_target"]])[:,1]
    down=state["conditional"].predict_proba(frame.assign(market_target=0)[COLS+["market_target"]])[:,1]
    n=len(frame)
    return {"factor":marginalize(p_market,up,down),
            "direct":clipped(state["direct"].predict_proba(frame[COLS])[:,1]),
            "momentum":clipped(state["momentum"].predict_proba(frame[["s_ret5","s_ret20","s_vol20"]])[:,1]),
            "neutral":np.full(n,.5),"historical":np.full(n,state["prior"]),
            "trailing_frequency":clipped(frame.trailing_frequency.fillna(state["prior"]).to_numpy())}

def choose(dev,pred):
    y=dev.target.to_numpy(); w=date_weights(dev)
    # Fixed candidate library. Neutral is an actual choice, not just a benchmark.
    options={"neutral":{"neutral":1.},"historical":{"historical":1.},"direct":{"direct":1.},
             "momentum":{"momentum":1.},"trailing_frequency":{"trailing_frequency":1.},
             "factor":{"factor":1.},"factor_half":{"factor":.5,"neutral":.5},
             "factor_quarter":{"factor":.25,"neutral":.75},
             "factor_direct":{"factor":.5,"direct":.5}}
    scores={k:weighted_loss(y,mix(pred,v),w) for k,v in options.items()}
    best=min(options,key=lambda k:(scores[k]+(.001 if len(options[k])>1 else 0),k))
    return options[best],scores

def mix(pred,weights):
    return clipped(sum(pred[k]*v for k,v in weights.items()))

def experiment(frame,train_symbols,test_symbols,development_start,test_start):
    with threadpool_limits(limits=1):
        train,dev,test=split(frame,train_symbols,test_symbols,development_start,test_start)
        state=fit_candidate(train)
        selected,dev_scores=choose(dev,predictions(state,dev))
        pred=predictions(state,test)
        p=mix(pred,selected)
        scores={k:{**evaluate(test.target,v),**date_scores(test,v)} for k,v in pred.items()}
        selected_scores={**evaluate(test.target,p),**date_scores(test,p)}
        names=("neutral","historical","momentum","trailing_frequency","direct")
        comparisons={k:paired_block_ci(test,p,pred[k],HORIZON,replicates=2000,alpha=.05/len(names)) for k in names}
        passed=all(comparisons[k]["ci95"] is not None and comparisons[k]["ci95"][1]<0 and
                   selected_scores["date_log_loss"]<scores[k]["date_log_loss"] and
                   selected_scores["date_brier"]<scores[k]["date_brier"] for k in names)
        return {"horizon":HORIZON,"train_symbols":sorted(train_symbols),"test_symbols":sorted(test_symbols),
                "train_rows":len(train),"development_rows":len(dev),"test_rows":len(test),
                "test_dates":int(test.date.nunique()),"train_label_end":train.label_end.max().date().isoformat(),
                "development_label_end":dev.label_end.max().date().isoformat(),"test_start":test.date.min().date().isoformat(),
                "test_end":test.label_end.max().date().isoformat(),"selection":selected,"development_log_loss":dev_scores,
                "metrics":selected_scores,"experts":scores,"paired_brier":comparisons,
                "statistical_gate":bool(passed),"status":"research_only",
                "limitations":["Unseen selected survivor symbols, not a point-in-time universe.",
                               "2026 market period already used on other stocks; not fresh temporal evidence.",
                               "No prospective outcome or transaction-cost evaluation."]}
