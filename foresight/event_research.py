"""Independent headline and event-response research; no pretrained text model."""
from __future__ import annotations
import re
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix,hstack
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits
from .factor_research import COLS
from .prediction import clipped,evaluate,paired_block_ci
from .evaluation import date_scores
from .stacking import date_weights,weighted_loss
from .sessions import sessions

TAGS={
 "earnings":r"\b(earnings|eps|quarterly|q[1-4]|revenue|profit|results)\b",
 "guidance":r"\b(guidance|outlook|forecast|expects|raises forecast|cuts forecast)\b",
 "analyst":r"\b(upgrades?|downgrades?|price target|initiates|outperform|underperform)\b",
 "capital":r"\b(dividend|buyback|repurchase|offering|stock split)\b",
 "corporate":r"\b(acquisition|merger|deal|agreement|partnership)\b",
 "legal":r"\b(lawsuit|investigation|regulatory|settlement|fda|recall)\b",
 "positive":r"\b(beats?|above estimates|raises guidance|upgrades?|approval)\b",
 "negative":r"\b(misses?|below estimates|cuts guidance|downgrades?|warning)\b"
}
EVENT_COLS=["news_count"]+["event_"+k for k in TAGS]
VEC=HashingVectorizer(n_features=4096,ngram_range=(1,2),alternate_sign=False,norm="l2",
                      stop_words="english",lowercase=True)

def align_news(raw,universe,start,end):
    """Strictly later exchange date than the UTC publication date.

    No external sentiment labels; no same-day text and no forward filling.
    Missing archive records do not certify that there were no news stories.
    """
    required={"ticker","article_date","article_headline"}
    if not required.issubset(raw): raise ValueError("Missing archive columns")
    n=raw[list(required)].copy()
    n["symbol"]=n.ticker.astype(str).str.upper()
    n=n.loc[n.symbol.isin(universe)].dropna(subset=["article_date","article_headline"])
    n["published"]=pd.to_datetime(n.article_date,utc=True,errors="raise")
    day=n.published.dt.tz_convert(None).dt.normalize()
    dates=sessions(pd.Timestamp(start)-pd.Timedelta(days=10),pd.Timestamp(end)+pd.Timedelta(days=10))
    pos=dates.searchsorted(day,side="right")
    valid=pos<len(dates)
    n=n.loc[valid].copy()
    n["date"]=dates[pos[valid]]
    n=n.loc[(n.date>=pd.Timestamp(start))&(n.date<=pd.Timestamp(end))]
    n["text"]=n.article_headline.astype(str).str.strip().str.lower()
    n=n.loc[n.text.str.len().between(3,1000)].drop_duplicates(["symbol","date","text"])
    n=n.sort_values(["symbol","date","published","text"])
    result=[]
    for (symbol,day),g in n.groupby(["symbol","date"],sort=True):
        titles=g.text.tolist()
        # Cap by deterministic order (first observed records); no future ranking.
        text=" ".join(titles[:40])
        r={"symbol":symbol,"date":day,"text":text,"news_count":min(len(titles),40)}
        r.update({"event_"+k:sum(bool(re.search(pattern,t)) for t in titles[:40])/min(len(titles),40)
                  for k,pattern in TAGS.items()})
        result.append(r)
    return pd.DataFrame(result,columns=["symbol","date","text"]+EVENT_COLS)

def merge_news(panel,news):
    f=panel.merge(news,on=["symbol","date"],how="left",validate="one_to_one")
    f["has_archive_news"]=f.text.notna()
    f["text"]=f.text.fillna("")
    f[EVENT_COLS]=f[EVENT_COLS].fillna(0.)
    f["regime"]=np.select([f.m_vol_ratio>1.25,f.m_ret20>.02,f.m_ret20<-.02],
                         ["volatile","up","down"],default="range")
    return f

def boundaries(frame,train_symbols,test_symbols,dev_start,test_start):
    if set(train_symbols)&set(test_symbols): raise ValueError("Overlapping universe")
    d,t=pd.Timestamp(dev_start),pd.Timestamp(test_start)
    if d>=t: raise ValueError("Invalid split")
    f=frame.dropna(subset=["target","label_end","beta60","m_vol20"])
    # Only rows where the archive actually contains a headline. This is
    # conditional event performance, not all-session forecasting skill.
    f=f.loc[f.has_archive_news]
    tr=f.loc[f.symbol.isin(train_symbols)&(f.date<d)&(f.label_end<d)]
    dev=f.loc[f.symbol.isin(train_symbols)&(f.date>=d)&(f.label_end<t)]
    test=f.loc[f.symbol.isin(test_symbols)&(f.date>=t)]
    for part in (tr,dev,test):
        if len(part)<100 or part.date.nunique()<50 or part.target.nunique()!=2:
            raise ValueError("Insufficient event observations/classes")
    return tr,dev,test

def numeric_fit(frame,cols):
    impute=SimpleImputer(strategy="median",keep_empty_features=True)
    scaler=StandardScaler()
    x=scaler.fit_transform(impute.fit_transform(frame[cols]))
    return impute,scaler,x

def numeric_predict(state,frame):
    imp,scale,cols=state
    return scale.transform(imp.transform(frame[cols]))

def train_model(x,frame,C):
    return LogisticRegression(C=C,max_iter=1000,random_state=42).fit(
        x,frame.target.astype(int),sample_weight=date_weights(frame)*len(frame))

def fit(train):
    im,sc,x=numeric_fit(train,COLS)
    ie,se,e=numeric_fit(train,COLS+EVENT_COLS)
    text=VEC.transform(train.text)
    joint=hstack([csr_matrix(e),text],format="csr")
    state={"numeric":(im,sc,COLS),"event":(ie,se,COLS+EVENT_COLS),
           "price":train_model(x,train,.02),"event_model":train_model(e,train,.02),
           "text_model":train_model(text,train,.1),"joint":train_model(joint,train,.02),
           "prior":float(np.sum(date_weights(train)*train.target.to_numpy()))}
    return state

def predict(state,frame):
    x=numeric_predict(state["numeric"],frame)
    e=numeric_predict(state["event"],frame)
    text=VEC.transform(frame.text)
    return {"neutral":np.full(len(frame),.5),
            "historical":np.full(len(frame),state["prior"]),
            "trailing_frequency":clipped(frame.trailing_frequency.fillna(state["prior"])),
            "price":clipped(state["price"].predict_proba(x)[:,1]),
            "event":clipped(state["event_model"].predict_proba(e)[:,1]),
            "text":clipped(state["text_model"].predict_proba(text)[:,1]),
            "joint":clipped(state["joint"].predict_proba(hstack([csr_matrix(e),text],format="csr"))[:,1])}

def policy_candidates(p):
    out=dict(p)
    for name in ("event","text","joint"):
        out[name+"_shrink"]=.5*p[name]+.5*p["neutral"]
        out[name+"_price"]=.5*p[name]+.5*p["price"]
    return out

def select_policy(dev,p):
    p=policy_candidates(p)
    def choose(f,idx):
        scores={k:weighted_loss(f.target.to_numpy(),v[idx],date_weights(f)) for k,v in p.items()}
        best=min(scores,key=lambda k:(scores[k]+(.001 if k not in ("neutral","historical","price","trailing_frequency") else 0),k))
        return best,scores
    global_name,scores=choose(dev,np.arange(len(dev)))
    local={}
    for name,idx in dev.groupby("regime").indices.items():
        part=dev.iloc[idx]
        if part.date.nunique()<60: continue
        best,ls=choose(part,idx)
        if ls[global_name]-ls[best]>.005: local[str(name)]=best
    return global_name,local,scores

def policy_predict(frame,p,global_name,local):
    p=policy_candidates(p)
    out=p[global_name].copy()
    for name,idx in frame.groupby("regime").indices.items():
        if name in local:
            out[idx]=.5*out[idx]+.5*p[local[name]][idx]
    return clipped(out)

def experiment(frame,train_symbols,test_symbols,dev_start,test_start):
    with threadpool_limits(limits=1):
        tr,dev,test=boundaries(frame,train_symbols,test_symbols,dev_start,test_start)
        state=fit(tr)
        g,local,scores=select_policy(dev,predict(state,dev))
        p=predict(state,test)
        final=policy_predict(test,p,g,local)
        result={name:{**evaluate(test.target,v),**date_scores(test,v)} for name,v in p.items()}
        result["selected"]={**evaluate(test.target,final),**date_scores(test,final)}
        comparisons={k:paired_block_ci(test,final,p[k],3,replicates=2000,alpha=.0125)
                     for k in ("neutral","historical","price","trailing_frequency")}
        gate=all(v["ci95"] is not None and v["ci95"][1]<0 and
                 result["selected"]["date_log_loss"]<result[k]["date_log_loss"] for k,v in comparisons.items())
        full=frame.loc[frame.symbol.isin(test_symbols)&(frame.date>=pd.Timestamp(test_start))&frame.target.notna()]
        return {"metrics":result,"selection":{"global":g,"regimes":local,"development_loss":scores},
                "train_rows":len(tr),"development_rows":len(dev),"test_rows":len(test),"test_dates":int(test.date.nunique()),
                "archive_coverage":float(len(test)/len(full)),
                "test_symbols":sorted(test.symbol.unique()),"test_start":test.date.min().date().isoformat(),
                "test_end":test.label_end.max().date().isoformat(),"paired_brier":comparisons,
                "statistical_gate":bool(gate),"status":"research_only"}
