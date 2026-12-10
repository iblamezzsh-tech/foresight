"""Independent headline learner, trained on observed-time snapshots and outcomes.

No pretrained language model, sentiment provider or retrospective backfill.
Raw titles are transformed locally using fixed hashed word/bigram features.
Only sparse numeric features and source identifiers are stored.
"""
from __future__ import annotations
from datetime import datetime,timezone
import hashlib
import json
import os
import tempfile
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.linear_model import LogisticRegression
from .sessions import origin_window_open, latest_completed, target_session

DIM=2048
MIN_DATES=100
MAX_ARTICLES=30
VECTOR=HashingVectorizer(n_features=DIM,ngram_range=(1,2),alternate_sign=False,norm="l2",
                         lowercase=True,stop_words="english")

def snapshot(symbol,articles,origin,now):
    now=pd.Timestamp(now)
    if now.tzinfo is None or not origin_window_open(origin,now):
        raise ValueError("News snapshot must be observed between close and next open")
    documents=[]; evidence=[]; seen=set()
    for a in articles[:MAX_ARTICLES]:
        c=a.get("content") or {}
        title=c.get("title")
        stamp=c.get("pubDate")
        if not isinstance(title,str) or not title.strip() or not stamp: continue
        try: published=pd.Timestamp(stamp)
        except (ValueError,TypeError): continue
        if published.tzinfo is None or published>now or published<now-pd.Timedelta(days=3): continue
        url=(c.get("canonicalUrl") or c.get("clickThroughUrl") or {}).get("url","")
        provider=(c.get("provider") or {}).get("displayName","")
        if not url.startswith("https://") or not provider: continue
        key=hashlib.sha256(title.strip().casefold().encode()).hexdigest()
        if key in seen: continue
        seen.add(key)
        documents.append(title[:1000])
        evidence.append({"id":str(a.get("id") or key),"published_at":published.isoformat(),
                         "publisher":provider,"url":url,"title_sha256":key})
    if not documents:
        return None
    x=VECTOR.transform([" ".join(documents)]).tocsr()
    return {"schema":1,"symbol":symbol,"origin":str(origin),"target":target_session(origin,3).date().isoformat(),
            "observed_at":now.isoformat(),"dim":DIM,"indices":x.indices.tolist(),
            "values":x.data.tolist(),"articles":evidence}

def collect(symbols):
    import yfinance as yf
    origin=latest_completed().date().isoformat()
    if not origin_window_open(origin):
        return {"origin":origin,"snapshots":[],"missing_symbols":list(symbols),"status":"outside_origin_window"}
    result=[]; missing=[]; errors={}
    for symbol in symbols:
        try:
            articles=yf.Ticker(symbol).get_news(count=MAX_ARTICLES)
            row=snapshot(symbol,articles,origin,datetime.now(timezone.utc))
        except Exception as exc:
            # Provider failure is missing coverage, not a neutral headline.
            errors[symbol]=type(exc).__name__
            row=None
        if row is None: missing.append(symbol)
        else: result.append(row)
    return {"origin":origin,"snapshots":result,"missing_symbols":missing,"errors":errors,"status":"observed"}

def append_snapshots(root,result):
    if result.get("status")=="outside_origin_window": return {"status":"outside_origin_window"}
    root=Path(root);root.mkdir(parents=True,exist_ok=True)
    path=root/(result["origin"]+".json")
    if path.exists(): return {"status":"already_recorded","path":str(path)}
    # Write and fsync a complete temporary file, then publish without overwriting.
    tmp=None
    try:
        with tempfile.NamedTemporaryFile(mode="w",encoding="utf-8",dir=root,delete=False) as f:
            tmp=Path(f.name)
            json.dump(result,f,indent=2,allow_nan=False)
            f.flush()
            os.fsync(f.fileno())
        try:
            os.link(tmp,path)
        except FileExistsError:
            return {"status":"already_recorded","path":str(path)}
    finally:
        if tmp is not None:tmp.unlink(missing_ok=True)
    return {"status":"recorded","symbols":len(result["snapshots"]),"missing":result["missing_symbols"]}

def matrix(rows):
    indices=[]; values=[]; offsets=[0]
    for r in rows:
        if r["dim"]!=DIM or r["schema"]!=1: raise ValueError("Incompatible feature schema")
        idx=r["indices"]; val=r["values"]
        if len(idx)!=len(val) or len(set(idx))!=len(idx) or any(i<0 or i>=DIM for i in idx) or not np.isfinite(val).all():
            raise ValueError("Invalid sparse vector")
        indices.extend(idx);values.extend(val);offsets.append(len(indices))
    return csr_matrix((values,indices,offsets),shape=(len(rows),DIM))

def fit_headline_expert(rows,outcomes,cutoff):
    """Outcomes must be immutable settled results, keyed by symbol and origin.
    Require strict maturity and settlement before the training cutoff.
    """
    cutoff=pd.Timestamp(cutoff)
    if cutoff.tzinfo is None: raise ValueError("Training cutoff must be timezone-aware")
    train=[]; y=[]; seen=set()
    for r in rows:
        key=(r["symbol"],r["origin"])
        if key in seen: raise ValueError("Duplicate news snapshot")
        seen.add(key)
        o=outcomes.get(key)
        if o is None or o["target"]!=r["target"]: continue
        if pd.Timestamp(r["target"]).date()>=cutoff.date(): continue
        if pd.Timestamp(o["settled_at"])>=cutoff: continue
        if not origin_window_open(r["origin"],r["observed_at"]): continue
        if not np.isfinite(o["actual_return"]): raise ValueError("Invalid outcome")
        train.append(r); y.append(int(o["actual_return"]>0))
    dates=len({r["origin"] for r in train})
    if dates<MIN_DATES or len(set(y))<2:
        return {"status":"insufficient_matured_news","dates":dates,"rows":len(train),"model":None}
    model=LogisticRegression(C=.05,max_iter=1000,random_state=42)
    model.fit(matrix(train),y)
    return {"status":"trained_research_only","dates":dates,"rows":len(train),"model":model}

def predict_headlines(state,rows):
    if state["model"] is None: return None
    return state["model"].predict_proba(matrix(rows))[:,1]
