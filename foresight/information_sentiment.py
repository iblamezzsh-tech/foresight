"""Learned financial sentiment, portable numeric artifacts and evidence features.

The optional PhraseBank training workflow uses real human-annotated sentences.
This model predicts annotated financial sentiment, not stock returns.
No network requests or model downloads occur during inference.
"""
from __future__ import annotations
import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import re
import tempfile
import unicodedata
import zipfile

import numpy as np
import pandas as pd
from scipy.sparse import hstack
from scipy.special import softmax
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score,f1_score,accuracy_score,log_loss
from sklearn.model_selection import StratifiedGroupKFold
from threadpoolctl import threadpool_limits

LABELS=("negative","neutral","positive")
WIDTH=16384
SCHEMA=1
MODEL_VERSION="financial-sentiment-hash-v1"
COLUMNS=("learned_sentiment_negative","learned_sentiment_neutral",
         "learned_sentiment_positive","learned_sentiment_balance",
         "learned_sentiment_coverage","learned_sentiment_entropy",
         "learned_sentiment_mixed_model")
SOURCE="https://huggingface.co/datasets/takala/financial_phrasebank/resolve/170cd2fc2ae7f3dcb51653b4f008c39c906cdac9/data/FinancialPhraseBank-v1.0.zip"
SHA256="0e1a06c4900fdae46091d031068601e3773ba067c7cecb5b0da1dcba5ce989a6"
LICENSE="CC-BY-NC-SA-3.0"
ATTRIBUTION="Malo, Sinha, Korhonen, Wallenius and Takala (2014), Good debt or bad debt: Detecting semantic orientations in economic texts"

def normalized(text):
    return " ".join(re.findall(r"\w+|[%$€£+-]",unicodedata.normalize("NFKC",text).casefold()))

def template(text):
    return re.sub(r"\b\d+(?:[.,]\d+)*\b","NUMBER",normalized(text))

def vectors(texts):
    word=HashingVectorizer(n_features=WIDTH,ngram_range=(1,2),alternate_sign=False,
                           norm="l2",token_pattern=r"(?u)\b\w+\b")
    char=HashingVectorizer(n_features=WIDTH,analyzer="char_wb",ngram_range=(3,5),
                           alternate_sign=False,norm="l2")
    return hstack([word.transform(texts),char.transform(texts)],format="csr")

def read_phrasebank(raw):
    if hashlib.sha256(raw).hexdigest()!=SHA256:
        raise ValueError("PhraseBank archive checksum mismatch")
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        names=[n for n in z.namelist() if n.endswith("/Sentences_50Agree.txt") or n=="Sentences_50Agree.txt"]
        if len(names)!=1 or z.getinfo(names[0]).file_size>3*1024*1024:
            raise ValueError("Unexpected PhraseBank archive")
        content=z.read(names[0]).decode("latin-1")
    rows=[]
    for line in content.splitlines():
        if not line.strip():continue
        text,label=line.rsplit("@",1)
        rows.append((text.strip(),label.strip().lower()))
    if not 4800<=len(rows)<=4900:
        raise ValueError("Unexpected PhraseBank size")
    return rows

def prepare(rows):
    exact={}
    for text,label in rows:
        if not isinstance(text,str) or not 1<=len(text)<=20000 or label not in LABELS:
            raise ValueError("Invalid annotated sentence")
        key=normalized(text)
        if not key:continue
        if key not in exact:exact[key]=(text,{label})
        else:exact[key][1].add(label)
    # Conflicting human labels are not resolved by arbitrarily selecting one.
    clean=[(v[0],next(iter(v[1]))) for _,v in sorted(exact.items()) if len(v[1])==1]
    return clean,len(rows)-len(clean)

def metrics(y,p):
    pred=np.argmax(p,axis=1)
    return dict(accuracy=float(accuracy_score(y,pred)),
                balanced_accuracy=float(balanced_accuracy_score(y,pred)),
                macro_f1=float(f1_score(y,pred,average="macro")),
                log_loss=float(log_loss(y,p,labels=[0,1,2])))

def train(rows,*,dataset_sha256,min_rows=1000):
    clean,excluded=prepare(rows)
    if len(clean)<min_rows:raise ValueError("Insufficient labeled data")
    texts=[t for t,_ in clean];y=np.array([LABELS.index(l) for _,l in clean])
    groups=np.array([template(t) for t in texts])
    split=StratifiedGroupKFold(n_splits=5,shuffle=True,random_state=42)
    folds=[b for _,b in split.split(np.zeros(len(y)),y,groups)]
    test,cal=folds[:2];tr=np.concatenate(folds[2:])
    for ix in (tr,cal,test):
        if set(y[ix])!={0,1,2}:raise ValueError("Missing class in partition")
    if any(set(groups[a])&set(groups[b]) for a,b in ((tr,cal),(tr,test),(cal,test))):
        raise ValueError("Template leakage")
    X=vectors(texts)
    candidates=[]
    # Fixed selection grid and temperature calibration on development only.
    # Final test is evaluated once, after the candidate is selected.
    with threadpool_limits(limits=1):
        for C in (.5,2.,8.):
            model=LogisticRegression(C=C,max_iter=1000,random_state=42)
            model.fit(X[tr],y[tr])
            logits=model.decision_function(X[cal])
            for temp in (.7,1.,1.4,2.):
                p=softmax(logits/temp,axis=1)
                candidates.append((log_loss(y[cal],p,labels=[0,1,2]),C,temp,model))
    _,C,temp,model=min(candidates,key=lambda v:(v[0],v[1],v[2]))
    test_p=softmax(model.decision_function(X[test])/temp,axis=1)
    prior=np.bincount(y[tr],minlength=3)/len(tr)
    # Existing lexical polarity baseline; neutral for mixed or uncertain.
    from .information_v2 import directional
    lexical=[]
    for i in test:
        pos,neg,uncertain,negated=directional(texts[i])
        k=2 if pos and not neg and not uncertain and not negated else 0 if neg and not pos and not uncertain and not negated else 1
        row=np.full(3,.1);row[k]=.8;lexical.append(row)
    report=dict(status="annotated_sentiment_research_only",dataset_sha256=dataset_sha256,
        model_version=MODEL_VERSION,train_rows=len(tr),calibration_rows=len(cal),test_rows=len(test),
        duplicate_or_conflicting_rows_excluded=excluded,split="stratified_disjoint_normalized_template_groups",
        temporal_or_article_disjointness="not_established",selected_C=C,temperature=temp,
        learned=metrics(y[test],test_p),prior=metrics(y[test],np.tile(prior,(len(test),1))),
        lexical=metrics(y[test],np.array(lexical)),predictive_market_edge="not_tested")
    meta=dict(schema=SCHEMA,version=MODEL_VERSION,labels=list(LABELS),dataset_sha256=dataset_sha256,
              trained_at=pd.Timestamp.now(tz="UTC").isoformat(),temperature=temp,
              training_report=report)
    return meta,model.coef_,model.intercept_,report

def save(path,meta,coef,intercept):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent,delete=False) as out:
            tmp=Path(out.name)
            np.savez_compressed(out,metadata=np.array(json.dumps(meta,sort_keys=True,allow_nan=False)),
                                coef=np.asarray(coef,dtype=np.float64),intercept=np.asarray(intercept,dtype=np.float64))
            out.flush();os.fsync(out.fileno())
        os.replace(tmp,path)
    finally:
        if tmp is not None:tmp.unlink(missing_ok=True)

def load(path):
    path=Path(path)
    if path.stat().st_size>4*1024*1024:raise ValueError("Model artifact exceeds size bound")
    raw=path.read_bytes()
    # Inspect decompressed member lengths before allowing NumPy to allocate.
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        if set(z.namelist())!={"metadata.npy","coef.npy","intercept.npy"} or sum(x.file_size for x in z.infolist())>5*1024*1024:
            raise ValueError("Invalid model archive")
    with np.load(io.BytesIO(raw),allow_pickle=False) as data:
        meta=json.loads(data["metadata"].item());coef=data["coef"];intercept=data["intercept"]
    if (meta.get("schema")!=SCHEMA or meta.get("version")!=MODEL_VERSION or meta.get("labels")!=list(LABELS)
        or coef.shape!=(3,2*WIDTH) or intercept.shape!=(3,) or not np.isfinite(coef).all()
        or not np.isfinite(intercept).all() or not .1<=meta.get("temperature",0)<=10):
        raise ValueError("Invalid sentiment artifact contract")
    from .information_v2 import stamp
    stamp(meta["trained_at"])
    return dict(meta=meta,coef=coef,intercept=intercept,sha256=hashlib.sha256(raw).hexdigest())

def annotate(model,text):
    if not isinstance(text,str) or not normalized(text):
        raise ValueError("Invalid sentiment input")
    logits=np.asarray(vectors([text])@model["coef"].T)+model["intercept"]
    p=softmax(logits/model["meta"]["temperature"],axis=1)[0]
    if not np.isfinite(p).all():raise ValueError("Invalid model output")
    return dict(model_sha256=model["sha256"],trained_at=model["meta"]["trained_at"],
                probabilities=p.tolist())

def parse_annotation(raw):
    from .information_v2 import stamp
    if not isinstance(raw,dict) or not re.fullmatch(r"[0-9a-f]{64}",str(raw.get("model_sha256",""))):
        raise ValueError("Invalid sentiment annotation")
    p=raw.get("probabilities")
    if not isinstance(p,list) or len(p)!=3 or any(type(v) not in (int,float) for v in p):
        raise ValueError("Invalid sentiment probabilities")
    values=np.asarray(p,dtype=float)
    if not np.isfinite(values).all() or ((values<0)|(values>1)).any() or abs(values.sum()-1)>1e-6:
        raise ValueError("Invalid sentiment probability simplex")
    return dict(model_sha256=raw["model_sha256"],trained_at=stamp(raw.get("trained_at")),probabilities=tuple(values))

def summarize(rows,cutoff):
    out={k:0. for k in COLUMNS}
    eligible={}
    for r in sorted(rows,key=lambda r:(r["observed"],r["source"],r["id"])):
        a=r.get("sentiment")
        if a and a["trained_at"]<=cutoff:
            eligible.setdefault(normalized(r["text"]),a)
    if not eligible:return out
    if len({a["model_sha256"] for a in eligible.values()})!=1:
        out["learned_sentiment_mixed_model"]=1.;return out
    p=np.mean([a["probabilities"] for a in eligible.values()],axis=0)
    out.update(learned_sentiment_negative=float(p[0]),learned_sentiment_neutral=float(p[1]),
               learned_sentiment_positive=float(p[2]),learned_sentiment_balance=float(p[2]-p[0]),
               learned_sentiment_coverage=len(eligible)/max(1,len({normalized(r["text"]) for r in rows})),
               learned_sentiment_entropy=float(-np.sum(p*np.log(np.maximum(p,1e-12)))))
    return out

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive",type=Path,required=True)
    p.add_argument("--model",type=Path,required=True)
    p.add_argument("--report",type=Path,required=True)
    p.add_argument("--noncommercial-research",action="store_true",required=True)
    a=p.parse_args()
    raw=a.archive.read_bytes()
    rows=read_phrasebank(raw)
    meta,coef,intercept,report=train(rows,dataset_sha256=SHA256)
    meta.update(dataset_license=LICENSE,dataset_attribution=ATTRIBUTION,dataset_source=SOURCE)
    report.update(dataset_license=LICENSE,dataset_attribution=ATTRIBUTION,dataset_source=SOURCE)
    save(a.model,meta,coef,intercept)
    # Verify portable artifact really reproduces a valid probability vector.
    load(a.model)
    a.report.parent.mkdir(parents=True,exist_ok=True)
    a.report.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print(json.dumps(report,indent=2,allow_nan=False))
if __name__=="__main__":main()
