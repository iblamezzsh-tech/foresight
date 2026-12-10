"""Supervised financial text benchmark with disjoint dates and event identities.

No bundled gold dataset or pretrained checkpoint. Input must be independently
annotated, licensed evidence. The learned classifier is evaluated separately
from return labels and never alters the frozen prediction engine.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion,Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report,balanced_accuracy_score
from .information_semantics import canon,extract
from .information_v2 import stamp

LABELS=("reported","forecast","uncertain","negated")
def benchmark(raw,cutoff,transformer_dir=None):
    if len(raw)>32*1024*1024:raise ValueError("Dataset too large")
    cut=stamp(cutoff)
    rows=[];seen=set()
    for line in raw.decode().splitlines():
        if not line.strip():continue
        r=json.loads(line)
        if r["label"] not in LABELS or not isinstance(r["text"],str) or not r["text"].strip() or len(r["text"])>20000:
            raise ValueError("Invalid annotated example")
        if not isinstance(r["event_id"],str) or not r["event_id"].strip():raise ValueError("Missing event ID")
        norm=canon(r["text"])
        if not norm or norm in seen:raise ValueError("Duplicate or empty normalized example")
        seen.add(norm)
        rows.append(dict(text=r["text"],label=r["label"],event_id=r["event_id"],observed=stamp(r["observed_at"])))
    f=pd.DataFrame(rows)
    if f.empty:raise ValueError("Empty annotated dataset")
    train=f[f.observed<cut];test=f[f.observed>=cut]
    if set(train.event_id)&set(test.event_id):raise ValueError("Event crosses train/test split")
    for part in (train,test):
        if part.observed.dt.date.nunique()<20 or len(part)<100 or set(part.label)!=set(LABELS):
            raise ValueError("Need at least 100 examples, 20 dates and all labels per split")
        if part.groupby("label").size().min()<10:raise ValueError("Insufficient per-class support")
    model=Pipeline([("features",FeatureUnion([
        ("word",TfidfVectorizer(ngram_range=(1,2),max_features=16000,sublinear_tf=True)),
        ("char",TfidfVectorizer(analyzer="char_wb",ngram_range=(3,5),max_features=16000,sublinear_tf=True))])),
        ("classifier",LogisticRegression(C=.5,class_weight="balanced",max_iter=1000,random_state=42))])
    model.fit(train.text,train.label)
    learned=model.predict(test.text)
    majority=np.repeat(train.label.value_counts().sort_index().idxmax(),len(test))
    def rule(text):
        statuses={c["status"] for c in extract(text)}
        return next(iter(statuses)) if len(statuses)==1 else "abstain"
    lexical=[rule(t) for t in test.text]
    def metrics(p):
        return {"balanced_accuracy":float(balanced_accuracy_score(test.label,p)),
                "classification":classification_report(test.label,p,labels=list(LABELS),output_dict=True,zero_division=0)}
    result={"status":"annotated_text_research_only","dataset_sha256":hashlib.sha256(raw).hexdigest(),
            "cutoff":cut.isoformat(),"train_rows":len(train),"test_rows":len(test),
            "train_events":int(train.event_id.nunique()),"test_events":int(test.event_id.nunique()),
            "learned":metrics(learned),"majority":metrics(majority),"lexical":metrics(lexical),
            "lexical_coverage":float(np.mean(np.asarray(lexical)!="abstain")),
            "independent_annotation_certification":"not_verified"}
    if transformer_dir is not None:
        from .information_transformer import predict
        out=predict(transformer_dir,test.text.tolist(),cut)
        labels=[r["label"] for r in out["predictions"]]
        result["transformer"]={**metrics(labels),"coverage":float(np.mean(np.asarray(labels)!="abstain")),
                               "checkpoint":out["checkpoint"],"threshold":out["threshold"]}
    return result
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("dataset",type=Path);p.add_argument("--cutoff",required=True)
    p.add_argument("--transformer-dir",type=Path)
    a=p.parse_args()
    if a.dataset.stat().st_size>32*1024*1024:raise ValueError("Dataset too large")
    print(json.dumps(benchmark(a.dataset.read_bytes(),a.cutoff,a.transformer_dir),indent=2,allow_nan=False))
if __name__=="__main__":main()
