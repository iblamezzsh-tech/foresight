"""Measure neural world candidate on an untouched chronological CSV holdout.

python -m scripts.world_model_benchmark --synthetic
python -m scripts.world_model_benchmark --prices data/prices.csv --holdout-start 2027-01-04
Synthetic scores are mechanics checks, never financial evidence.
"""
import argparse
import json
import numpy as np
import pandas as pd
from foresight.neural_world import panel,fit,predict
from foresight.hypothesis_lab import evaluate
from foresight.sessions import sessions
from foresight.prediction import paired_block_ci
from foresight.core import read_prices

def synthetic():
    days=sessions("2017-01-01","2023-12-31")
    rng=np.random.default_rng(42)
    parts=[]
    for symbol in ("DEMO_X","DEMO_Y","DEMO_Z"):
        noise=rng.normal(0,.004,len(days))
        r=np.zeros(len(days))
        for i in range(1,len(days)):r[i]=.85*r[i-1]+noise[i]
        parts.append(pd.DataFrame({"symbol":symbol,"date":days,
            "close":100*np.exp(np.cumsum(r)),"volume":rng.integers(1000,2000,len(days))}))
    return pd.concat(parts,ignore_index=True)

def benchmark(prices,holdout_start,synthetic_data=False):
    f=panel(prices)
    boundary=pd.Timestamp(holdout_start)
    tr=f.loc[(f.date<boundary)&(f.label_end<boundary)]
    te=f.loc[(f.date>=boundary)&f.target.notna()&f.label_end.notna()]
    model=fit(tr)
    if model is None:raise ValueError("Insufficient purged training/calibration")
    predictions=predict(model,te)
    g=te.merge(predictions,on=["symbol","date"],validate="one_to_one")
    if g.date.nunique()<60:raise ValueError("Need at least 60 untouched holdout sessions")
    actual=g.future_r3_scaled.to_numpy()*g.origin_scale.to_numpy()
    ret=np.expm1(actual)
    p=g.p.to_numpy();y=g.target.to_numpy()
    prior=float(tr.target.mean())
    refs={"neutral":np.full(len(g),.5),"historical":np.full(len(g),prior),
          "last_direction":np.where(g.r1_lag0>0,.75,.25)}
    def loss(q):return float(pd.Series((q-y)**2,index=g.date).groupby(level=0).mean().mean())
    median=np.array([s["return_path_quantiles"]["p50"][2] for s in g.scenario])
    lo=np.array([s["return_path_quantiles"]["p05"][2] for s in g.scenario])
    hi=np.array([s["return_path_quantiles"]["p95"][2] for s in g.scenario])
    def date_mean(v):return float(pd.Series(v,index=g.date).groupby(level=0).mean().mean())
    return {"synthetic":bool(synthetic_data or prices.symbol.str.startswith("DEMO_").any()),
        "evidence":"retrospective_diagnostic_not_prospective","holdout_start":str(boundary.date()),
        "holdout_dates":int(g.date.nunique()),"holdout_rows":len(g),
        "train_label_end":model["train_label_end"],"calibration_label_end":model["calibration_label_end"],
        "candidate_brier":loss(p),"baseline_brier":{k:loss(v) for k,v in refs.items()},
        "paired_brier":{k:paired_block_ci(g,p,v,3,alpha=.05/len(refs)) for k,v in refs.items()},
        "return_mae":date_mean(np.abs(ret-median)),"zero_return_mae":date_mean(np.abs(ret)),
        "interval90_coverage":date_mean((ret>=lo)&(ret<=hi)),
        "hypotheses":evaluate(model.get("hypotheses",[]),g)}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    group=p.add_mutually_exclusive_group(required=True)
    group.add_argument("--synthetic",action="store_true")
    group.add_argument("--prices")
    p.add_argument("--holdout-start")
    a=p.parse_args()
    if not a.synthetic and not a.holdout_start:p.error("Real CSV requires explicit holdout boundary")
    print(json.dumps(benchmark(synthetic() if a.synthetic else read_prices(a.prices),
        a.holdout_start or "2022-01-03",a.synthetic),indent=2,allow_nan=False))

if __name__=="__main__":main()
