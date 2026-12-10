"""End-to-end learned-world -> cognitive policy -> signed distribution benchmark.

Synthetic evidence checks mechanics, not financial edge. Real input requires
explicit independent calibration and holdout boundaries.
"""
import argparse
import json
import numpy as np
import pandas as pd
from foresight import cognitive_core as core, neural_world as world
from foresight.core import read_prices
from foresight.prediction import paired_block_ci,evaluate
from foresight.unified import fit_unified,forecast,score
from scripts.world_model_benchmark import synthetic

def benchmark(prices,calibration_start,holdout_start):
    f=world.panel(prices)
    a,b=pd.Timestamp(calibration_start),pd.Timestamp(holdout_start)
    if a>=b:raise ValueError("Calibration must precede holdout")
    f=f.dropna(subset=["r1_lag0","origin_scale","future_r3_scaled","target","label_end"]).copy()
    f["future_return"]=np.expm1(f.future_r3_scaled*f.origin_scale)
    f["vol20"]=f.origin_scale
    # State available at origin; threshold learned on training only.
    train=f[(f.date<a)&(f.label_end<a)].copy()
    median=train.vol20.median()
    f["regime"]=np.where(f.vol20>median,"high","low")
    train=f[(f.date<a)&(f.label_end<a)]
    cal=f[(f.date>=a)&(f.label_end<b)]
    dates=sorted(cal.date.unique())
    if len(dates)<110:raise ValueError("Insufficient calibration dates")
    middle=dates[int(.6*len(dates))]
    early=cal[(cal.date<middle)&(cal.label_end<middle)]
    late=cal[cal.date>=middle]
    test=f[f.date>=b]
    if test.date.nunique()<60:raise ValueError("Insufficient holdout dates")
    learned=world.fit(train)
    if learned is None:raise ValueError("Insufficient neural training data")
    ep={"neural_world":world.predict(learned,early)}
    lp={"neural_world":world.predict(learned,late)}
    tp={"neural_world":world.predict(learned,test)}
    result={}
    for name in ("neutral","last_direction"):
        def ref(rows):
            return np.full(len(rows),.5) if name=="neutral" else np.where(rows.r1_lag0>0,.75,.25)
        policy=core.fit(early,late,ref(early),ref(late),ep,lp)
        pe,_=core.apply(policy,early,ref(early),ep)
        pl,_=core.apply(policy,late,ref(late),lp)
        p,details=core.apply(policy,test,ref(test),tp)
        distribution,_=fit_unified(train,early,late,pe,pl,3)
        old_distribution,_=fit_unified(train,early,late,ref(early),ref(late),3)
        joint=forecast(distribution,test,p,3)
        if not np.allclose(joint["p_up"],p,atol=1e-12):raise AssertionError("Incoherent forecast distribution")
        result[name]={"policy":policy["policy"],"reason":policy["reason"],
            "mean_nonreference_weight":float(np.mean([1-d["effective_weights"].get("reference",0) for d in details])),
            "holdout_integrated":evaluate(test.target,p),"holdout_reference":evaluate(test.target,ref(test)),
            "paired_brier":paired_block_ci(test,p,ref(test),3),
            "integrated_distribution":score(distribution,test,p,3),
            "reference_distribution":score(old_distribution,test,ref(test),3)}
    return {"synthetic":bool(prices.symbol.str.startswith("DEMO_").any()),
            "holdout_dates":int(test.date.nunique()),"holdout_rows":len(test),
            "calibration_start":str(a.date()),"holdout_start":str(b.date()),"comparisons":result}

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    g=parser.add_mutually_exclusive_group(required=True)
    g.add_argument("--synthetic",action="store_true")
    g.add_argument("--prices")
    parser.add_argument("--calibration-start")
    parser.add_argument("--holdout-start")
    args=parser.parse_args()
    if not args.synthetic and not (args.calibration_start and args.holdout_start):
        parser.error("Real input requires explicit calibration and holdout boundaries")
    result=benchmark(synthetic() if args.synthetic else read_prices(args.prices),
                     args.calibration_start or "2021-01-04",args.holdout_start or "2022-01-03")
    print(json.dumps(result,indent=2,allow_nan=False))
    if args.synthetic:
        n=result["comparisons"]["neutral"]
        if n["policy"]=="reference" or n["mean_nonreference_weight"]<=0 or n["holdout_integrated"]["brier"]>=n["holdout_reference"]["brier"]:
            raise AssertionError("Learned synthetic world did not improve the integrated neutral reference")

if __name__=="__main__":main()
