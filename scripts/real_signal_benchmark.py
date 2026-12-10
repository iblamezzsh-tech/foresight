"""Fixed multi-universe retrospective stage-one signal evaluation.

Historical data are revised and selected cohorts are survivors. Results are
exploratory even for cohorts not previously evaluated in this repository.
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from foresight.sources import market
from foresight.prediction import run_prediction
from foresight.sessions import sessions

COHORTS={
    "technology":("AAPL","MSFT","NVDA","AMZN","GOOGL","META"),
    "diversified_equities":("JPM","JNJ","PG","XOM","CAT","WMT"),
    "sector_etfs":("XLE","XLF","XLV","XLI","XLP","XLU")
}
CONTEXT=("SPY","QQQ","TLT","HYG")
START="2016-01-01"
END="2026-12-01"
HOLDOUT="2024-01-02"

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",default="artifacts/real-signal")
    a=parser.parse_args()
    root=Path(a.out);root.mkdir(parents=True,exist_ok=True)
    out={"scope":"retrospective_exploratory","holdout_start":HOLDOUT,
         "limitations":["historical_vendor_revisions","survivor_cohorts","overlapping_dates_not_independent",
                        "no_prospective_promotion"],"cohorts":{}}
    expected=sessions(START,pd.Timestamp(END)-pd.Timedelta(days=1))
    context=market(CONTEXT,START,END,bars=True)
    context.date=pd.to_datetime(context.date)
    for symbol in CONTEXT:
        if not pd.DatetimeIndex(context.loc[context.symbol==symbol,"date"]).sort_values().equals(expected):
            raise ValueError("Incomplete context history: "+symbol)
    context.symbol="CTX:"+context.symbol
    for name,symbols in COHORTS.items():
        prices=market(symbols,START,END,bars=True)
        prices.date=pd.to_datetime(prices.date)
        for symbol in symbols:
            if not pd.DatetimeIndex(prices.loc[prices.symbol==symbol,"date"]).sort_values().equals(expected):
                raise ValueError("Incomplete target history: "+symbol)
        prices=pd.concat([prices,context],ignore_index=True).sort_values(["symbol","date"])
        blob=prices.to_csv(index=False).encode()
        (root/(name+".csv")).write_bytes(blob)
        inputs=root/"research_inputs";inputs.mkdir(exist_ok=True)
        report=run_prediction(prices,horizon=3,holdout_start=HOLDOUT,research_dir=inputs)
        q={k:report[k] for k in ("model_id","test_rows","holdout_start","holdout_end","metrics","predictive_signal",
                                   "evaluation_keys_sha256","evidence")}
        q["prices_sha256"]=hashlib.sha256(blob).hexdigest()
        out["cohorts"][name]=q
        # Save progress independently of any later vendor/runner failure.
        (root/"evaluation.json").write_text(json.dumps(out,indent=2,allow_nan=False))
        print("SIGNAL_COHORT "+name+" "+json.dumps(q,allow_nan=False),flush=True)
    print("SIGNAL_BENCHMARK_COMPLETE "+json.dumps({"cohorts":len(out["cohorts"]),"rows":sum(q["test_rows"] for q in out["cohorts"].values())}),flush=True)

if __name__=="__main__":main()
