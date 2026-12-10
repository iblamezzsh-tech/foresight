"""Fixed retrospective real-market and synthetic predictive intelligence benchmark."""
import argparse
import hashlib
import json
from pathlib import Path
import pandas as pd
from foresight.continual_research import run
from foresight.sources import market
from scripts.world_model_benchmark import synthetic
from scripts.cognitive_benchmark import benchmark
from foresight.core import read_prices
from foresight.sessions import sessions

SYMBOLS=("AAPL","MSFT","NVDA","AMZN","GOOGL","META")
CONTEXT=("QQQ","SPY","TLT","HYG")
START="2016-01-01"
END="2026-12-01"
CAL="2023-01-03"
HOLDOUT="2024-01-02"

def main():
    p=argparse.ArgumentParser(description=__doc__)
    g=p.add_mutually_exclusive_group(required=True)
    g.add_argument("--synthetic",action="store_true")
    g.add_argument("--real-market",action="store_true")
    g.add_argument("--prices")
    p.add_argument("--calibration-start")
    p.add_argument("--holdout-start")
    p.add_argument("--out",default="artifacts/predictive-v3")
    a=p.parse_args()
    if a.synthetic:
        prices=synthetic();cal="2021-01-04";hold="2022-01-03"
    elif a.real_market:
        prices=market(SYMBOLS+CONTEXT,START,END,bars=True)
        prices.date=pd.to_datetime(prices.date)
        expected=sessions(START,pd.Timestamp(END)-pd.Timedelta(days=1))
        for s in SYMBOLS+CONTEXT:
            if not pd.DatetimeIndex(prices.loc[prices.symbol==s,"date"]).sort_values().equals(expected):
                raise ValueError("Incomplete fixed market history: "+s)
        prices.loc[prices.symbol.isin(CONTEXT),"symbol"]="CTX:"+prices.loc[prices.symbol.isin(CONTEXT),"symbol"]
        cal=CAL;hold=HOLDOUT
    else:
        if not a.calibration_start or not a.holdout_start:p.error("CSV requires explicit boundaries")
        prices=read_prices(a.prices);cal=a.calibration_start;hold=a.holdout_start
    output=Path(a.out);output.mkdir(parents=True,exist_ok=True)
    data=prices.sort_values(["symbol","date"]).to_csv(index=False).encode()
    # Pin exact normalized vendor snapshot for reproducible research.
    (output/"prices.csv").write_bytes(data)
    result={"source":"synthetic" if a.synthetic else "yfinance_adjusted_historical" if a.real_market else "user_csv",
            "prices_sha256":hashlib.sha256(data).hexdigest(),"symbols":sorted(prices.symbol.unique()),
            "calibration_start":cal,"holdout_start":hold,
            "scope":"retrospective_exploratory_not_independent_or_prospective",
            "integrated":benchmark(prices,cal,hold),
            "continual":run(prices,hold,max_blocks=8),
            "limitations":["fixed_survivor_universe_for_provider_benchmark","vendor_revisions_possible","no_point_in_time_certification","no_investment_or_trading_approval"]}
    if a.real_market or a.prices:
        # Compare the actual production engine, not just a simplified world
        # reference. No registry/promotion: historical dates are consumed.
        from foresight.prediction import run_prediction
        inputs=output/"research_inputs";inputs.mkdir(exist_ok=True)
        full=run_prediction(prices,horizon=3,holdout_start=hold,research_dir=inputs)
        result["full_engine"]={k:full[k] for k in ("model_id","metrics","distribution","evidence","test_rows",
            "evaluation_keys_sha256","cognitive_core","research","holdout_start","holdout_end")}
    (output/"evaluation.json").write_text(json.dumps(result,indent=2,allow_nan=False))
    print("PREDICTIVE_V3_RESULT "+json.dumps(result,allow_nan=False),flush=True)

if __name__=="__main__":main()
