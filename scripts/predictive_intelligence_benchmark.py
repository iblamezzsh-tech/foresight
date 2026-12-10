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
from foresight.transfer import CONTEXT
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
    p.add_argument("--research-dir",help="Real archived event/receipt inputs")
    p.add_argument("--require-all-experts",action="store_true")
    p.add_argument("--archive-inputs",action="store_true",help="Collect bounded existing public research archives into temporary inputs")
    p.add_argument("--pit-config",help="Optional real observed warehouse config")
    a=p.parse_args()
    if a.archive_inputs and (a.synthetic or a.research_dir):p.error("Archive collection requires real prices and no external research-dir")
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
    attempt=None
    if not a.synthetic:
        from foresight.experiment_history import audit_attempt
        attempt=audit_attempt("predictive_intelligence_v3",hold,prices.date.max())
    # Pin exact normalized vendor snapshot for reproducible research.
    (output/"prices.csv").write_bytes(data)
    result={"source":"synthetic" if a.synthetic else "yfinance_adjusted_historical" if a.real_market else "user_csv",
            "prices_sha256":hashlib.sha256(data).hexdigest(),"symbols":sorted(prices.symbol.unique()),
            "calibration_start":cal,"holdout_start":hold,"experiment_attempt":attempt,
            "scope":"retrospective_exploratory_not_independent_or_prospective",
            "integrated":benchmark(prices,cal,hold),
            "continual":run(prices,hold,max_blocks=8),
            "limitations":["fixed_survivor_universe_for_provider_benchmark","vendor_revisions_possible","no_point_in_time_certification","no_investment_or_trading_approval"]}
    if a.real_market or a.prices:
        # Compare the actual production engine, not just a simplified world
        # reference. No registry/promotion: historical dates are consumed.
        from foresight.prediction import run_prediction
        from tempfile import TemporaryDirectory
        config=json.loads(Path(a.pit_config).read_text()) if a.pit_config else None
        with TemporaryDirectory(prefix="foresight-archives-") as tmp:
            inputs=Path(a.research_dir) if a.research_dir else Path(tmp)
            if a.archive_inputs:
                from scripts.archive_inputs import collect
                result["archive_inputs"]=collect(inputs,set(prices.loc[~prices.symbol.str.startswith("CTX:"),"symbol"]))
            full=run_prediction(prices,horizon=3,holdout_start=hold,research_dir=inputs,pit_config=config)
        result["full_engine"]={k:full[k] for k in ("model_id","metrics","distribution","evidence","test_rows",
            "evaluation_keys_sha256","cognitive_core","research","holdout_start","holdout_end")}
        from foresight.expert_catalog import NAMES
        experts=full["research"]["experts"]
        coverage={n:float(experts.get(n,{}).get("coverage",0.)) for n in NAMES}
        result["expert_coverage"]={"coverage":coverage,"available":sum(v>0 for v in coverage.values()),
             "total":len(NAMES),"complete":all(v>0 for v in coverage.values()),
             "missing":{n:experts.get(n,{}).get("reason","unavailable") for n,v in coverage.items() if v==0}}
    (output/"evaluation.json").write_text(json.dumps(result,indent=2,allow_nan=False))
    print("PREDICTIVE_V3_RESULT "+json.dumps(result,allow_nan=False),flush=True)
    if a.require_all_experts and not result.get("expert_coverage",{}).get("complete"):
        raise SystemExit("Incomplete expert evidence; no all-domain benchmark claim")

if __name__=="__main__":main()
