"""One bounded research benchmark and a prospective genesis record.

The 2026 retrospective window is consumed. Prospective record, if the actual
market clock permits, is written only for the latest completed session.
"""
import json
from pathlib import Path
import pandas as pd
from foresight.sources import market
from foresight.economic import collect_yields
from foresight.prediction import run_prediction
from foresight.sessions import sessions,latest_completed,origin_window_open
from foresight.registry import load
from foresight.engine import predict_saved
from foresight.ledger import record

SYMBOLS=("AAPL","MSFT","NVDA","AMZN","GOOGL","META")
CONTEXT=("QQQ","SPY","TLT","HYG","SMH")
START="2016-01-01"
TRAIN_END="2026-11-30"
HOLDOUT="2026-01-02"

def main():
    latest=latest_completed()
    end=(latest+pd.Timedelta(days=1)).date().isoformat()
    prices=market(SYMBOLS+CONTEXT,START,end,bars=True)
    prices["date"]=pd.to_datetime(prices.date)
    expected=sessions(START,latest)
    for symbol in SYMBOLS+CONTEXT:
        actual=pd.DatetimeIndex(prices.loc[prices.symbol==symbol,"date"]).sort_values()
        if not actual.equals(expected):
            raise ValueError(f"Incomplete market history: {symbol}")
    prices.loc[prices.symbol.isin(CONTEXT),"symbol"]="CTX:"+prices.loc[prices.symbol.isin(CONTEXT),"symbol"]
    events=collect_yields(START,end)
    events["available_on"]=pd.to_datetime(events.available_on)
    path=Path("artifacts/prospective-v09");path.mkdir(parents=True,exist_ok=True)
    registry=path/"registry"
    report=run_prediction(prices,events,horizon=3,registry=registry,as_of=TRAIN_END,holdout_start=HOLDOUT)
    result={k:report[k] for k in ("version","metrics","distribution","test_rows","holdout_start",
           "holdout_end","expert_diagnostics","online_learning","model_id","evaluation_keys_sha256")}
    result["temporal"]=report["selection"]["temporal"]
    result["stack_weights"]=report["selection"]["stack_weights"]
    result["evaluation_type"]="exploratory_reused_2026"
    result["macro_events_in_benchmark"]=int((events.available_on<=pd.Timestamp(TRAIN_END)).sum())
    result["limitations"]=["Consumed historical test; no independent predictive evidence.",
                            "Latest-vintage FRED with proxy availability; no SEC/news data.",
                            "No prospective outcome yet."]
    (path/"benchmark.json").write_text(json.dumps(result,indent=2,allow_nan=False))
    print("BENCHMARK_V09_RESULT "+json.dumps(result,allow_nan=False),flush=True)
    if latest<=pd.Timestamp(TRAIN_END) or not origin_window_open(latest):
        print("PROSPECTIVE_V09_RESULT "+json.dumps({"status":"not_recorded","reason":"outside_origin_window"}))
        return
    bundle=load(registry,report["model_id"])
    forecast=predict_saved(bundle,prices,events)
    if set(f["symbol"] for f in forecast["forecasts"])!=set(SYMBOLS):
        raise ValueError("Incomplete prospective target coverage")
    stats=record(path/"experience.db",forecast,bundle)
    (path/"first-forecast.json").write_text(json.dumps(forecast,indent=2,allow_nan=False))
    print("PROSPECTIVE_V09_RESULT "+json.dumps({"status":"recorded","model_id":report["model_id"],**stats,
          "target_session":forecast["forecasts"][0]["target_session"]}),flush=True)

if __name__=="__main__":
    main()
