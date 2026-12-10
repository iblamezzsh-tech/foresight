"""Exploratory repeat of the consumed 2026 period with new OHLC inputs."""
import json
import tempfile
from pathlib import Path
import pandas as pd
from foresight.sources import market
from foresight.prediction import run_prediction
from foresight.sessions import sessions

SYMBOLS=("AAPL","MSFT","NVDA","AMZN","GOOGL","META")
CONTEXT=("QQQ","SPY","TLT","HYG","SMH")
START="2016-01-01"
END="2026-12-01"
HOLDOUT="2026-01-02"

def main():
    prices=market(SYMBOLS+CONTEXT,START,END,bars=True)
    prices["date"]=pd.to_datetime(prices.date)
    expected=sessions(START,pd.Timestamp(END)-pd.Timedelta(days=1))
    for symbol in SYMBOLS+CONTEXT:
        actual=pd.DatetimeIndex(prices.loc[prices.symbol==symbol,"date"]).sort_values()
        if not actual.equals(expected):
            raise ValueError(f"Incomplete benchmark: {symbol} ({len(actual)}/{len(expected)})")
    prices.loc[prices.symbol.isin(CONTEXT),"symbol"]="CTX:"+prices.loc[prices.symbol.isin(CONTEXT),"symbol"]
    with tempfile.TemporaryDirectory() as tmp:
        report=run_prediction(prices,horizon=3,registry=tmp,holdout_start=HOLDOUT)
    result={"evaluation_type":"exploratory_reused_2026_window","version":report["version"],"source":"Yahoo Finance via yfinance, auto_adjust=True",
            "symbols":list(SYMBOLS),"context":list(CONTEXT),"horizon_sessions":3,"start":START,"end_exclusive":END,"rows":len(prices),
            "data_sha256":report["reproducibility"]["prices_sha256"],"holdout_start":report["holdout_start"],
            "holdout_end":report["holdout_end"],"test_rows":report["test_rows"],
            "metrics":report["metrics"],"distribution":report["distribution"],"evidence":report["evidence"],
            "stack_weights":report["selection"]["stack_weights"],"online_learning":report["online_learning"],
            "calibration":report["calibration"]["historical"],
            "selective_evaluation":report["selective_evaluation"],
            "limitations":["No point-in-time membership, delistings or news/filing inputs.",
                           "Reused V0.6 evaluation period; not independent evidence. No prospective evidence or trading returns."]}
    Path("artifacts").mkdir(exist_ok=True)
    Path("artifacts/benchmark-v071.json").write_text(json.dumps(result,indent=2,allow_nan=False))
    print("BENCHMARK_V071_RESULT "+json.dumps(result,allow_nan=False))

if __name__=="__main__":
    main()
