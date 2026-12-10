"""Bounded, reproducible historical-price benchmark. Not a live forecast."""
from __future__ import annotations
import io
import json
import hashlib
import tempfile
from pathlib import Path
import pandas as pd
import requests

from foresight.sources import market
from foresight.prediction import run_prediction
from foresight.sessions import sessions

SYMBOLS=("AAPL","MSFT","NVDA")
START="2016-01-01"
END="2025-01-01"  # exclusive, fixed before experiment
HOLDOUT="2023-01-03"
SNAPSHOT="d2cb89f3eda9a36b08416538e72b895361af3e87"
FILES={"AAPL":"Apple_stock_history.csv","MSFT":"Microsoft_stock_history.csv",
       "NVDA":"NVidia_stock_history.csv"}

def snapshot_prices():
    parts=[]; hashes={}
    for symbol,filename in FILES.items():
        url=f"https://raw.githubusercontent.com/kalilurrahman/stock-market-data-hub/{SNAPSHOT}/data/{symbol}/{filename}"
        response=requests.get(url,timeout=30)
        response.raise_for_status()
        hashes[symbol]=hashlib.sha256(response.content).hexdigest()
        source=pd.read_csv(io.BytesIO(response.content))
        # The snapshot uses yfinance history and labels its price Close.
        # Historical levels suggest adjustment, but its exact adjustment policy
        # is not independently certified. Keep this benchmark exploratory.
        frame=pd.DataFrame({"date":source.Date.astype(str).str[:10],"symbol":symbol,
                            "close":source.Close,"volume":source.Volume})
        parts.append(frame.loc[(frame.date>=START)&(frame.date<END)])
    return pd.concat(parts,ignore_index=True),{"source":"pinned public yfinance-derived snapshot",
        "snapshot":SNAPSHOT,"raw_hashes":hashes,"adjustment_policy":"not independently certified"}

def validate_fixed(frame):
    frame=frame.copy()
    frame["date"]=pd.to_datetime(frame.date)
    expected=sessions(START,pd.Timestamp(END)-pd.Timedelta(days=1))
    for symbol in SYMBOLS:
        observed=pd.DatetimeIndex(frame.loc[frame.symbol==symbol,"date"]).sort_values()
        if not observed.equals(expected):
            raise ValueError(f"Incomplete benchmark for {symbol}: {len(observed)} vs {len(expected)}")
    return frame.sort_values(["symbol","date"]).reset_index(drop=True)

def main():
    try:
        prices=validate_fixed(market(SYMBOLS,START,END))
        source={"source":"Yahoo Finance via yfinance","adjustment_policy":"auto_adjust=True"}
    except Exception as exc:
        print(f"Primary market download unavailable: {type(exc).__name__}")
        prices,source=snapshot_prices()
        prices=validate_fixed(prices)
    with tempfile.TemporaryDirectory() as tmp:
        report=run_prediction(prices,horizon=7,registry=tmp,holdout_start=HOLDOUT)
    # Only compact evaluation output; never publish source data or forecasts.
    result={"benchmark":"fixed retrospective 3-stock price-only experiment",
            "source":source,"symbols":list(SYMBOLS),"start":START,"end_exclusive":END,
            "rows":len(prices),"data_sha256":report["reproducibility"]["prices_sha256"],
            "holdout_start":report["holdout_start"],"holdout_end":report["holdout_end"],
            "test_rows":report["test_rows"],"metrics":report["metrics"],
            "distribution":report["distribution"],"evidence":report["evidence"],
            "warnings":["Selected surviving companies; not a point-in-time universe.",
                        "No news/filing inputs, no prospective evidence, no trading returns.",
                        "Do not tune and retest on this same holdout."]}
    Path("artifacts").mkdir(exist_ok=True)
    Path("artifacts/benchmark.json").write_text(json.dumps(result,indent=2,allow_nan=False))
    print("BENCHMARK_RESULT "+json.dumps(result,allow_nan=False))

if __name__=="__main__":
    main()
