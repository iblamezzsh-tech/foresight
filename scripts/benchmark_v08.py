"""Matched exploratory ablation, not an independent 2026 test."""
import json
from pathlib import Path
import pandas as pd
from foresight.sources import market
from foresight.economic import collect_yields
from foresight.prediction import run_prediction
from foresight.sessions import sessions

SYMBOLS=("AAPL","MSFT","NVDA","AMZN","GOOGL","META")
CONTEXT=("QQQ","SPY","TLT","HYG","SMH")
START="2016-01-01"
END="2026-12-01"
HOLDOUT="2026-01-02"

def compact(r):
    return {k:r[k] for k in ("version","test_rows","holdout_start","holdout_end",
        "evaluation_keys_sha256","metrics","distribution","online_learning","evidence","reproducibility")}

def main():
    prices=market(SYMBOLS+CONTEXT,START,END,bars=True)
    prices["date"]=pd.to_datetime(prices.date)
    expected=sessions(START,pd.Timestamp(END)-pd.Timedelta(days=1))
    for symbol in SYMBOLS+CONTEXT:
        actual=pd.DatetimeIndex(prices.loc[prices.symbol==symbol,"date"]).sort_values()
        if not actual.equals(expected):
            raise ValueError(f"Incomplete benchmark: {symbol}")
    prices.loc[prices.symbol.isin(CONTEXT),"symbol"]="CTX:"+prices.loc[prices.symbol.isin(CONTEXT),"symbol"]
    events=collect_yields(START,END)
    events["available_on"]=pd.to_datetime(events.available_on)
    if events.empty or events.available_on.max()<pd.Timestamp("2026-11-23"):
        raise ValueError("Missing or stale macro source")
    base=compact(run_prediction(prices,horizon=3,holdout_start=HOLDOUT))
    enriched=compact(run_prediction(prices,events,horizon=3,holdout_start=HOLDOUT))
    if base["evaluation_keys_sha256"]!=enriched["evaluation_keys_sha256"]:
        raise ValueError("Ablation evaluation keys differ")
    result={"evaluation_type":"exploratory_matched_reused_2026",
            "macro_events":len(events),"symbols":list(SYMBOLS),"context":list(CONTEXT),
            "prices_rows":len(prices),"price_only":base,"price_and_yields":enriched,
            "limitations":["Consumed holdout; neither run is independent evidence.",
                "FRED latest-vintage rates with conservative two-business-day proxy, not vintage-certified.",
                "SEC and news not included; fixed survivor universe; no transaction-cost test."]}
    Path("artifacts").mkdir(exist_ok=True)
    Path("artifacts/benchmark-v08.json").write_text(json.dumps(result,indent=2,allow_nan=False))
    print("BENCHMARK_V08_RESULT "+json.dumps(result,allow_nan=False))

if __name__=="__main__":
    main()
