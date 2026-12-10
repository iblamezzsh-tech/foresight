"""Fixed transfer test. Do not tune against these held-out symbols/results."""
import json
from pathlib import Path
import pandas as pd
from foresight.sources import market
from foresight.sessions import sessions
from foresight.factor_research import factor_panel,experiment
from foresight.prediction import fingerprint

TRAIN=("AAPL","MSFT","NVDA","AMZN","GOOGL","META")
TEST=("COST","PEP","CSCO","INTC","AMD","QCOM","TXN","AMGN","GILD","SBUX","BKNG","ADP")
START="2016-01-01"
END="2026-12-01"
DEV="2024-01-02"
HOLDOUT="2026-01-02"

def main():
    symbols=TRAIN+TEST+("QQQ",)
    p=market(symbols,START,END,bars=True)
    p.date=pd.to_datetime(p.date)
    expected=sessions(START,pd.Timestamp(END)-pd.Timedelta(days=1))
    for s in symbols:
        observed=pd.DatetimeIndex(p.loc[p.symbol==s,"date"]).sort_values()
        if not observed.equals(expected):
            raise ValueError("Missing expected sessions for "+s)
    result=experiment(factor_panel(p),TRAIN,TEST,DEV,HOLDOUT)
    result.update({"evaluation_type":"retrospective_unseen_symbol_transfer",
                   "price_rows":len(p),"data_sha256":fingerprint(p.sort_values(["symbol","date"]).reset_index(drop=True)),
                   "source":"Yahoo Finance via yfinance adjusted OHLC"})
    Path("artifacts").mkdir(exist_ok=True)
    Path("artifacts/factor-transfer.json").write_text(json.dumps(result,indent=2,allow_nan=False))
    print("FACTOR_TRANSFER_RESULT "+json.dumps(result,allow_nan=False),flush=True)
if __name__=="__main__":main()
