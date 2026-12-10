"""Prespecified 3-group transfer research. No tuning on final results."""
import json
from pathlib import Path
import pandas as pd
from foresight.sources import market
from foresight.sessions import sessions
from foresight.prediction import fingerprint
from foresight.transfer import CONTEXT,panel,experiment

TRAIN=("AAPL","MSFT","NVDA","AMZN","GOOGL","META","COST","PEP","CSCO","INTC","AMD","QCOM","TXN","AMGN","GILD","SBUX","BKNG","ADP")
DEV=("NFLX","MU","ADI","AMAT","KLAC","LRCX","ORCL","IBM")
TEST=("ABT","ABBV","TMO","DHR","UNH","PG","KO","MCD","CVX","XOM","UPS","UNP")
START="2014-01-01"
END="2026-12-01"

def main():
    prices=market(TRAIN+DEV+TEST+CONTEXT,START,END,bars=True)
    prices.date=pd.to_datetime(prices.date)
    expected=sessions(START,pd.Timestamp(END)-pd.Timedelta(days=1))
    for sym in TRAIN+DEV+TEST+CONTEXT:
        dates=pd.DatetimeIndex(prices.loc[prices.symbol==sym,"date"]).sort_values()
        if not dates.equals(expected):raise ValueError("Incomplete market history: "+sym)
    f,cols=panel(prices)
    result=experiment(f,cols,TRAIN,DEV,TEST)
    result.update({"train_symbols":TRAIN,"development_symbols":DEV,"context_symbols":CONTEXT,
                   "price_rows":len(prices),"data_sha256":fingerprint(prices.sort_values(["symbol","date"]).reset_index(drop=True)),
                   "evaluation_type":"exploratory_multiyear_disjoint_symbol_transfer",
                   "limitations":["Convenience sample of survivors; not a point-in-time universe.",
                       "2026 common market period previously inspected on other stocks; not untouched time evidence.",
                       "No news or financial events in this all-session experiment; previous event research remains separate.",
                       "Adjusted vendor bars and calendar completeness do not certify vintage data.",
                       "No prospective performance or trading edge."]})
    Path("artifacts").mkdir(exist_ok=True)
    Path("artifacts/transfer-research.json").write_text(json.dumps(result,indent=2,allow_nan=False))
    print("TRANSFER_RESEARCH_RESULT "+json.dumps(result,allow_nan=False),flush=True)
if __name__=="__main__":main()
