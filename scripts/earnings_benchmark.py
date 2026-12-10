"""Fixed historical earnings-event transfer experiment, bounded downloads."""
import hashlib
import io
import json
from pathlib import Path
import pandas as pd
import requests
from foresight.sources import market
from foresight.factor_research import factor_panel
from foresight.earnings_research import align_earnings,merge_events,experiment

DATASET="sovai/earnings_surprise"
TRAIN=("AAPL","MSFT","NVDA","AMZN","GOOGL","META","COST","PEP","CSCO","INTC","AMD","QCOM",
       "TXN","AMGN","GILD","SBUX","BKNG","ADP")
TEST=("NFLX","MU","ADI","AMAT","KLAC","LRCX","ORCL","IBM","CRM","JPM","BAC","GS","WMT","HD","LOW","CAT")
START="2017-01-01"
DEV="2020-01-02"
TEST_START="2022-01-03"
END="2025-01-01"

def archive():
    root="https://huggingface.co"
    r=requests.get(root+"/api/datasets/"+DATASET,timeout=20);r.raise_for_status()
    meta=r.json();sha=meta["sha"]
    paths=[s["rfilename"] for s in meta["siblings"] if s["rfilename"].endswith(".parquet")]
    if not paths or len(paths)>15:raise ValueError("Unexpected archive structure")
    parts=[]; hashes={}
    for path in paths:
        with requests.get(f"{root}/datasets/{DATASET}/resolve/{sha}/{path}",timeout=60,stream=True) as r:
            r.raise_for_status()
            buf=bytearray()
            for chunk in r.iter_content(1024*1024):
                buf.extend(chunk)
                if len(buf)>60_000_000: raise ValueError("Archive exceeds budget")
        hashes[path]=hashlib.sha256(buf).hexdigest()
        parts.append(pd.read_parquet(io.BytesIO(buf),columns=["ticker","date_pub","actual_earning_result","estimated_earning"]))
    return pd.concat(parts,ignore_index=True),sha,hashes

def main():
    raw,sha,hashes=archive()
    events=align_earnings(raw,TRAIN+TEST,START,END)
    prices=market(TRAIN+TEST+("QQQ",),"2016-01-01",END,bars=True)
    prices.date=pd.to_datetime(prices.date)
    panel=factor_panel(prices)
    matched=merge_events(panel,events)
    result=experiment(matched,TRAIN,TEST,DEV,TEST_START)
    full=panel.loc[panel.symbol.isin(TEST)&(panel.date>=pd.Timestamp(TEST_START))&panel.target.notna()]
    result.update({"source":DATASET,"revision":sha,"shard_hashes":hashes,"archive_rows":len(raw),
                   "unique_aligned_events":len(events),"matched_events":len(matched),"price_rows":len(prices),
                   "all_session_coverage":result["test_rows"]/len(full),
                   "limitations":["Latest vendor archive, not certified point-in-time analyst consensus.",
                   "No provider probability/sentiment scores used. Publication date is a conservative next-session proxy.",
                   "Selected surviving symbols; historical dates used in previous experiments. Not fresh prospective evidence.",
                   "Event-conditioned prediction only; no trade execution or costs."]})
    Path("artifacts").mkdir(exist_ok=True)
    Path("artifacts/earnings-research.json").write_text(json.dumps(result,indent=2,allow_nan=False))
    print("EARNINGS_RESEARCH_RESULT "+json.dumps(result,allow_nan=False),flush=True)
if __name__=="__main__":main()
