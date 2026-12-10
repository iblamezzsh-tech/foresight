"""Bounded public headline archive experiment. Never persist or redistribute text."""
import hashlib
import io
import json
from pathlib import Path
import pandas as pd
import requests
from foresight.sources import market
from foresight.factor_research import factor_panel
from foresight.event_research import align_news,merge_news,experiment

DATASET="ic-fspml/stock_news_sentiment"
TRAIN=("AAPL","MSFT","NVDA","AMZN","GOOGL","META","COST","PEP","CSCO","INTC","AMD","QCOM")
TEST=("TXN","AMGN","GILD","SBUX","BKNG","ADP","NFLX","MU","ADI","AMAT","KLAC","LRCX")
START="2011-01-01"
END="2020-06-12"
DEV="2018-01-02"
HOLDOUT="2019-01-02"

def archive():
    # Resolve and pin a single repository revision before fetching any shards.
    root="https://huggingface.co"
    info=requests.get(root+"/api/datasets/"+DATASET,timeout=20);info.raise_for_status()
    meta=info.json();sha=meta["sha"]
    paths=[s["rfilename"] for s in meta["siblings"] if s["rfilename"].endswith(".parquet")]
    if not paths or len(paths)>10: raise ValueError("Unexpected archive structure")
    parts=[]; hashes={}
    for path in paths:
        r=requests.get(f"{root}/datasets/{DATASET}/resolve/{sha}/{path}",timeout=60)
        r.raise_for_status()
        if len(r.content)>50_000_000: raise ValueError("Shard exceeds bounded download")
        hashes[path]=hashlib.sha256(r.content).hexdigest()
        parts.append(pd.read_parquet(io.BytesIO(r.content),columns=["ticker","article_date","article_headline"]))
    return pd.concat(parts,ignore_index=True),sha,hashes

def main():
    raw,revision,hashes=archive()
    news=align_news(raw,TRAIN+TEST,START,END)
    # FB was the historical symbol before 2022. Archive ticker identifiers
    # may differ from the modern META label. Do not silently backfill aliases.
    p=market(TRAIN+TEST+("QQQ",),"2010-06-01",END,bars=True)
    p.date=pd.to_datetime(p.date)
    result=experiment(merge_news(factor_panel(p),news),TRAIN,TEST,DEV,HOLDOUT)
    result.update({"source":DATASET,"archive_revision":revision,"archive_shard_hashes":hashes,
                   "archive_rows":len(raw),"aligned_news_days":len(news),
                   "evaluation_type":"historical_conditional_event_transfer",
                   "limitations":["Archive was selected retrospectively and does not establish original observed-time availability.",
                   "Sampled news archive, missing coverage is unknown; metrics conditional on archived news.",
                   "Fixed survivor universe, historical ticker aliases unresolved, no current live validation.",
                   "No SEC financial facts or analyst-expectation database; financial event tags are text proxies.",
                   "No external sentiment labels used; no raw text saved or redistributed."]})
    Path("artifacts").mkdir(exist_ok=True)
    Path("artifacts/event-research.json").write_text(json.dumps(result,indent=2,allow_nan=False))
    print("EVENT_RESEARCH_RESULT "+json.dumps(result,allow_nan=False),flush=True)
if __name__=="__main__":main()
