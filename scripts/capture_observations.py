"""Record actual market and information receipts, never historical backfill."""
import argparse
import json
import os
from pathlib import Path
import pandas as pd
from foresight.sessions import latest_completed,origin_window_open
from foresight.data_intelligence import Warehouse,atomic_write
from foresight.data_capture import capture_market
from foresight.information_capture import collect

UNIVERSE={
 "AAPL":{"aliases":["Apple"],"cik":320193},
 "MSFT":{"aliases":["Microsoft"],"cik":789019},
 "NVDA":{"aliases":["Nvidia"],"cik":1045810},
 "AMZN":{"aliases":["Amazon"],"cik":1018724},
 "GOOGL":{"aliases":["Alphabet","Google"],"cik":1652044},
 "META":{"aliases":["Meta Platforms","Facebook"],"cik":1326801},
}
CONTEXT=("QQQ","SPY","IWM","TLT","HYG","XLE","XLF","XLV")

def run(root):
    now=pd.Timestamp.now(tz="UTC")
    day=latest_completed(now).date().isoformat()
    if not origin_window_open(day,now):return {"status":"outside_origin_window","origin":day}
    root=Path(root);root.mkdir(parents=True,exist_ok=True)
    marker=root/(day+".json")
    if marker.exists():return {"status":"already_captured","origin":day}
    mapping={s:"local_us:"+s for s in (*UNIVERSE,*CONTEXT)}
    market=capture_market(Warehouse(root/"market.sqlite"),mapping,start=day,end=day)
    information=collect(root/"information.sqlite",UNIVERSE,yahoo=True,sec="@" in os.environ.get("SEC_USER_AGENT",""))
    result={"status":"captured","origin":day,"market":market,"information":information,
       "identity_scope":"local_declared_mapping_not_certified","source_scope":"actual_observation_only"}
    # Failed source coverage remains explicitly recorded. No historical
    # observation time is inferred from an old release date.
    atomic_write(marker,json.dumps(result,indent=2,allow_nan=False).encode())
    return result

def main():
    p=argparse.ArgumentParser();p.add_argument("--root",required=True);a=p.parse_args()
    print(json.dumps(run(a.root),allow_nan=False),flush=True)

if __name__=="__main__":main()
