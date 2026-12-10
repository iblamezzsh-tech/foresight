"""Public SEC-derived filing dates; separate, fixed historical research."""
import io
import json
import hashlib
from pathlib import Path
import pandas as pd
import requests
from foresight.sources import market
from foresight.factor_research import factor_panel
from foresight.filing_reaction import align,panel_events,experiment
from scripts.earnings_benchmark import TRAIN,TEST,START,DEV,TEST_START,END

URL="https://quant500.com/api/descarga/anuncios.csv"

def main():
    with requests.get(URL,timeout=60,stream=True) as response:
        response.raise_for_status()
        buf=bytearray()
        for chunk in response.iter_content(1024*1024):
            buf.extend(chunk)
            if len(buf)>35_000_000:raise ValueError("Download limit exceeded")
    raw=pd.read_csv(io.BytesIO(buf),comment="#",low_memory=False,encoding="utf-8-sig")
    events=align(raw,TRAIN+TEST,START,END)
    prices=market(TRAIN+TEST+("QQQ",),"2016-01-01",END,bars=True)
    prices.date=pd.to_datetime(prices.date)
    panel=factor_panel(prices)
    result=experiment(panel_events(panel,events),TRAIN,TEST,DEV,TEST_START)
    full=panel.loc[panel.symbol.isin(TEST)&(panel.date>=pd.Timestamp(TEST_START))&panel.target.notna()]
    result.update({"source":URL,"source_sha256":hashlib.sha256(buf).hexdigest(),
                   "archive_rows":len(raw),"unique_events":len(events),"all_session_coverage":result["test_rows"]/len(full),
                   "limitations":["Derived SEC filing dates, not precise first public announcement timestamps.",
                     "Current ticker labels and survivor sample; historical identity not independently certified.",
                     "Retrospective event-conditioned test; dates previously studied; no prospective evidence."]})
    Path("artifacts").mkdir(exist_ok=True)
    Path("artifacts/filing-research.json").write_text(json.dumps(result,indent=2,allow_nan=False))
    print("FILING_RESEARCH_RESULT "+json.dumps(result,allow_nan=False),flush=True)
if __name__=="__main__":main()
