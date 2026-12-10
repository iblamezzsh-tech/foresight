"""Bounded reuse of existing public retrospective research archives.
Never turn an archive release date into an actual receipt. Raw titles are
temporary local inputs and are not included in benchmark artifacts.
"""
import hashlib
import io
from pathlib import Path
import pandas as pd
import requests

def filings():
    from scripts.filing_benchmark import URL
    with requests.get(URL,timeout=60,stream=True) as response:
        response.raise_for_status()
        buf=bytearray()
        for chunk in response.iter_content(1024*1024):
            buf.extend(chunk)
            if len(buf)>35_000_000:raise ValueError("Filing archive exceeds budget")
    return pd.read_csv(io.BytesIO(buf),comment="#",low_memory=False,encoding="utf-8-sig"),URL,{"csv":hashlib.sha256(buf).hexdigest()}

def collect(root, symbols):
    from scripts.earnings_benchmark import archive as earnings
    from scripts.event_benchmark import archive as news
    root=Path(root);root.mkdir(parents=True,exist_ok=True)
    report={}
    schemas={
      "earnings.csv":(earnings,("ticker","date_pub","actual_earning_result","estimated_earning"),"date_pub"),
      "news.csv":(news,("ticker","article_date","article_headline"),"article_date"),
      "filings.csv":(filings,("ticker","filing_date","accession","form","date_uncertain"),"filing_date")}
    for name,(loader,cols,datecol) in schemas.items():
        try:
            raw,revision,hashes=loader()
            data=raw.loc[raw.ticker.astype(str).str.upper().isin(symbols),list(cols)].dropna(subset=[datecol])
            if data.empty:
                report[name]={"status":"no_matching_records","revision":revision,"hashes":hashes};continue
            dates=pd.to_datetime(data[datecol],utc=True,errors="raise")
            data.to_csv(root/name,index=False)
            report[name]={"status":"available","rows":len(data),"revision":revision,"hashes":hashes,
                           "first_release":dates.min().date().isoformat(),"last_release":dates.max().date().isoformat(),
                           "scope":"retrospective_archive_no_receipt_certification"}
        except (requests.RequestException,ValueError,KeyError,ImportError,OSError) as exc:
            report[name]={"status":"unavailable","reason":type(exc).__name__}
    return report
