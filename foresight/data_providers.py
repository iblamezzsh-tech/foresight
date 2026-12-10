"""Bounded provider adapters. Archive source payloads before interpretation."""
import io
import json
import os
import time
from datetime import date, timedelta

import pandas as pd
import requests

from .data_intelligence import canonical, csv_bytes, validate_vintages
from .sessions import latest_completed

MACRO_SERIES = ("DGS3MO", "DGS2", "DGS10", "CPIAUCSL", "PCEPI", "UNRATE",
                "FEDFUNDS", "GDPC1", "INDPRO", "PAYEMS", "BAMLH0A0HYM2", "DTWEXBGS")


def get(url, *, params=None, headers=None, timeout=30, attempts=4):
    """Retry only transient errors; never expose credential-bearing URLs."""
    for i in range(attempts):
        try:
            r = requests.get(url, params=params, headers=headers, timeout=timeout)
        except (requests.ConnectionError, requests.Timeout):
            r = None
        except requests.RequestException:
            raise RuntimeError("Provider transport error") from None
        if r is not None:
            if r.status_code == 200:
                return r
            if r.status_code not in (408, 429, 500, 502, 503, 504):
                raise RuntimeError(f"Provider HTTP {r.status_code}")
        if i + 1 < attempts:
            delay = min(2**i, 15)
            if r is not None:
                try:
                    delay = max(delay, float(r.headers.get("Retry-After", 0)))
                except ValueError:
                    pass
            if delay > 60:
                raise RuntimeError("Provider rate limit requires later retry")
            time.sleep(delay)
    raise RuntimeError("Provider unavailable after bounded retries")


def collect_market(symbols, start, end):
    """Adjusted OHLC for legacy engine; raw returned bars/actions retained.
    Yahoo is research-only. Explicitly inclusive requested session range.
    """
    import yfinance as yf
    start, end = date.fromisoformat(start), date.fromisoformat(end)
    if start > end or pd.Timestamp(end) > latest_completed():
        raise ValueError("Invalid market range or incomplete session")
    symbols = sorted(set(s.strip().upper() for s in symbols))
    if not symbols or any(not s for s in symbols):
        raise ValueError("Missing market symbols")
    raw, frames = {}, []
    for s in symbols:
        ticker = s.removeprefix("CTX:")
        for attempt in range(3):
            try:
                data = yf.Ticker(ticker).history(start=start.isoformat(),
                    end=(end+timedelta(days=1)).isoformat(), auto_adjust=False,
                    actions=True, raise_errors=True, timeout=30)
                if data.empty:
                    raise ValueError("No bars")
                break
            except Exception:
                if attempt == 2:
                    raise RuntimeError("Market collection failed for "+ticker) from None
                time.sleep(2**attempt)
        raw[s] = data.to_csv()
        factor = data["Adj Close"]/data["Close"]
        frame = pd.DataFrame({"date": data.index.strftime("%Y-%m-%d"), "symbol": s,
                              "close": data["Adj Close"].to_numpy(), "volume": data.Volume.to_numpy()})
        for c in ("Open", "High", "Low"):
            frame[c.lower()] = (data[c]*factor).to_numpy()
        frames.append(frame)
    spec = {"start": start.isoformat(), "end": end.isoformat(), "symbols": symbols,
            "adjustment": "vendor_adjusted_close_and_ohlc", "raw_format": "provider_returned_dataframe_csv",
            "license": "research_only_unverified_rights"}
    return csv_bytes(pd.concat(frames, ignore_index=True)), canonical(raw).encode(), spec


def collect_alfred(series, start, end, vintage_start, vintage_end):
    """Paginate FRED real-time periods; preserve missing values and all revisions."""
    key = os.environ.get("FRED_API_KEY", "").strip()
    if not key:
        raise ValueError("Set FRED_API_KEY")
    bounds = [date.fromisoformat(x) for x in (start, end, vintage_start, vintage_end)]
    if bounds[0] > bounds[1] or bounds[2] > bounds[3] or bounds[3] > date.today():
        raise ValueError("Invalid observation/vintage bounds")
    rows, pages = [], []
    series = sorted(set(series))
    if not series or not set(series).issubset(MACRO_SERIES):
        raise ValueError("Unsupported macro series")
    for s in series:
        offset = 0
        while True:
            params = {"series_id": s, "api_key": key, "file_type": "json",
                      "observation_start": start, "observation_end": end,
                      "realtime_start": vintage_start, "realtime_end": vintage_end,
                      "output_type": 1, "limit": 10000, "offset": offset}
            r = get("https://api.stlouisfed.org/fred/series/observations", params=params)
            p = r.json()
            batch = p["observations"]
            count = int(p["count"])
            pages.append({"series": s, "offset": offset, "response": p})
            for x in batch:
                if not start <= x["date"] <= end:
                    raise ValueError("Provider returned observation outside bounds")
                rows.append([s, x["date"], x["realtime_start"], x["realtime_end"], x["value"]])
            offset += len(batch)
            if offset >= count:
                break
            if not batch:
                raise RuntimeError("Incomplete ALFRED pagination")
    from .data_intelligence import VINTAGE_COLS
    f = validate_vintages(pd.DataFrame(rows, columns=VINTAGE_COLS))
    if set(f.series) != set(series):
        raise ValueError("Missing requested macro series")
    return csv_bytes(f), canonical(pages).encode(), {"series": series, "start": start,
        "end": end, "vintage_start": vintage_start, "vintage_end": vintage_end,
        "raw_format": "provider_json_pages", "release_precision": "date_only"}


def collect_sec(symbol, cik):
    """Current ticker/CIK verification, immutable companyfacts and metadata."""
    from .financial_data import matched_events
    agent = os.environ.get("SEC_USER_AGENT", "").strip()
    if "@" not in agent or int(cik) <= 0:
        raise ValueError("Set SEC_USER_AGENT and valid CIK")
    ident = f"CIK{int(cik):010d}.json"
    headers = {"User-Agent": agent, "Accept": "application/json"}
    meta = get("https://data.sec.gov/submissions/"+ident, headers=headers).json()
    symbol = symbol.strip().upper()
    if symbol not in {x.upper() for x in meta.get("tickers", [])}:
        raise ValueError("Ticker/CIK mismatch; historical aliases need separate evidence")
    time.sleep(.15)
    facts = get("https://data.sec.gov/api/xbrl/companyfacts/"+ident, headers=headers).json()
    if int(facts["cik"]) != int(cik):
        raise ValueError("Companyfacts CIK mismatch")
    f = matched_events(symbol, facts)
    if f.empty:
        raise ValueError("No supported financial ratios")
    return csv_bytes(f), canonical({"submissions":meta,"companyfacts":facts}).encode(), {
        "symbol":symbol,"cik":int(cik),"raw_format":"provider_json",
        "release_precision":"next_calendar_day_proxy","historical_identity":"not_verified","financial_parser":"matched_v1"}


def collect_news(symbol, start, end):
    """Archive a bounded Alpha Vantage feed; fail on provider truncation."""
    from .core import EVENT_COLS
    import hashlib
    key = os.environ.get("ALPHA_VANTAGE_API_KEY","").strip()
    if not key:
        raise ValueError("Set ALPHA_VANTAGE_API_KEY")
    begin, finish = pd.Timestamp(start), pd.Timestamp(end)
    if begin.tzinfo is None or finish.tzinfo is None:
        raise ValueError("News range needs explicit timezone")
    begin, finish = begin.tz_convert("UTC"), finish.tz_convert("UTC")
    if not pd.Timedelta(0)<finish-begin<=pd.Timedelta(days=31):
        raise ValueError("Invalid news range")
    symbol = symbol.strip().upper()
    params = {"function":"NEWS_SENTIMENT","tickers":symbol,
              "time_from":begin.strftime("%Y%m%dT%H%M"),
              "time_to":finish.strftime("%Y%m%dT%H%M"),
              "sort":"EARLIEST","limit":1000,"apikey":key}
    r = get("https://www.alphavantage.co/query",params=params)
    p = r.json()
    feed = p.get("feed")
    if not isinstance(feed,list) or len(feed)>=1000:
        raise RuntimeError("Missing or truncated news feed")
    rows=[]
    for item in feed:
        when=pd.to_datetime(item["time_published"],format="%Y%m%dT%H%M%S",utc=True)
        if not begin<=when<finish:
            continue
        url=item.get("url","")
        if not url:
            continue
        for tag in item.get("ticker_sentiment",[]):
            if tag["ticker"]==symbol and float(tag["relevance_score"])>=.2:
                rows.append([symbol,(when+pd.Timedelta(days=1)).date().isoformat(),
                             "news_sentiment",float(tag["ticker_sentiment_score"]),
                             url,hashlib.sha256(url.encode()).hexdigest()])
    return csv_bytes(pd.DataFrame(rows,columns=EVENT_COLS).drop_duplicates()),r.content,{
        "symbol":symbol,"start":begin.isoformat(),"end":finish.isoformat(),
        "raw_format":"provider_http_body","coverage":"unverified_provider_feed"}


def collect_filing_archive(symbol,cik,start,end):
    """Retain all requested SEC submissions pages and current identity metadata."""
    import re
    from .events import parse_filings
    agent=os.environ.get("SEC_USER_AGENT","").strip()
    if "@" not in agent or int(cik)<=0:
        raise ValueError("Set SEC_USER_AGENT and valid CIK")
    start,end=date.fromisoformat(start),date.fromisoformat(end)
    if start>end:
        raise ValueError("Invalid filing bounds")
    root="https://data.sec.gov/submissions/"
    headers={"User-Agent":agent,"Accept":"application/json"}
    meta=get(root+f"CIK{int(cik):010d}.json",headers=headers).json()
    symbol=symbol.strip().upper()
    if symbol not in {x.upper() for x in meta.get("tickers",[])}:
        raise ValueError("Ticker/CIK mismatch")
    pages={"submissions":meta}
    frames=[parse_filings(symbol,meta["filings"]["recent"])]
    for archive in meta["filings"].get("files",[]):
        if archive["filingTo"]<start.isoformat() or archive["filingFrom"]>end.isoformat():
            continue
        name=archive["name"]
        if not re.fullmatch(r"CIK\d{10}-submissions-\d+\.json",name):
            raise ValueError("Invalid SEC archive name")
        time.sleep(.15)
        page=get(root+name,headers=headers).json()
        pages[name]=page
        frames.append(parse_filings(symbol,page))
    frame=pd.concat(frames,ignore_index=True).drop_duplicates()
    # Availability is next calendar day, not exact acceptance timestamp.
    lo=(start+timedelta(days=1)).isoformat()
    hi=(end+timedelta(days=1)).isoformat()
    frame=frame.loc[(frame.available_on>=lo)&(frame.available_on<=hi)]
    return csv_bytes(frame),canonical(pages).encode(),{"symbol":symbol,"cik":int(cik),
        "start":start.isoformat(),"end":end.isoformat(),"raw_format":"provider_json_pages",
        "coverage":"SEC_archive_requested_range","release_precision":"next_calendar_day_proxy"}
