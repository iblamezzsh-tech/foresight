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
    from .fundamental import parse_fundamentals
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
    f = parse_fundamentals(symbol, facts)
    if f.empty:
        raise ValueError("No supported financial ratios")
    return csv_bytes(f), canonical({"submissions":meta,"companyfacts":facts}).encode(), {
        "symbol":symbol,"cik":int(cik),"raw_format":"provider_json",
        "release_precision":"next_calendar_day_proxy","historical_identity":"not_verified"}
