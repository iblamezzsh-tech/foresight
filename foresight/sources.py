from __future__ import annotations

import hashlib
import os
from pathlib import Path

import pandas as pd
import requests

from .core import EVENT_COLS, PRICE_COLS


def save_csv(df, out):
    from .data_intelligence import atomic_write
    atomic_write(out, df.to_csv(index=False).encode("utf-8"))


def market(symbols, start, end=None, bars=False):
    import yfinance as yf
    chunks = []
    for symbol in sorted(set(s.upper() for s in symbols)):
        # End is exclusive. Include the latest completed session, even on
        # its own calendar date, but never request an incomplete current bar.
        from .sessions import latest_completed
        end_date = end or (latest_completed()+pd.Timedelta(days=1)).date().isoformat()
        data = yf.Ticker(symbol).history(start=start, end=end_date,
                                          auto_adjust=True, raise_errors=True)
        if data.empty:
            raise RuntimeError(f"No prices returned for {symbol}")
        frame=pd.DataFrame({"date": data.index.strftime("%Y-%m-%d"),
                            "symbol": symbol, "close": data.Close.to_numpy(),
                            "volume": data.Volume.to_numpy()})
        if bars:
            for col in ("open","high","low"):
                frame[col]=data[col.title()].to_numpy()
        chunks.append(frame)
    return pd.concat(chunks, ignore_index=True)


def sec(symbol, cik):
    user_agent = os.environ.get("SEC_USER_AGENT", "").strip()
    if not user_agent or "@" not in user_agent:
        raise ValueError("Set SEC_USER_AGENT to a descriptive contact with email")
    url = f"https://data.sec.gov/api/xbrl/companyfacts/CIK{int(cik):010d}.json"
    response = requests.get(url, headers={"User-Agent": user_agent}, timeout=30)
    response.raise_for_status()
    facts = response.json().get("facts", {}).get("us-gaap", {})
    rows = []
    tag_groups = {
        "revenue": ["RevenueFromContractWithCustomerExcludingAssessedTax",
                    "Revenues", "SalesRevenueNet"],
        "net_income": ["NetIncomeLoss", "ProfitLoss"],
    }
    for kind, tags in tag_groups.items():
        candidates = []
        for priority, tag in enumerate(tags):
            for item in facts.get(tag, {}).get("units", {}).get("USD", []):
                if item.get("form") not in ("10-Q", "10-K", "10-Q/A", "10-K/A"):
                    continue
                if not all(k in item for k in ("start", "end", "filed", "accn", "val")):
                    continue
                length = (pd.Timestamp(item["end"]) - pd.Timestamp(item["start"])).days
                if 75 <= length <= 105:
                    candidates.append((item, priority))
        # Choose the latest quarter reported in each filing. Ignore filings
        # containing only older comparable periods once a newer period is known.
        by_filing = {}
        for item, priority in candidates:
            key = (item["filed"], item["accn"])
            rank = (item["end"], -priority, item["start"])
            if key not in by_filing or rank > by_filing[key][0]:
                by_filing[key] = (rank, item)
        latest_period = ""
        for _, (_, item) in sorted(by_filing.items()):
            if item["end"] < latest_period:
                continue
            latest_period = item["end"]
            rows.append({"symbol": symbol.upper(),
                         "available_on": (pd.Timestamp(item["filed"]) + pd.Timedelta(days=1)).date().isoformat(),
                         "kind": kind, "value": item["val"],
                         "source": "SEC:" + item["accn"],
                         "event_id": item["accn"] + ":" + item["end"]})
    if not rows:
        raise RuntimeError("No supported quarterly SEC facts returned")
    return pd.DataFrame(rows, columns=EVENT_COLS)


def news(symbol, start, end):
    key = os.environ.get("ALPHA_VANTAGE_API_KEY", "").strip()
    if not key:
        raise ValueError("Set ALPHA_VANTAGE_API_KEY")
    start_ts, end_ts = pd.Timestamp(start), pd.Timestamp(end)
    if end_ts <= start_ts or (end_ts - start_ts).days > 31:
        raise ValueError("Use a positive news interval of no more than 31 days")
    params = {"function": "NEWS_SENTIMENT", "tickers": symbol.upper(),
              "time_from": start_ts.strftime("%Y%m%dT%H%M"),
              "time_to": end_ts.strftime("%Y%m%dT%H%M"),
              "sort": "EARLIEST", "limit": 1000, "apikey": key}
    # Suppress URL-bearing request errors so API keys never reach logs.
    try:
        response = requests.get("https://www.alphavantage.co/query", params=params, timeout=30)
    except requests.RequestException:
        raise RuntimeError("News request failed") from None
    if response.status_code != 200:
        raise RuntimeError(f"News request failed: HTTP {response.status_code}")
    payload = response.json()
    if "feed" not in payload:
        raise RuntimeError("News provider did not return a feed; check plan and rate limits")
    if len(payload["feed"]) >= 1000:
        raise RuntimeError("News response capped; use a shorter interval")
    rows = []
    for item in payload["feed"]:
        published = pd.to_datetime(item["time_published"], format="%Y%m%dT%H%M%S", utc=True)
        url = item.get("url", "")
        if not url:
            continue
        for entry in item.get("ticker_sentiment", []):
            if entry.get("ticker") != symbol.upper() or float(entry["relevance_score"]) < 0.2:
                continue
            rows.append({"symbol": symbol.upper(),
                         "available_on": (published + pd.Timedelta(days=1)).date().isoformat(),
                         "kind": "news_sentiment", "value": float(entry["ticker_sentiment_score"]),
                         "source": url, "event_id": hashlib.sha256(url.encode()).hexdigest()})
    return pd.DataFrame(rows, columns=EVENT_COLS).drop_duplicates()
