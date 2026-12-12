"""Connect current provider observations to the incremental record ledger.

Yahoo timestamps here are upper bounds based on actual observation, not a
historical vendor publication clock. No inferred membership or action coverage.
"""
from __future__ import annotations
from contextlib import closing
import io
import json
import math

import pandas as pd

from .data_intelligence import utc,csv_bytes
from .data_records import RecordStore,COLUMNS,identifier
from .data_providers import collect_market
from .sessions import latest_completed,sessions

PROVIDER="yfinance-observed"
METRICS={"Open":("price","open","USD"),"High":("price","high","USD"),
         "Low":("price","low","USD"),"Close":("price","close","USD"),
         "Volume":("price","volume","shares"),
         "Stock Splits":("action","split_ratio","ratio"),
         "Dividends":("action","cash_dividend","USD")}


def _bind_identities(w,mapping):
    """Prevent accidental ticker relabeling in this observed-only feed.

    No historical alias resolution is inferred. A vendor-backed historical
    identifier archive must use a separate provider namespace/import.
    """
    with closing(w.connect()) as db, db:
        db.execute("""CREATE TABLE IF NOT EXISTS market_capture_identity(
            ticker TEXT PRIMARY KEY, instrument TEXT UNIQUE NOT NULL, bound_at TEXT NOT NULL)""")
        db.execute("BEGIN IMMEDIATE")
        # V2 snapshots already record mappings. Seed the table from those
        # manifests, rejecting conflicting historical local declarations.
        for row in db.execute("SELECT spec FROM snapshots WHERE provider='yfinance' AND dataset LIKE 'capture-market:%'"):
            prior=json.loads(row["spec"]).get("identity_mapping",{})
            for ticker,instrument in prior.items():
                db.execute("INSERT OR IGNORE INTO market_capture_identity VALUES(?,?,?)",(ticker,instrument,utc()))
                pair=db.execute("SELECT instrument FROM market_capture_identity WHERE ticker=?",(ticker,)).fetchone()
                if pair is None or pair[0]!=instrument:
                    raise ValueError("Conflicting historical capture identity declarations")
        for ticker,instrument in sorted(mapping.items()):
            db.execute("INSERT OR IGNORE INTO market_capture_identity VALUES(?,?,?)",(ticker,instrument,utc()))
            pair=db.execute("SELECT instrument FROM market_capture_identity WHERE ticker=?",(ticker,)).fetchone()
            if pair is None or pair[0]!=instrument:
                raise ValueError("Observed capture identity is already bound")


def capture_market(w,mapping,*,start=None,end=None):
    """Archive provider response and append only new or changed logical values.

    mapping is an explicit ticker -> stable instrument ID declaration. Mapping
    is not independently verified and must not be inferred from today's ticker.
    By default request only the latest completed session. Historical backfills
    get today's real receipt and conservative availability, never backdated.
    """
    if not isinstance(mapping,dict) or not mapping or len(mapping)>100:
        raise ValueError("Provide a nonempty explicit ticker-to-instrument mapping")
    if len(set(mapping.values()))!=len(mapping):
        raise ValueError("Instrument mapping must be one-to-one")
    mapping={identifier(k):identifier(v) for k,v in mapping.items()}
    if any(k!=k.upper() or k.startswith("CTX:") for k in mapping):
        raise ValueError("Use uppercase provider tickers, not context aliases")
    _bind_identities(w,mapping)
    day=latest_completed().date().isoformat()
    end=end or day
    start=start or end
    dataset="capture-market:"+",".join(sorted(mapping))
    raw=None
    try:
        data,raw,spec=collect_market(list(mapping),start,end)
        # Keep the adjusted V1 export and the unadjusted provider-returned bars
        # together as one archived snapshot before parsing the incremental rows.
        snapshot=w.ingest(dataset,"prices","yfinance",
            data,raw=raw,spec={**spec,"identity_mapping":mapping})
        observed=snapshot["observed_at"]
        payload=json.loads(raw)
        expected={d.date().isoformat() for d in sessions(start,end)}
        if set(payload)!=set(mapping):
            raise ValueError("Unexpected provider instrument response")
        store=RecordStore(w)
        prior=store.asof(PROVIDER,observed,start=start,end=end,instruments=list(mapping.values()))
        old={(r.instrument_id,r.kind,r.metric,r.effective_on):r for r in prior.itertuples(index=False)}
        rows=[]
        for ticker,instrument in sorted(mapping.items()):
            f=pd.read_csv(io.StringIO(payload[ticker]))
            if f.empty or not {"Open","High","Low","Close","Volume"}.issubset(f.columns):
                raise ValueError("Missing raw provider OHLCV")
            seen=set()
            for _,bar in f.iterrows():
                day=str(bar.iloc[0])[:10]
                if day in seen or not start<=day<=end:
                    raise ValueError("Duplicate or out-of-range provider bar")
                seen.add(day)
                if not all(pd.notna(bar[col]) and math.isfinite(float(bar[col])) for col in ("Open","High","Low","Close","Volume")):
                    raise ValueError("Incomplete raw OHLCV; checkpoint not advanced")
                if not 0<float(bar["Low"])<=min(float(bar["Open"]),float(bar["Close"])) or float(bar["High"])<max(float(bar["Open"]),float(bar["Close"])) or float(bar["Volume"])<0:
                    raise ValueError("Invalid raw OHLCV; checkpoint not advanced")
                for col,(kind,metric,unit) in METRICS.items():
                    if col not in f:
                        continue
                    value=bar[col]
                    if pd.isna(value):
                        if kind=="action":
                            continue
                        value=None
                    else:
                        value=float(value)
                        if not math.isfinite(value):
                            raise ValueError("Non-finite provider value")
                        if kind=="action" and value==0:
                            # Zero means no event in this response, not certified
                            # action coverage. A prior positive event disappearing
                            # is not silently deleted: preserve and flag it.
                            key=(instrument,kind,metric,day)
                            if key in old:
                                raise ValueError("Provider action disappeared; manual reconciliation required")
                            continue
                    key=(instrument,kind,metric,day)
                    previous=old.get(key)
                    if previous is not None:
                        previous_value=None if pd.isna(previous.value) else float(previous.value)
                        if previous_value==value:
                            continue
                        revision=int(previous.revision)+1
                    else:
                        revision=0
                    source="YF:"+snapshot["snapshot"]+":"+ticker+":"+metric
                    rows.append([instrument,kind,metric,day,observed,observed,revision,value,unit,source])
            if seen!=expected:
                raise ValueError("Raw session coverage mismatch; checkpoint not advanced")
        if rows:
            result=store.ingest(PROVIDER,csv_bytes(pd.DataFrame(rows,columns=COLUMNS)))
        else:
            result={"batch":None,"added":0,"duplicates":0}
        return {**result,"provider":PROVIDER,"snapshot":snapshot["snapshot"],"observed_at":observed,
                "start":start,"end":end,"publication_precision":"observed_upper_bound",
                "membership":"not_inferred","source_certification":"not_independently_verified"}
    except Exception as exc:
        # Keep the previous immutable snapshot, but never hide a failed capture.
        # Error types are safe to log; exception strings may contain provider secrets.
        w.failure(dataset,"yfinance",type(exc).__name__,raw=raw)
        raise
