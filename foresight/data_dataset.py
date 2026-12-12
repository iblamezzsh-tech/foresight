"""Versioned research datasets from validated native market maintenance captures.

Retrospective vendor-adjusted prices are not historical point-in-time evidence.
Nothing here trains, selects, promotes or registers a model.
"""
from __future__ import annotations

from contextlib import closing
import io
import json
import math
from pathlib import Path

import pandas as pd

from .core import read_prices
from .data_intelligence import atomic_write, canonical, csv_bytes, digest, utc
from .data_operations import _config, _setup, _target
from .data_records import RecordStore
from .sessions import latest_completed, sessions

SCHEMA = 1
CONTEXT = {"SPY", "QQQ"}
EXCLUDED = {"VIX": "index contract absent from frozen Engine; no equity volume substituted"}
PRICE_COLUMNS = ["date", "symbol", "close", "volume", "open", "high", "low"]
HORIZON = 3


def _captures(w, ticker, instrument, cutoff):
    """Select successful maintenance receipts, not merely archived raw attempts."""
    _setup(w)
    dataset = "capture-market:" + ticker
    with closing(w.connect()) as db:
        logs = db.execute("""SELECT at,detail FROM data_maintenance_log
            WHERE job=? AND status='success' AND at<=? ORDER BY id DESC""",
            ("market:"+instrument, cutoff)).fetchall()
        chosen = {}
        for row in logs:
            detail = json.loads(row["detail"])
            key = (detail["start"], detail["end"])
            if key not in chosen:
                chosen[key] = (row["at"], detail)
        failures = db.execute("""SELECT MAX(observed_at) FROM failures
            WHERE dataset=? AND provider='yfinance' AND observed_at<=?""",
            (dataset, cutoff)).fetchone()[0]
        latest_bad = db.execute("""SELECT at,status FROM data_maintenance_log
            WHERE job=? AND at<=? AND status IN ('success','failed')
            ORDER BY id DESC LIMIT 1""", ("market:"+instrument,cutoff)).fetchone()
    if not chosen:
        raise ValueError("No successful capture for "+ticker)
    if latest_bad is not None and latest_bad["status"]=="failed":
        raise ValueError("Latest maintenance failed for "+ticker)
    latest_receipt = max(at for at,_ in chosen.values())
    if failures and failures >= latest_receipt:
        raise ValueError("Unresolved provider failure for "+ticker)
    for at,detail in sorted(chosen.values(),key=lambda x:x[1]["start"]):
        # At completion, the snapshot and record capture must both exist.
        # A direct capture racing maintenance must not silently replace it.
        meta,body = w.snapshot(dataset,at)
        if (meta["id"]!=detail["snapshot"] or meta["kind"]!="prices" or
            meta["provider"]!="yfinance" or meta["spec"].get("identity_mapping")!={ticker:instrument} or
            meta["spec"].get("start")!=detail["start"] or meta["spec"].get("end")!=detail["end"]):
            raise ValueError("Capture lineage mismatch for "+ticker)
        yield meta,read_prices(io.BytesIO(body))


def assemble_prices(w, plan, cutoff, *, live=False, max_age_hours=24):
    """Assemble bounded, non-conflicting adjusted snapshots with explicit scope.

    Strict overlap equality is intentional: no undocumented rescaling across
    vendor revisions. If an adjustment changes history, recollect a coherent
    archive in an isolated workspace. No interpolation or inferred membership.
    """
    mapping,start,_,_ = _config(plan)
    cutoff = utc(cutoff)
    if cutoff>utc():
        raise ValueError("Future archive cutoff")
    if not math.isfinite(max_age_hours) or max_age_hours<=0:
        raise ValueError("Invalid live freshness bound")
    latest = latest_completed(pd.Timestamp(cutoff)).date().isoformat()
    end = _target(plan,latest)
    if live and end!=latest:
        raise ValueError("Live data must end at the latest completed session")
    if not live and end>"2024-12-31":
        raise ValueError("Historical development must end before protected 2025 window")
    if set(mapping)&{"VIX","^VIX"}:
        raise ValueError("VIX is excluded from the compatible price contract")
    if not set(mapping)-CONTEXT:
        raise ValueError("At least one prediction target is required")
    RecordStore(w).verify()
    parts, sources, coverage = [], [], {}
    for ticker,instrument in sorted(mapping.items()):
        expected = sessions(plan.get("start_by_ticker",{}).get(ticker,start),end)
        if not len(expected):
            raise ValueError("No applicable sessions for "+ticker)
        chunks = []
        latest_end_receipt = None
        for meta,frame in _captures(w,ticker,instrument,cutoff):
            if not set(PRICE_COLUMNS).issubset(frame) or set(frame.symbol)!={ticker}:
                raise ValueError("Incompatible OHLCV capture for "+ticker)
            frame = frame.loc[frame.date.isin(expected),PRICE_COLUMNS]
            if frame.empty:
                continue
            chunks.append(frame)
            sources.append({"ticker":ticker,"instrument_id":instrument,
                "snapshot":meta["id"],"raw_sha":meta["raw_sha"],
                "normalized_sha":meta["normalized_sha"],"observed_at":meta["observed_at"],
                "start":meta["spec"]["start"],"end":meta["spec"]["end"]})
            if pd.Timestamp(end) in set(frame.date):
                latest_end_receipt=max(latest_end_receipt or meta["observed_at"],meta["observed_at"])
        if not chunks:
            raise ValueError("No prices within requested range for "+ticker)
        frame = pd.concat(chunks,ignore_index=True).drop_duplicates()
        if frame.duplicated(["date","symbol"]).any():
            raise ValueError("Conflicting adjusted-price overlaps for "+ticker)
        actual = pd.DatetimeIndex(frame.date).sort_values()
        missing = expected.difference(actual)
        coverage[ticker]={"rows":len(actual),"expected":len(expected),
            "fraction":len(actual)/len(expected),"first":actual[0].date().isoformat(),
            "last":actual[-1].date().isoformat(),"missing_sessions":len(missing)}
        # Native Engine rejects gaps. Never weaken it to hit a coverage target.
        if len(missing):
            raise ValueError("Missing sessions for "+ticker+": "+str(len(missing)))
        if live and (latest_end_receipt is None or
            (pd.Timestamp(cutoff)-pd.Timestamp(latest_end_receipt)).total_seconds()>max_age_hours*3600):
            raise ValueError("Stale latest-session capture for "+ticker)
        if ticker in CONTEXT:
            frame=frame.assign(symbol="CTX:"+ticker)
        parts.append(frame)
    prices=read_prices(io.BytesIO(csv_bytes(pd.concat(parts,ignore_index=True))))
    return prices,{"start":start,"end":end,"cutoff":cutoff,"coverage":coverage,
                   "sources":sources,"excluded_context":EXCLUDED,
                   "universe_selection":"declared_current_universe_not_survivorship_free"}


def native_features(prices, end):
    """Use the same public normalization and V3 panel as native Engine."""
    from .engine import normalize
    from .intelligence import panel
    normalized,events = normalize(prices,None,end)
    frame,cols=panel(normalized,events,HORIZON,world_version=3)
    cols=list(cols)
    if (not cols or len(cols)!=len(set(cols)) or
        set(cols)&{"date","symbol","target","label_end","future_return","partition"}):
        raise ValueError("Incompatible native feature contract")
    if not set(cols).issubset(frame) or frame.duplicated(["date","symbol"]).any():
        raise ValueError("Invalid native feature schema")
    if any(not pd.api.types.is_numeric_dtype(frame[c]) for c in cols):
        raise ValueError("Non-numeric native feature")
    return frame,cols


def build_dataset(w, plan, cutoff, out, *, kind="historical", validation_start=None,
                  max_age_hours=24):
    if kind not in {"historical","live","prospective"}:
        raise ValueError("Unsupported dataset kind")
    historical=kind=="historical"
    if historical != (validation_start is not None):
        raise ValueError("Only historical datasets require a validation start")
    prices,scope=assemble_prices(w,plan,cutoff,live=not historical,max_age_hours=max_age_hours)
    frame,cols=native_features(prices,scope["end"])
    frame=frame.sort_values(["date","symbol"]).reset_index(drop=True)
    keys=["date","symbol"]
    if historical:
        split=pd.Timestamp(validation_start)
        if split not in set(frame.date) or split<=frame.date.min():
            raise ValueError("Validation start must be an interior session")
        labels=frame.loc[frame.target.notna() & frame.label_end.notna(),
                         keys+["label_end","target"]].copy()
        labels=labels.loc[(labels.date>=split)|(labels.label_end<split)]
        labels=labels.assign(partition=labels.date.ge(split).map({True:"validation",False:"train"}))
        if set(labels.partition)!={"train","validation"}:
            raise ValueError("Both label partitions must be nonempty")
        if (labels.label_end>pd.Timestamp(scope["end"])).any():
            raise ValueError("Outcome exceeds archive date range")
        # Derive the exchange horizon once for the entire dataset.
        calendar=sessions(scope["start"],scope["end"])
        targets=pd.Series(calendar[HORIZON:],index=calendar[:-HORIZON])
        if not labels.label_end.eq(labels.date.map(targets)).all():
            raise ValueError("Outcome horizon mismatch")
        features=frame[keys+cols].merge(labels[keys+["partition"]],on=keys,how="left",validate="one_to_one")
        features["partition"]=features.partition.fillna("unlabeled_or_purged")
    else:
        features=frame.loc[frame.date==pd.Timestamp(scope["end"]),keys+cols].copy()
        targets={t for t in plan["mapping"] if t not in CONTEXT}
        if set(features.symbol)!=targets:
            raise ValueError("Incomplete latest Engine cohort")
        labels=None
    if features.empty:
        raise ValueError("Empty candidate dataset")
    files={"prices.csv":csv_bytes(prices),"features.csv":csv_bytes(features)}
    if labels is not None:
        files["labels.csv"]=csv_bytes(labels)
    manifest={"schema":SCHEMA,"dataset_kind":kind,"horizon":HORIZON,"native_world_version":3,
        "feature_columns":cols,"feature_dtypes":{c:str(features[c].dtype) for c in cols},
        "missing_values":{c:int(features[c].isna().sum()) for c in cols},
        "feature_rows":len(features),"label_rows":0 if labels is None else len(labels),
        "partition_counts":{} if labels is None else {k:int(v) for k,v in labels.partition.value_counts().items()},
        "validation_start":validation_start,"scope":scope,"plan":plan,"max_age_hours":max_age_hours,
        "files":{name:digest(body) for name,body in files.items()},
        "evidence":"retrospective_vendor_adjusted_not_historical_pit" if historical else "receipt_bounded_archive_not_certified",
        "quality_gate":{"session_coverage_passed":True,"native_schema_validated":True,
                        "independent_certification":False,"production_eligible":False},
        "labels_availability":"outcome within captured range; actual receipt bounded by archive cutoff" if historical else "no_labels"}
    manifest["dataset_id"]=digest(canonical(manifest).encode())
    manifest["created_at"]=utc()
    destination=Path(out)
    destination.mkdir(parents=True,exist_ok=False)
    for name,body in files.items():
        atomic_write(destination/name,body)
    # Manifest is the commit marker: interrupted writes cannot validate.
    atomic_write(destination/"manifest.json",(canonical(manifest)+"\n").encode())
    return manifest


def validate_dataset(out):
    destination=Path(out)
    manifest=json.loads((destination/"manifest.json").read_text())
    identity={k:v for k,v in manifest.items() if k not in {"dataset_id","created_at"}}
    if manifest.get("schema")!=SCHEMA or digest(canonical(identity).encode())!=manifest.get("dataset_id"):
        raise ValueError("Dataset manifest integrity failure")
    expected={"prices.csv","features.csv"}
    if manifest.get("dataset_kind")=="historical":
        expected.add("labels.csv")
    if set(manifest["files"])!=expected:
        raise ValueError("Dataset file contract mismatch")
    for name,sha in manifest["files"].items():
        if digest((destination/name).read_bytes())!=sha:
            raise ValueError("Dataset payload integrity failure: "+name)
    return {"dataset_id":manifest["dataset_id"],"integrity":"ok",
            "production_eligible":False}
