"""Versioned local data warehouse. Observation time is not publication time."""
from __future__ import annotations

import hashlib
import io
import json
import os
import sqlite3
import tempfile
from contextlib import closing
from datetime import date, datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from .core import read_prices, read_events
from .sessions import sessions, latest_completed

SCHEMA = 1
VINTAGE_COLS = ["series", "date", "realtime_start", "realtime_end", "value"]


def utc(value=None):
    t = pd.Timestamp.now(tz="UTC") if value is None else pd.Timestamp(value)
    if t.tzinfo is None:
        raise ValueError("An explicit timezone is required")
    return t.tz_convert("UTC").isoformat(timespec="microseconds")


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def csv_bytes(frame):
    return frame.to_csv(index=False, lineterminator="\n", date_format="%Y-%m-%d",
                        float_format="%.17g").encode("utf-8")


def atomic_write(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp = tempfile.mkstemp(prefix=".staging-", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(temp, path)
    finally:
        if os.path.exists(temp):
            os.unlink(temp)


def validate_vintages(frame):
    if not set(VINTAGE_COLS).issubset(frame):
        raise ValueError("Missing vintage columns")
    frame = frame[VINTAGE_COLS].copy()
    for c in ("date", "realtime_start", "realtime_end"):
        frame[c] = frame[c].map(lambda x: date.fromisoformat(str(x)).isoformat())
    frame["series"] = frame.series.astype("string").str.strip()
    if frame.series.isna().any() or (frame.series == "").any():
        raise ValueError("Missing series")
    frame["value"] = pd.to_numeric(frame.value.replace(".", np.nan), errors="raise")
    if np.isinf(frame.value).any() or (frame.realtime_start > frame.realtime_end).any():
        raise ValueError("Invalid vintage interval or value")
    frame = frame.drop_duplicates().sort_values(["series", "date", "realtime_start"])
    if frame.duplicated(["series", "date", "realtime_start"]).any():
        raise ValueError("Conflicting vintage records")
    previous = frame.groupby(["series", "date"]).realtime_end.shift()
    if (previous.notna() & (previous >= frame.realtime_start)).any():
        raise ValueError("Overlapping vintage intervals")
    return frame.reset_index(drop=True)


def vintage_asof(frame, day):
    """Provider-reported historical reconstruction, NOT observed-time evidence.
    Only dates strictly before the cutoff day are used (release time unknown).
    """
    cutoff = date.fromisoformat(str(day))
    from datetime import timedelta
    prior = (cutoff - timedelta(days=1)).isoformat()
    f = validate_vintages(frame)
    return f.loc[(f.realtime_start <= prior) & (f.realtime_end >= prior) &
                 (f.date <= prior)].reset_index(drop=True)


def validate(kind, data, spec, observed):
    """Reject malformed data; report suspicious but potentially legitimate values."""
    warnings = []
    if kind == "prices":
        f = read_prices(io.BytesIO(data))
        from .sessions import validate_sessions
        from .context import split_context
        split_context(f)
        validate_sessions(f)
        if f.date.max() > latest_completed(pd.Timestamp(observed)):
            raise ValueError("Incomplete or future market session")
        if "start" in spec or "end" in spec or "symbols" in spec:
            if not all(k in spec for k in ("start", "end", "symbols")):
                raise ValueError("Price coverage requires start, end and symbols")
            wanted = sessions(spec["start"], spec["end"])
            if not len(wanted) or set(f.symbol) != set(spec["symbols"]):
                raise ValueError("Requested symbol/session coverage not met")
            for symbol, g in f.groupby("symbol"):
                if not pd.DatetimeIndex(g.date).equals(wanted):
                    raise ValueError("Incomplete requested sessions: " + symbol)
        else:
            warnings.append("requested_coverage_unknown")
        returns = f.groupby("symbol").close.pct_change(fill_method=None)
        if (returns.abs() > .5).any():
            warnings.append("large_price_moves_require_corporate_action_review")
        if (f.volume == 0).any():
            warnings.append("zero_volume")
        report = {"rows": len(f), "symbols": sorted(f.symbol.unique()),
                  "start": f.date.min().date().isoformat(), "end": f.date.max().date().isoformat(),
                  "warnings": warnings}
    elif kind == "events":
        f = read_events([io.BytesIO(data)])
        if f.available_on.isna().any() or (f.available_on != f.available_on.dt.normalize()).any():
            raise ValueError("Invalid event availability date")
        # Next-day publication proxies may be later than collection; export filters them.
        if not f.empty and f.available_on.max() > pd.Timestamp(observed).tz_localize(None).normalize() + pd.Timedelta(days=3):
            raise ValueError("Unexpected future event availability")
        warnings.append("event_absence_is_not_certified_zero")
        report = {"rows": len(f), "symbols": sorted(f.symbol.unique()),
                  "kinds": sorted(f.kind.unique()), "warnings": warnings}
    elif kind == "vintages":
        f = validate_vintages(pd.read_csv(io.BytesIO(data), dtype={"series": str}))
        if f.empty:
            raise ValueError("Empty vintage dataset")
        if (f.realtime_start > pd.Timestamp(observed).date().isoformat()).any():
            raise ValueError("Future vintage start")
        report = {"rows": len(f), "series": sorted(f.series.unique()),
                  "missing": int(f.value.isna().sum()),
                  "warnings": ["provider_reported_vintage_not_intraday_release_timestamp"]}
    else:
        raise ValueError("Unknown dataset kind")
    return csv_bytes(f), report


class Warehouse:
    """SQLite transactions, content-addressed payloads, immutable observations.
    Local single-writer warehouse, no external database service required.
    """
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self.connect()) as db, db:
            version = db.execute("PRAGMA user_version").fetchone()[0]
            if version not in (0, SCHEMA):
                raise ValueError("Unsupported warehouse schema")
            db.executescript("""
                CREATE TABLE IF NOT EXISTS payloads(
                  sha TEXT PRIMARY KEY, body BLOB NOT NULL);
                CREATE TABLE IF NOT EXISTS snapshots(
                  id TEXT PRIMARY KEY, dataset TEXT NOT NULL, kind TEXT NOT NULL,
                  provider TEXT NOT NULL, spec TEXT NOT NULL, raw_sha TEXT NOT NULL REFERENCES payloads(sha),
                  normalized_sha TEXT NOT NULL REFERENCES payloads(sha), quality TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS observations(
                  dataset TEXT NOT NULL, observed_at TEXT NOT NULL, snapshot TEXT NOT NULL REFERENCES snapshots(id),
                  PRIMARY KEY(dataset, observed_at));
                CREATE INDEX IF NOT EXISTS observation_lookup ON observations(dataset, observed_at DESC);
                CREATE TABLE IF NOT EXISTS failures(
                  id INTEGER PRIMARY KEY, dataset TEXT NOT NULL, observed_at TEXT NOT NULL,
                  provider TEXT NOT NULL, raw_sha TEXT REFERENCES payloads(sha), reason TEXT NOT NULL);
                CREATE INDEX IF NOT EXISTS failure_lookup ON failures(dataset,provider,observed_at DESC);
            """)
            db.execute("PRAGMA user_version=1")

    def connect(self):
        db = sqlite3.connect(self.path, timeout=30)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys=ON")
        db.execute("PRAGMA journal_mode=WAL")
        db.execute("PRAGMA synchronous=FULL")
        return db

    @staticmethod
    def _put(db, data):
        sha = digest(data)
        db.execute("INSERT OR IGNORE INTO payloads VALUES (?,?)", (sha, data))
        return sha

    def failure(self, dataset, provider, reason, raw=None):
        with closing(self.connect()) as db, db:
            sha = self._put(db, raw) if raw is not None else None
            db.execute("INSERT INTO failures(dataset,observed_at,provider,raw_sha,reason) VALUES(?,?,?,?,?)",
                       (dataset, utc(), provider, sha, reason))

    def ingest(self, dataset, kind, provider, data, *, raw=None, spec=None):
        if not all(isinstance(x, str) and x.strip() for x in (dataset, provider)):
            raise ValueError("Dataset and provider are required")
        observed = utc()
        spec = dict(spec or {})
        raw = data if raw is None else raw
        try:
            normalized, report = validate(kind, data, spec, observed)
        except (ValueError, TypeError, KeyError, OverflowError) as exc:
            # No provider URLs, credentials or arbitrary error messages in logs.
            self.failure(dataset, provider, type(exc).__name__, raw)
            raise
        raw_sha, norm_sha = digest(raw), digest(normalized)
        manifest = {"schema": SCHEMA, "dataset": dataset, "kind": kind, "provider": provider,
                    "spec": spec, "raw_sha": raw_sha, "normalized_sha": norm_sha}
        sid = digest(canonical(manifest).encode())
        with closing(self.connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            existing = db.execute("SELECT s.kind,s.provider FROM observations o JOIN snapshots s ON s.id=o.snapshot WHERE o.dataset=? LIMIT 1", (dataset,)).fetchone()
            if existing and (existing["kind"], existing["provider"]) != (kind, provider):
                raise ValueError("Dataset kind/provider is immutable; use another dataset name")
            self._put(db, raw)
            self._put(db, normalized)
            db.execute("INSERT OR IGNORE INTO snapshots VALUES(?,?,?,?,?,?,?,?)",
                       (sid, dataset, kind, provider, canonical(spec), raw_sha, norm_sha, canonical(report)))
            db.execute("INSERT OR IGNORE INTO observations VALUES(?,?,?)", (dataset, observed, sid))
            actual = db.execute("SELECT snapshot FROM observations WHERE dataset=? AND observed_at=?",
                                (dataset, observed)).fetchone()[0]
            if actual != sid:
                raise ValueError("Conflicting observation timestamp")
        return {**manifest, "snapshot": sid, "observed_at": observed, "quality": report}

    def snapshot(self, dataset, cutoff=None):
        cutoff = utc(cutoff)
        if pd.Timestamp(cutoff) > pd.Timestamp(utc()):
            raise ValueError("Snapshot cutoff cannot be in the future")
        with closing(self.connect()) as db:
            row = db.execute("""
                SELECT s.*,o.observed_at FROM observations o JOIN snapshots s ON s.id=o.snapshot
                WHERE o.dataset=? AND o.observed_at<=? ORDER BY o.observed_at DESC LIMIT 1
                """, (dataset, cutoff)).fetchone()
            if row is None:
                raise ValueError("No snapshot observed by cutoff")
            row = dict(row)
            for key in ("raw_sha", "normalized_sha"):
                body = db.execute("SELECT body FROM payloads WHERE sha=?", (row[key],)).fetchone()
                if body is None or digest(body[0]) != row[key]:
                    raise ValueError("Snapshot payload checksum mismatch")
                if key == "normalized_sha":
                    normalized = body[0]
        row["spec"] = json.loads(row["spec"])
        identity = {"schema": SCHEMA, **{k: row[k] for k in ("dataset","kind","provider","spec","raw_sha","normalized_sha")}}
        if digest(canonical(identity).encode()) != row["id"]:
            raise ValueError("Snapshot manifest checksum mismatch")
        row["quality"] = json.loads(row["quality"])
        row["cutoff"] = cutoff
        return row, normalized

    def raw_snapshot(self,dataset,cutoff=None):
        row,_ = self.snapshot(dataset,cutoff)
        with closing(self.connect()) as db:
            body=db.execute("SELECT body FROM payloads WHERE sha=?",(row["raw_sha"],)).fetchone()
            if body is None or digest(body[0])!=row["raw_sha"]:
                raise ValueError("Raw payload checksum mismatch")
            return row,body[0]

    def export(self, dataset, cutoff, out, *, max_age_hours=None):
        row, data = self.snapshot(dataset, cutoff)
        age = (pd.Timestamp(row["cutoff"]) - pd.Timestamp(row["observed_at"])).total_seconds()/3600
        if max_age_hours is not None and (not np.isfinite(max_age_hours) or max_age_hours < 0 or age > max_age_hours):
            raise ValueError("Snapshot freshness requirement not met")
        # Filter event availability against US market-close date, not UTC midnight.
        if row["kind"] == "events":
            f = read_events([io.BytesIO(data)])
            day = latest_completed(pd.Timestamp(row["cutoff"]))
            data = csv_bytes(f.loc[f.available_on <= day])
        elif row["kind"] == "prices":
            f = read_prices(io.BytesIO(data))
            day = latest_completed(pd.Timestamp(row["cutoff"]))
            if f.date.max() != day or not (f.groupby("symbol").date.max()==day).all():
                raise ValueError("Price dataset does not cover latest completed session at cutoff")
        row.update(export_sha=digest(data), age_hours=age,
                   evidence="observed_snapshot_not_historical_rowwise_pit_certification")
        atomic_write(out, data)
        atomic_write(str(out)+".manifest.json", (canonical(row)+"\n").encode())
        return row

    def verify(self):
        with closing(self.connect()) as db:
            if db.execute("PRAGMA integrity_check").fetchone()[0] != "ok":
                raise ValueError("Warehouse database integrity check failed")
            if db.execute("PRAGMA foreign_key_check").fetchone() is not None:
                raise ValueError("Warehouse foreign key check failed")
            count = 0
            for sha, body in db.execute("SELECT sha,body FROM payloads"):
                if digest(body) != sha:
                    raise ValueError("Payload checksum mismatch")
                count += 1
            snapshots = 0
            for r in db.execute("SELECT * FROM snapshots"):
                manifest = {"schema":SCHEMA, **{k:r[k] for k in ("dataset","kind","provider","raw_sha","normalized_sha")}, "spec":json.loads(r["spec"])}
                if digest(canonical(manifest).encode()) != r["id"]:
                    raise ValueError("Manifest checksum mismatch")
                snapshots += 1
        return {"integrity":"ok","payloads":count,"snapshots":snapshots}

    def backup(self, out):
        out = Path(out)
        if out.resolve() == self.path.resolve() or out.exists():
            raise ValueError("Backup target must be a new path")
        out.parent.mkdir(parents=True,exist_ok=True)
        fd, tmp = tempfile.mkstemp(prefix=".backup-",dir=out.parent)
        os.close(fd)
        try:
            with closing(self.connect()) as src, closing(sqlite3.connect(tmp)) as dst:
                src.backup(dst)
                if dst.execute("PRAGMA integrity_check").fetchone()[0] != "ok":
                    raise ValueError("Backup integrity check failed")
            # Do not overwrite an existing backup, even during a race.
            os.link(tmp,out)
        finally:
            if os.path.exists(tmp):
                os.unlink(tmp)
        return {"backup":str(out),"integrity":"ok"}

    def health(self):
        now = pd.Timestamp(utc())
        with closing(self.connect()) as db:
            rows = db.execute("""
                SELECT o.dataset,o.observed_at,s.id,s.provider,s.quality FROM observations o JOIN snapshots s ON s.id=o.snapshot
                WHERE o.observed_at=(SELECT MAX(x.observed_at) FROM observations x WHERE x.dataset=o.dataset)
                ORDER BY o.dataset
                """).fetchall()
            failures = [dict(r) for r in db.execute("SELECT dataset,provider,observed_at,reason FROM failures ORDER BY id DESC LIMIT 100")]
            result = []
            for r in rows:
                r = dict(r)
                r["quality"] = json.loads(r["quality"])
                r["age_hours"] = (now-pd.Timestamp(r["observed_at"])).total_seconds()/3600
                failure=db.execute("SELECT observed_at,reason FROM failures WHERE dataset=? AND provider=? ORDER BY observed_at DESC,id DESC LIMIT 1",
                                   (r["dataset"],r["provider"])).fetchone()
                r["last_failure_at"]=failure["observed_at"] if failure else None
                r["collection_status"]="failed_since_snapshot" if failure and failure["observed_at"]>=r["observed_at"] else "snapshot_available"
                result.append(r)
            return {"schema": SCHEMA, "datasets": result, "recent_failures": failures,
                    "snapshot_count": db.execute("SELECT COUNT(*) FROM snapshots").fetchone()[0],
                    "integrity": db.execute("PRAGMA quick_check").fetchone()[0]}


def reconcile_prices(left, right, tolerance=.005):
    """Compare like-for-like adjusted prices; caller must verify conventions."""
    if not np.isfinite(tolerance) or tolerance < 0:
        raise ValueError("Invalid tolerance")
    a, b = read_prices(left), read_prices(right)
    joined = a.merge(b, on=["symbol", "date"], how="outer", suffixes=("_a", "_b"), indicator=True)
    both = joined._merge == "both"
    delta = (joined.close_a / joined.close_b - 1).abs()
    return {"matched": int(both.sum()), "left_only": int((joined._merge=="left_only").sum()),
            "right_only": int((joined._merge=="right_only").sum()),
            "disagreements": int((both & (delta>tolerance)).sum()),
            "max_relative_difference": float(delta[both].max()) if both.any() else None}


def macro_panel(frame,days):
    """Reconstruct latest published observation per series and session.
    Vintage dates use a one-calendar-day safety lag. Missing newest values
    stay missing rather than falling back to old data. No observed-time claim.
    """
    import heapq
    from datetime import timedelta
    f=validate_vintages(frame)
    dates=sorted({date.fromisoformat(str(d)) for d in days})
    rows=[]
    for series,g in f.groupby("series"):
        candidates=[]
        for row in g.itertuples(index=False):
            obs=date.fromisoformat(row.date)
            begin=date.fromisoformat(row.realtime_start)
            end=date.fromisoformat(row.realtime_end)
            candidates.append((max(obs,begin),obs,begin,end,row.value))
        candidates.sort(key=lambda x:(x[0],x[1],x[2]))
        active=[]
        i=0
        for day in dates:
            prior=day-timedelta(days=1)
            while i<len(candidates) and candidates[i][0]<=prior:
                _,obs,begin,end,value=candidates[i]
                heapq.heappush(active,(-obs.toordinal(),-begin.toordinal(),i,end,value))
                i+=1
            while active and active[0][3]<prior:
                heapq.heappop(active)
            if active:
                obs,begin,_,_,value=active[0]
                rows.append([day.isoformat(),series,date.fromordinal(-obs).isoformat(),
                             date.fromordinal(-begin).isoformat(),value])
            else:
                rows.append([day.isoformat(),series,"","",np.nan])
    return pd.DataFrame(rows,columns=["date","series","observation_date","vintage_start","value"])
