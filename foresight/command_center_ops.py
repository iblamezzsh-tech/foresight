"""Command Center operations: explicit evidence checks and durable incident history.

No changes to engine, ledger, registry or model policy. The only writable DB is
an explicitly configured Command Center database. Monitoring is local.
"""
from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sqlite3
from threading import Event, Lock, Thread
from time import monotonic

APP_ID = 0x46434332
HISTORY_LIMIT = 10000
EVENT_LIMIT = 20000


def encode(data):
    return json.dumps(data, allow_nan=False, sort_keys=True, separators=(",", ":"))


def utc():
    return datetime.now(timezone.utc).isoformat()


def checks(state):
    """Stable check identities; unknown never means healthy or resolves an incident."""
    result = {}
    def put(key, outcome, severity, detail, action):
        result[key] = dict(outcome=outcome, severity=severity, detail=detail, action=action)

    sources = state["sources"]
    for name, src in sources.items():
        status = src["status"]
        outcome = ("pass" if status in ("available", "empty") else
                   "unknown" if status in ("not_configured", "model_required") else "fail")
        put("source."+name, outcome, "critical" if name == "report" else "warning",
            status, "Inspect the configured "+name+" artifact and upstream producer.")
    f = state.get("forecast") or {}
    reg = sources["registry"]
    ledger = sources["ledger"]
    model = state.get("selected_model")
    manifest = next((m for m in reg.get("models", []) if m["model_id"] == model), None)
    put("contract.registry_model",
        "unknown" if not f or reg["status"] not in ("available", "partial") else
        "unknown" if not manifest and reg["status"] == "partial" else
        "pass" if manifest and manifest["horizon"] == f["horizon"] else "fail",
        "critical", {"report_horizon": f.get("horizon"), "registry_horizon": manifest.get("horizon") if manifest else None},
        "Verify selected model ID and horizon against the registry; do not change forecasts.")
    put("contract.artifact_present", "unknown" if not manifest else
        "pass" if manifest["artifact_present"] else "fail", "critical",
        "Presence only; checksum not verified", "Restore the original trusted model artifact.")
    clock = f.get("clock_status")
    put("forecast.clock", "unknown" if not f else "pass" if clock == "recorded" else "fail",
        "critical", clock, "Inspect observation cutoff; do not use future or missing timestamps.")
    origin = f.get("origin_status")
    put("forecast.origin", "unknown" if origin not in ("current","older","future") else
        "pass" if origin == "current" else "fail", "critical" if origin == "future" else "warning", origin,
        "Verify report origin against the latest completed exchange session.")
    target = f.get("target_status")
    put("forecast.target", "unknown" if target not in ("matured", "not_yet_matured") else
        "fail" if target == "matured" else "pass", "warning", target,
        "Generate a fresh research report from current observed data; never relabel history.")
    coverage = state.get("coverage", {})
    excluded = coverage.get("excluded_stale_symbols")
    put("forecast.coverage", "unknown" if not isinstance(excluded, list) else
        "fail" if excluded else "pass", "warning", excluded,
        "Inspect missing exchange sessions and source freshness.")
    c = ledger.get("counts")
    put("ledger.settlement", "unknown" if not c or not c["total"] else
        "fail" if c["matured_unsettled"] else "pass", "warning",
        c["matured_unsettled"] if c else None, "Inspect existing settlement audit; use the native settlement process.")
    cohort = ledger.get("cohort")
    claimed_recorded = (state.get("cycle") or {}).get("status") == "recorded" and bool(f)
    put("contract.recorded_cohort", "unknown" if not cohort else
        ("fail" if claimed_recorded else "unknown") if cohort["recorded"] == 0 else
        "fail" if cohort["missing"] or cohort["unexpected"] or cohort["mismatched"] else "pass",
        "critical", cohort, "Reconcile report against immutable ledger; never backfill an incomplete cohort.")
    cycle = state.get("cycle")
    cycle_status = cycle.get("status") if cycle else None
    put("operations.cycle", "unknown" if not cycle else
        "pass" if cycle_status in ("recorded", "already_recorded", "outside_origin_window") else "fail",
        "warning", cycle_status, "Inspect native autonomous cycle output and source failures.")
    for name, check in result.items():
        check["id"] = name
    return result


def summary(state, checkset):
    f = state.get("forecast") or {}
    c = state["sources"]["ledger"].get("counts", {})
    return {"selected_model": state.get("selected_model"), "origin": f.get("as_of"),
            "forecast_count": f.get("total"), "abstentions": f.get("abstentions"),
            "settled": c.get("settled"), "pending_matured": c.get("matured_unsettled"),
            "brier": c.get("brier"), "checks": {k: v["outcome"] for k,v in checkset.items()}}


class Store:
    """Single configuration per DB; transactions serialize concurrent samplers."""
    def __init__(self, path, scope):
        self.path = Path(path).resolve()
        self.scope = hashlib.sha256(encode(scope).encode()).hexdigest()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.connection() as db:
            db.execute("BEGIN IMMEDIATE")
            app = db.execute("PRAGMA application_id").fetchone()[0]
            tables = db.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
            if app not in (0, APP_ID) or (app == 0 and tables):
                raise ValueError("Not a Command Center database")
            db.execute("PRAGMA application_id="+str(APP_ID))
            db.execute("CREATE TABLE IF NOT EXISTS metadata (key TEXT PRIMARY KEY,value TEXT NOT NULL)")
            db.execute("CREATE TABLE IF NOT EXISTS samples (id INTEGER PRIMARY KEY AUTOINCREMENT, at TEXT NOT NULL, detail TEXT NOT NULL)")
            db.execute("""CREATE TABLE IF NOT EXISTS incidents (
                key TEXT PRIMARY KEY, generation INTEGER NOT NULL, state TEXT NOT NULL,
                opened_at TEXT NOT NULL, last_seen TEXT NOT NULL, resolved_at TEXT,
                occurrences INTEGER NOT NULL, detail TEXT NOT NULL)""")
            db.execute("""CREATE TABLE IF NOT EXISTS events (
                id INTEGER PRIMARY KEY AUTOINCREMENT, at TEXT NOT NULL, key TEXT NOT NULL,
                generation INTEGER NOT NULL, transition TEXT NOT NULL, detail TEXT NOT NULL)""")
            row = db.execute("SELECT value FROM metadata WHERE key='scope'").fetchone()
            if row and row[0] != self.scope:
                raise ValueError("State database belongs to a different monitor configuration")
            db.execute("INSERT OR IGNORE INTO metadata VALUES ('scope',?)",(self.scope,))
            db.commit()

    @contextmanager
    def connection(self):
        db = sqlite3.connect(self.path, timeout=5)
        db.row_factory = sqlite3.Row
        try:
            yield db
        finally:
            db.close()

    def record(self, state):
        at = state["generated_at"]
        checkset = checks(state)
        # A configuration may follow a report whose model changes. Incidents
        # never cross model identity, while source-only failures remain scoped.
        model = state.get("selected_model") or "unselected"
        with self.connection() as db:
            db.execute("BEGIN IMMEDIATE")
            last = db.execute("SELECT at FROM samples ORDER BY id DESC LIMIT 1").fetchone()
            if last and datetime.fromisoformat(at) <= datetime.fromisoformat(last[0]):
                raise ValueError("Out-of-order monitoring sample")
            db.execute("INSERT INTO samples(at,detail) VALUES (?,?)",(at,encode(summary(state,checkset))))
            for key, check in checkset.items():
                scoped = ("source:" if key.startswith("source.") or key == "operations.cycle" else model+":")+key
                old = db.execute("SELECT * FROM incidents WHERE key=?",(scoped,)).fetchone()
                detail = encode(check)
                transition = None
                if check["outcome"] == "fail":
                    if not old or old["state"] == "resolved":
                        gen = old["generation"]+1 if old else 1
                        db.execute("""INSERT OR REPLACE INTO incidents VALUES (?,?, 'open',?,?,NULL,1,?)""",
                                   (scoped,gen,at,at,detail))
                        transition = "opened"
                    else:
                        gen = old["generation"]
                        db.execute("UPDATE incidents SET last_seen=?,occurrences=occurrences+1,detail=? WHERE key=?",
                                   (at,detail,scoped))
                elif check["outcome"] == "pass" and old and old["state"] == "open":
                    gen = old["generation"]
                    db.execute("UPDATE incidents SET state='resolved',resolved_at=? WHERE key=?",(at,scoped))
                    transition = "resolved"
                if transition:
                    db.execute("INSERT INTO events(at,key,generation,transition,detail) VALUES (?,?,?,?,?)",
                               (at,scoped,gen,transition,detail))
            db.execute("DELETE FROM samples WHERE id <= (SELECT COALESCE(MAX(id),0)-? FROM samples)",(HISTORY_LIMIT,))
            db.execute("DELETE FROM events WHERE id <= (SELECT COALESCE(MAX(id),0)-? FROM events)",(EVENT_LIMIT,))
            db.commit()
        return self.view(checkset, model)

    def view(self, checkset=None, model=None):
        with self.connection() as db:
            db.execute("BEGIN")
            history = [dict(row) for row in db.execute("SELECT at,detail FROM samples ORDER BY id DESC LIMIT 120")]
            incidents = [dict(row) for row in db.execute("SELECT * FROM incidents WHERE state='open' ORDER BY opened_at DESC LIMIT 200")]
            events = [dict(row) for row in db.execute("SELECT at,key,generation,transition,detail FROM events ORDER BY id DESC LIMIT 100")]
            count = db.execute("SELECT COUNT(*) FROM incidents WHERE state='open'").fetchone()[0]
        for row in history+incidents+events:
            row["detail"] = json.loads(row["detail"])
        for row in incidents:
            row["current_scope"] = bool(row["key"].startswith("source:") or row["key"].startswith(str(model)+":"))
        return {"checks": checkset or {}, "history": history[::-1], "incidents": incidents,
                "open_count": count, "events": events, "history_limit": HISTORY_LIMIT,
                "event_limit": EVENT_LIMIT}


class Sampler:
    """One bounded polling worker, independent of HTTP traffic."""
    def __init__(self, collect, store, interval=30):
        if type(interval) is not int or not 5 <= interval <= 3600:
            raise ValueError("Sampling interval must be 5..3600 seconds")
        self.collect, self.store, self.interval = collect, store, interval
        self.stop = Event()
        self.lock = Lock()
        self.latest = None
        self.error = None
        self.last_tick = None
        self.worker = None

    def tick(self):
        try:
            state = self.collect()
            state["operations"] = self.store.record(state)
            with self.lock:
                self.latest = state
                self.last_tick = monotonic()
                self.error = None
        except Exception as exc:
            # Do not expose local paths or replace a prior sample with fake data.
            with self.lock:
                self.error = type(exc).__name__

    def get(self):
        with self.lock:
            if self.latest is None:
                raise RuntimeError("No successful monitoring sample")
            age = monotonic()-self.last_tick
            return {**self.latest, "monitor": {"interval_seconds":self.interval,
                "sample_age_seconds":round(age,1),
                "status":"degraded" if self.error or age>2*self.interval else "sampling",
                "error_type":self.error}}

    def __enter__(self):
        self.tick()
        def loop():
            while not self.stop.wait(self.interval):
                self.tick()
        self.worker = Thread(target=loop, name="foresight-command-center-sampler", daemon=True)
        self.worker.start()
        return self

    def __exit__(self, *exc):
        self.stop.set()
        self.worker.join(timeout=5)
