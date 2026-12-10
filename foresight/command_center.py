"""Read-only Command Center. Never loads model pickle or changes research state."""
from __future__ import annotations

import argparse
from contextlib import closing
from datetime import date, datetime, timezone
import json
import math
from pathlib import Path
import re
import sqlite3
import time

MAX_REPORT = 16 * 1024 * 1024
MAX_MANIFEST = 256 * 1024
MAX_ROWS = 200
MODEL_ID = re.compile(r"[a-f0-9]{24}")
MODULES = {
    "Data Intelligence": ("data_intelligence", "pit_data", "reproducibility"),
    "Information Intelligence": ("research",),
    "World-State & Feature Intelligence": ("world_state", "features", "drift"),
    "Prediction Core": ("forecasts", "cognitive_core"),
    "Research & Validation": ("evidence", "metrics", "scenario_research", "calibration"),
    "Learning & Memory": ("ledger", "review_state", "online_learning", "adaptive_fusion", "bandit"),
    "Reliability & Operations": ("observation_cutoff", "excluded_stale_symbols"),
}


def _reject_constant(value):
    raise ValueError("Non-finite JSON number")


def _pairs(items):
    result = {}
    for key, value in items:
        if key in result:
            raise ValueError("Duplicate JSON key")
        result[key] = value
    return result


def _read(path, limit):
    with Path(path).open("rb") as stream:
        data = stream.read(limit + 1)
    if len(data) > limit:
        raise ValueError("Artifact exceeds size limit")
    return data


def _float(value):
    parsed = float(value)
    if not math.isfinite(parsed):
        raise ValueError("Non-finite JSON number")
    return parsed


def _decode(data):
    return json.loads(data, parse_constant=_reject_constant, parse_float=_float, object_pairs_hook=_pairs)


def _number(value):
    return type(value) in (float, int) and math.isfinite(value)


def _date(value):
    if not isinstance(value, str) or date.fromisoformat(value).isoformat() != value:
        raise ValueError("Invalid session date")
    return value


def _clock(value):
    stamp = datetime.fromisoformat(value)
    if stamp.tzinfo is None:
        raise ValueError("Naive observation clock")
    return stamp.astimezone(timezone.utc)


def _report(data):
    if not isinstance(data, dict) or not isinstance(data.get("model_id"), str) or not MODEL_ID.fullmatch(data["model_id"]):
        raise ValueError("Invalid forecast model identity")
    if type(data.get("horizon_sessions")) is not int or data["horizon_sessions"] < 1:
        raise ValueError("Invalid horizon")
    origin = _date(data.get("forecast_as_of"))
    rows = data.get("forecasts")
    if not isinstance(rows, list) or not rows or len(rows) > 10000:
        raise ValueError("Invalid forecast panel")
    symbols = set()
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Invalid forecast row")
        symbol = row.get("symbol")
        if not isinstance(symbol, str) or not 1 <= len(symbol) <= 80 or symbol in symbols:
            raise ValueError("Invalid or duplicate forecast symbol")
        symbols.add(symbol)
        if _date(row.get("as_of")) != origin or _date(row.get("target_session")) <= origin:
            raise ValueError("Inconsistent forecast sessions")
        p = row.get("p_up")
        if not _number(p) or not 0 <= p <= 1:
            raise ValueError("Invalid probability")
        if row.get("status") not in ("abstain", "research_signal"):
            raise ValueError("Unknown forecast status")
        interval = row.get("return_interval90")
        if interval is not None and (not isinstance(interval, list) or len(interval) != 2
            or not all(_number(v) for v in interval) or interval[0] > interval[1]):
            raise ValueError("Invalid return interval")
        if "p_not_up" in row and (not _number(row["p_not_up"]) or abs(p + row["p_not_up"] - 1) > 1e-7):
            raise ValueError("Incoherent direction probabilities")
    return data


def read_report(path):
    """Accept one JSON report, or the latest complete record of a JSONL journal.
    A partial final record is not silently substituted with an older forecast.
    """
    path = Path(path)
    if path.suffix.lower() == ".jsonl":
        with path.open("rb") as stream:
            stream.seek(0, 2)
            size = stream.tell()
            stream.seek(max(0, size - MAX_REPORT - 1))
            raw = stream.read(MAX_REPORT + 1)
        if size > MAX_REPORT:
            cut = raw.find(b"\n")
            if cut < 0:
                raise ValueError("Journal record exceeds size limit")
            raw = raw[cut + 1:]
        lines = raw.splitlines()
        if not lines:
            raise ValueError("Empty journal")
        return _report(_decode(lines[-1]))
    return _report(_decode(_read(path, MAX_REPORT)))


def _registry(root, preferred):
    root = Path(root)
    if not root.is_dir():
        raise FileNotFoundError("Registry unavailable")
    records = []
    errors = 0
    truncated = False
    # Do not follow symlinks or load joblib. Registry flags are recorded claims.
    paths = []
    for i, path in enumerate(root.iterdir()):
        if i >= 2000:
            truncated = True
            break
        if MODEL_ID.fullmatch(path.name) and path.is_dir() and not path.is_symlink():
            paths.append(path)
    if preferred and preferred not in {p.name for p in paths}:
        p = root / preferred
        if p.is_dir() and not p.is_symlink():
            paths.append(p)
    for path in paths:
        try:
            f = path / "manifest.json"
            if f.is_symlink():
                raise ValueError("Symlink manifest")
            m = _decode(_read(f, MAX_MANIFEST))
            if m.get("model_id") != path.name or type(m.get("horizon")) is not int:
                raise ValueError("Manifest identity mismatch")
            records.append({k: m.get(k) for k in ("model_id", "version", "horizon",
                "holdout_start", "holdout_end", "fresh_holdout", "historical_evidence",
                "distribution_evidence", "experiment_history", "implementation_sha256",
                "artifact_sha256") } | {"artifact_present": (path / "model.joblib").is_file(),
                "integrity_verified": False})
        except (OSError, ValueError, TypeError, AttributeError, RecursionError):
            errors += 1
    records.sort(key=lambda m: (m["model_id"] == preferred, str(m["holdout_end"]), m["model_id"]), reverse=True)
    return {"status": "partial" if errors or truncated or len(records) > MAX_ROWS else "available",
            "manifest_errors": errors, "total_scanned_models": len(records), "models": records[:MAX_ROWS],
            "integrity_verified": False}


def ledger_snapshot(path, model_id, completed, forecast=None):
    """Read a single consistent SQLite snapshot, without schema creation."""
    if not MODEL_ID.fullmatch(model_id):
        raise ValueError("Invalid model ID")
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError("Ledger unavailable")
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True, timeout=2)) as db:
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA query_only=ON")
        deadline = time.monotonic() + 2.0
        db.set_progress_handler(lambda: int(time.monotonic() > deadline), 1000)
        db.execute("BEGIN")
        counts = dict(db.execute("""
            SELECT COUNT(*) AS total, COUNT(o.model_id) AS settled,
            COALESCE(SUM(CASE WHEN o.model_id IS NULL AND f.target<=? THEN 1 ELSE 0 END),0) AS matured_unsettled,
            COUNT(DISTINCT CASE WHEN o.model_id IS NOT NULL THEN f.origin END) AS settled_origins,
            AVG(CASE WHEN o.model_id IS NOT NULL THEN
              (f.p-(CASE WHEN o.actual_return>0 THEN 1.0 ELSE 0.0 END)) *
              (f.p-(CASE WHEN o.actual_return>0 THEN 1.0 ELSE 0.0 END)) END) AS brier
            FROM forecasts f LEFT JOIN outcomes o USING(model_id,symbol,origin,horizon)
            WHERE f.model_id=?
        """, (completed, model_id)).fetchone())
        rows = [dict(row) for row in db.execute("""
            SELECT f.symbol,f.origin,f.target,f.horizon,f.created_at,f.p,f.status,
                   o.settled_at,o.actual_return
            FROM forecasts f LEFT JOIN outcomes o USING(model_id,symbol,origin,horizon)
            WHERE f.model_id=? ORDER BY f.origin DESC,f.symbol,f.horizon LIMIT ?
        """, (model_id, MAX_ROWS))]
        cohort = None
        if forecast:
            # Exact same read transaction as outcome aggregates; compare every
            # symbol, not just the first 200 displayed rows.
            recorded = {r["symbol"]:dict(r) for r in db.execute("""
                SELECT symbol,target,p FROM forecasts
                WHERE model_id=? AND origin=? AND horizon=?
            """,(model_id,forecast["forecast_as_of"],forecast["horizon_sessions"]))}
            expected = {r["symbol"]:r for r in forecast["forecasts"]}
            shared = recorded.keys() & expected.keys()
            mismatches = sorted(s for s in shared if
                recorded[s]["target"] != expected[s]["target_session"] or
                abs(recorded[s]["p"]-expected[s]["p_up"]) > 1e-10)
            missing = sorted(expected.keys()-recorded.keys())
            unexpected = sorted(recorded.keys()-expected.keys())
            cohort = {"recorded":len(recorded),"expected":len(expected),
                      "missing":len(missing),"unexpected":len(unexpected),"mismatched":len(mismatches),
                      "missing_examples":missing[:20],"unexpected_examples":unexpected[:20],
                      "mismatch_examples":mismatches[:20]}
        audits = []
        if db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='settlement_audit'").fetchone():
            audits = [dict(row) for row in db.execute("""
                SELECT symbol,origin,horizon,observed_at,status FROM settlement_audit
                WHERE model_id=? ORDER BY id DESC LIMIT 30
            """, (model_id,))]
        db.rollback()
    return {"status": "available" if counts["total"] else "empty",
            "model_id": model_id, "last_completed_session": completed,
            "counts": counts, "rows": rows, "audit": audits, "row_limit": MAX_ROWS, "cohort": cohort,
            "metric_scope": "All recorded settled rows for selected model; descriptive, not a validated edge"}


def _failure(exc):
    return {"status": "unavailable" if isinstance(exc, FileNotFoundError) else "error",
            "error_type": type(exc).__name__}


def read_cycle(path):
    """Native autonomy.run emits a JSONL envelope; accept the latest event."""
    path = Path(path)
    if path.suffix.lower() == ".jsonl":
        with path.open("rb") as stream:
            stream.seek(0,2)
            size = stream.tell()
            stream.seek(max(0,size-MAX_REPORT-1))
            raw = stream.read(MAX_REPORT+1)
        if size > MAX_REPORT:
            cut = raw.find(b"\n")
            if cut < 0:
                raise ValueError("Cycle event exceeds size limit")
            raw = raw[cut+1:]
        lines = raw.splitlines()
        if not lines:
            raise ValueError("Empty cycle journal")
        event = _decode(lines[-1])
    else:
        event = _decode(_read(path,MAX_REPORT))
    if not isinstance(event,dict) or not isinstance(event.get("status"),str):
        raise ValueError("Invalid autonomous cycle")
    return event


def snapshot(report_path=None, registry=None, ledger=None, model_id=None, completed=None, now=None, cycle_path=None):
    now = now or datetime.now(timezone.utc)
    if model_id is not None and not MODEL_ID.fullmatch(model_id):
        raise ValueError("Invalid model ID")
    result = {"schema": 1, "generated_at": now.isoformat(), "research_only": True,
              "live_approval": False, "alerts": [], "sources": {}}
    alerts = result["alerts"]
    data = None
    if report_path:
        try:
            data = read_report(report_path)
            result["sources"]["report"] = {"status": "available"}
        except (OSError, ValueError, TypeError, OverflowError, RecursionError) as exc:
            result["sources"]["report"] = _failure(exc)
            alerts.append("Forecast report is unavailable or invalid.")
    else:
        result["sources"]["report"] = {"status": "not_configured"}
    result["cycle"] = None
    if cycle_path:
        try:
            cycle = read_cycle(cycle_path)
            result["cycle"] = {k:cycle[k] for k in ("status","origin","collection","maintenance","information_capture","settlement","continual_research","error_type","consecutive_failures") if k in cycle}
            result["sources"]["cycle"] = {"status":"available"}
            # A successful cycle can be the report producer when no explicit
            # report was configured; failure never reuses an earlier result.
            if not report_path and cycle.get("forecast") is not None:
                data = _report(cycle["forecast"])
                result["sources"]["report"] = {"status":"available","producer":"autonomous"}
        except (OSError,ValueError,TypeError,OverflowError,RecursionError) as exc:
            result["sources"]["cycle"] = _failure(exc)
    selected = model_id or (data["model_id"] if data else None)
    result["selected_model"] = selected
    if data and selected != data["model_id"]:
        alerts.append("Forecast report belongs to a different model; panel hidden.")
        data = None
        result["sources"]["report"] = {"status": "model_mismatch"}
    result["forecast"] = None
    result["coverage"] = {"excluded_stale_symbols": data.get("excluded_stale_symbols") if data else None}
    result["modules"] = {}
    if data:
        cutoff = data.get("observation_cutoff")
        clock_status = "unknown"
        try:
            stamp = _clock(cutoff)
            clock_status = "future" if stamp > now else "recorded"
        except (ValueError, TypeError, OverflowError):
            pass
        if clock_status != "recorded":
            alerts.append("Forecast observation clock is missing, invalid or in the future.")
        latest_target = max(row["target_session"] for row in data["forecasts"])
        try:
            if completed is None:
                from .sessions import latest_completed
                completed = latest_completed(now).date().isoformat()
        except (ValueError, RuntimeError, ImportError, OSError):
            completed = None
        origin_status = ("unknown" if completed is None else "older" if data["forecast_as_of"] < completed else "future" if data["forecast_as_of"] > completed else "current")
        if origin_status == "older":
            alerts.append("Forecast origin precedes the latest completed session.")
        elif origin_status == "future":
            alerts.append("Forecast origin is later than the latest completed session.")
        if completed is not None and latest_target <= completed:
            alerts.append("Forecast target has matured; this is historical output, not a current signal.")
        if data.get("excluded_stale_symbols"):
            alerts.append("Engine excluded stale symbols; inspect coverage.")
        result["forecast"] = {"model_id": selected, "version": data.get("version"),
            "as_of": data["forecast_as_of"], "horizon": data["horizon_sessions"],
            "observation_cutoff": cutoff, "clock_status": clock_status, "origin_status": origin_status,
            "target_status": ("unknown" if completed is None else "matured" if latest_target <= completed else "not_yet_matured"),
            "total": len(data["forecasts"]),
            "abstentions": sum(row["status"] == "abstain" for row in data["forecasts"]),
            "rows": data["forecasts"][:MAX_ROWS],
            "review_state": data.get("review_state"), "created_at": data.get("created_at")}
    for module, keys in MODULES.items():
        evidence = {k: data[k] for k in keys if data and k in data and data[k] is not None}
        if "forecasts" in evidence:
            evidence["forecasts"] = {"rows": len(evidence["forecasts"])}
        result["modules"][module] = {"status": "reported" if evidence else "not_reported",
                                     "evidence": evidence}
    if registry:
        try:
            result["sources"]["registry"] = _registry(registry, selected)
        except (OSError, ValueError) as exc:
            result["sources"]["registry"] = _failure(exc)
    else:
        result["sources"]["registry"] = {"status": "not_configured"}
    if ledger and selected:
        try:
            if completed is None:
                from .sessions import latest_completed
                completed = latest_completed(now).date().isoformat()
            result["sources"]["ledger"] = ledger_snapshot(ledger, selected, _date(completed), data)
            if result["sources"]["ledger"]["counts"]["matured_unsettled"]:
                alerts.append("Recorded forecasts have matured without settlement.")
        except (OSError, ValueError, sqlite3.Error, RuntimeError, ImportError) as exc:
            result["sources"]["ledger"] = _failure(exc)
    else:
        result["sources"]["ledger"] = {"status": "model_required" if ledger else "not_configured"}
    for name in ("registry", "ledger"):
        if result["sources"][name]["status"] in ("error", "unavailable", "partial"):
            alerts.append(name.capitalize() + " has incomplete or unavailable evidence.")
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", help="Engine forecast JSON or run JSONL journal")
    parser.add_argument("--registry", default="artifacts/registry")
    parser.add_argument("--ledger", help="Existing prospective SQLite ledger")
    parser.add_argument("--model-id")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--snapshot", action="store_true", help="Print JSON and exit")
    parser.add_argument("--cycle-journal", help="Existing native autonomy output JSON/JSONL")
    parser.add_argument("--state", help="Dedicated Command Center SQLite state; enables persistent monitoring")
    parser.add_argument("--interval", type=int, default=30, help="Monitor seconds, 5..3600")
    args = parser.parse_args(argv)
    if args.model_id is not None and not MODEL_ID.fullmatch(args.model_id):
        parser.error("invalid model ID")
    if not 1024 <= args.port <= 65535:
        parser.error("port must be between 1024 and 65535")
    if not 5 <= args.interval <= 3600:
        parser.error("interval must be 5..3600 seconds")
    from .command_center_ops import checks, Store, Sampler
    def collect():
        return snapshot(args.report, args.registry, args.ledger, args.model_id, cycle_path=args.cycle_journal)
    store = None
    if args.state:
        def resolved(path):
            return str(Path(path).resolve()) if path else None
        scope = {k:resolved(getattr(args,k)) for k in ("report","registry","ledger","cycle_journal")}
        scope["model_id"] = args.model_id
        destination = resolved(args.state)
        if destination in scope.values() or Path(destination).is_relative_to(Path(args.registry).resolve()):
            parser.error("state must be separate from source artifacts and registry")
        store = Store(args.state,scope)
    def collect_once():
        state = collect()
        state["operations"] = store.record(state) if store else {"checks":checks(state)}
        return state
    if args.snapshot:
        print(json.dumps(collect_once(), indent=2, allow_nan=False))
    else:
        from .command_center_ui import serve
        if store:
            with Sampler(collect,store,args.interval) as sampler:
                serve(sampler.get,args.port)
        else:
            serve(collect_once,args.port)


if __name__ == "__main__":
    main()
