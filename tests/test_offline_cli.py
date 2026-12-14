"""Offline CLI contracts. Every writable fixture belongs to a disposable directory.

The Python audit hook denies socket operations, out-of-tree file writes, SQLite
connections and nested subprocesses. It is a test guard, not an OS sandbox
for arbitrary native extensions. No provider, real data, or historical bundle
is used. The engine intentionally rejects DEMO_* models from the prospective
ledger; an explicit test-only FIXTURE_* namespace exercises the successful
ledger path without altering a bundle or disabling validation. Synthetic
scores produced here are mechanics tests, not evidence.
"""
import csv
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
ROUTES = (
    "demo", "market", "sec", "filings", "macro", "fundamentals", "news",
    "run", "forecast", "settle", "compare", "promote", "rollback",
    "monitor", "review-baselines", "review-experts", "command-center",
    "autonomous", "data",
)
DATA_ROUTES = (
    "import", "market", "alfred", "sec", "export", "vintage", "macro-panel",
    "financial-facts", "capture-market", "records-import", "records-asof",
    "features", "records-compare", "data-monitor", "maintain", "records-verify",
    "health", "verify", "backup", "sync", "forecast", "reconcile",
)

GUARD = r'''
import os
import sys
from pathlib import Path
from urllib.parse import unquote, urlsplit

ROOT = Path(os.environ["FORESIGHT_SMOKE_ROOT"]).resolve()
MARKER = ROOT / "guard-violation"

def deny(event):
    with MARKER.open("a", encoding="utf-8") as f:
        f.write(event + "\n")
    raise PermissionError("Offline smoke guard: " + event)

def inside(path, event, dir_fd=None):
    if isinstance(path, int):
        return
    p = Path(os.fsdecode(path))
    if dir_fd not in (None, -1) and not p.is_absolute():
        # Resolve a relative path against the actual directory descriptor.
        if not sys.platform.startswith("linux"):
            deny(event)
        p = Path("/proc/self/fd") / str(dir_fd) / p
    if not p.resolve().is_relative_to(ROOT):
        deny(event)

def audit(event, args):
    if event.startswith("socket.") or event in (
        "subprocess.Popen", "os.system", "os.posix_spawn", "os.fork",
    ):
        deny(event)
    if event == "open":
        path, mode, flags = args
        if flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND):
            inside(path, event)
    elif event == "sqlite3.connect":
        name = os.fsdecode(args[0])
        if name == ":memory:":
            return
        if name.startswith("file:"):
            name = unquote(urlsplit(name).path)
        inside(name, event)
    elif event in ("os.mkdir", "os.chmod"):
        inside(args[0], event, args[2] if len(args) > 2 else None)
    elif event in ("os.remove", "os.rmdir"):
        inside(args[0], event, args[1] if len(args) > 1 else None)
    elif event in ("os.rename", "os.link"):
        inside(args[0], event, args[2])
        inside(args[1], event, args[3])
    elif event == "os.symlink":
        inside(args[1], event, args[2])
    elif event == "os.utime":
        inside(args[0], event, args[3])
    elif event == "os.truncate":
        inside(args[0], event)

sys.addaudithook(audit)
(ROOT / "guard-ready").write_text("active", encoding="utf-8")
'''

# Only the wall clock is simulated, not the market calendar, record(), settle(),
# model validation, contribution checks, or forecasts. The CLI dispatcher itself
# is the production main(). Real timestamps remain later than this fixture.
CLOCK_CLI = r'''
import sys
from datetime import datetime
from unittest.mock import patch
import pandas as pd
from foresight import sessions

now = pd.Timestamp(sys.argv[1])
real_latest = sessions.latest_completed

class FixtureDatetime(datetime):
    @classmethod
    def now(cls, tz=None):
        result = now.to_pydatetime()
        return result.astimezone(tz) if tz else result.replace(tzinfo=None)

def latest(now_arg=None):
    return real_latest(now if now_arg is None else now_arg)

with patch.object(sessions, "latest_completed", latest):
    from foresight import __main__ as cli, ledger, command_center
    with patch.object(cli, "datetime", FixtureDatetime), \
         patch.object(ledger, "datetime", FixtureDatetime), \
         patch.object(command_center, "datetime", FixtureDatetime):
        sys.argv = ["foresight", *sys.argv[2:]]
        cli.main()
'''


class OfflineCLI:
    def __init__(self, case, root):
        self.case = case
        self.root = root.resolve()
        (root / "sitecustomize.py").write_text(GUARD, encoding="utf-8")
        # Do not inherit provider credentials or any real registry/research DB.
        self.env = {k: v for k, v in os.environ.items() if k.upper() in {
            "PATH", "SYSTEMROOT", "WINDIR", "COMSPEC", "PATHEXT", "LANG",
            "LC_ALL", "LD_LIBRARY_PATH",
        }}
        self.env.update({
            "PYTHONPATH": os.pathsep.join((str(root), str(ROOT))),
            "PYTHONDONTWRITEBYTECODE": "1",
            "FORESIGHT_SMOKE_ROOT": str(root),
            "HOME": str(root), "USERPROFILE": str(root),
            "TMP": str(root), "TEMP": str(root), "TMPDIR": str(root),
            "XDG_CACHE_HOME": str(root / "cache"),
            "XDG_CONFIG_HOME": str(root / "config"),
            "XDG_DATA_HOME": str(root / "local"),
            "APPDATA": str(root / "appdata"),
            "LOCALAPPDATA": str(root / "localappdata"),
            "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1", "NUMEXPR_NUM_THREADS": "1",
        })

    def call(self, *args, clock=None, timeout=120):
        ready = self.root / "guard-ready"
        ready.unlink(missing_ok=True)
        cmd = [sys.executable, "-m", "foresight", *map(str, args)]
        if clock is not None:
            cmd = [sys.executable, "-c", CLOCK_CLI, clock, *map(str, args)]
        result = subprocess.run(
            cmd, cwd=self.root, env=self.env, text=True,
            capture_output=True, timeout=timeout, check=False,
        )
        self.case.assertTrue(ready.is_file(), "Child did not install offline guard")
        violation = self.root / "guard-violation"
        self.case.assertFalse(violation.exists(),
                              violation.read_text() if violation.exists() else "")
        self.case.assertEqual(result.returncode, 0,
                              f"{args}: {result.stderr[-4000:]}\n{result.stdout[-1000:]}")
        return result.stdout

    def report(self, *args, **kwargs):
        return json.loads(self.call(*args, **kwargs))


class OfflineCLITests(unittest.TestCase):
    def test_every_cli_help_without_network(self):
        self.assertEqual(len(ROUTES), 19)
        self.assertEqual(len(DATA_ROUTES), 22)
        with tempfile.TemporaryDirectory(prefix="foresight-help-") as tmp:
            cli = OfflineCLI(self, Path(tmp))
            for args in [(), *((r,) for r in ROUTES),
                         *(("data", r) for r in DATA_ROUTES)]:
                with self.subTest(route=args):
                    output = cli.call(*args, "--help", timeout=30)
                    self.assertIn("usage:", output.lower())
            self.assertFalse((Path(tmp) / "artifacts").exists())
            self.assertFalse((Path(tmp) / "data").exists())

    def test_synthetic_demo_is_rejected_by_prospective_ledger(self):
        from foresight.ledger import record
        with tempfile.TemporaryDirectory(prefix="foresight-rejected-") as tmp:
            path = Path(tmp) / "never-created.sqlite"
            with self.assertRaisesRegex(ValueError, "Synthetic models cannot enter prospective evaluation"):
                record(path, {}, {"synthetic": True})
            self.assertFalse(path.exists())

    def test_offline_demo_to_command_center(self):
        import pandas as pd
        import pandas_market_calendars as mcal
        from foresight.stacking import EXPERTS
        from foresight.bandit import POLICY as BANDIT
        from foresight.adaptive_fusion import POLICY as FUSION

        with tempfile.TemporaryDirectory(prefix="foresight-e2e-") as tmp:
            root = Path(tmp).resolve()
            cli = OfflineCLI(self, root)
            demo, train, inputs = (root / n for n in ("demo.csv", "train.csv", "origin.csv"))
            outcomes = root / "settlement.csv"
            registry, journal, ledger = (root / n for n in ("registry", "journal.jsonl", "ledger.sqlite"))
            forecast_file = root / "forecast.json"
            cli.call("demo", "--out", demo)
            with demo.open(newline="", encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 2400)
            self.assertEqual({r["symbol"] for r in rows}, {"DEMO_A", "DEMO_B", "DEMO_C"})
            days = sorted({r["date"] for r in rows})
            self.assertEqual(len(days), 800)
            # The last three sessions are withheld from BOTH training and
            # saved forecast. Training additionally stops before the origin.
            origin, target = days[-4], days[-1]
            training_end = days[-5]
            symbols = {"FIXTURE_A", "FIXTURE_B", "FIXTURE_C"}
            for row in rows:
                row["symbol"] = row["symbol"].replace("DEMO_", "FIXTURE_", 1)
            for path, cutoff in ((train, training_end), (inputs, origin)):
                with path.open("w", newline="", encoding="utf-8") as f:
                    writer = csv.DictWriter(f, fieldnames=list(rows[0]))
                    writer.writeheader()
                    writer.writerows(r for r in rows if r["date"] <= cutoff)
            self.assertFalse(outcomes.exists())
            schedule = mcal.get_calendar("NASDAQ").schedule(start_date=training_end, end_date=target)
            def clock(day):
                return (schedule.loc[pd.Timestamp(day), "market_close"] +
                        pd.Timedelta(minutes=1)).isoformat()
            run = cli.report("run", "--prices", train, "--horizon", 3,
                             "--registry", registry, "--journal", journal,
                             clock=clock(training_end), timeout=240)
            mid = run["model_id"]
            self.assertRegex(mid, r"^[a-f0-9]{24}$")
            self.assertLess(run["holdout_end"], origin)
            self.assertTrue(run["research_only"])
            self.assertEqual({r["symbol"] for r in run["forecasts"]}, symbols)
            self.assertEqual(len(run["forecasts"]), 3)
            self.assertEqual([json.loads(s) for s in journal.read_text().splitlines()], [run])
            model = registry / mid / "model.joblib"
            before = {p.relative_to(registry): hashlib.sha256(p.read_bytes()).hexdigest()
                      for p in registry.rglob("*") if p.is_file()}
            self.assertTrue(model.is_file())
            self.assertFalse(ledger.exists())
            forecast = cli.report("forecast", "--model-id", mid, "--registry", registry,
                                  "--prices", inputs, "--ledger", ledger,
                                  clock=clock(origin))
            self.assertEqual(forecast["model_id"], mid)
            self.assertEqual(forecast["forecast_as_of"], origin)
            self.assertEqual(len(forecast["forecasts"]), 3)
            self.assertEqual({r["symbol"] for r in forecast["forecasts"]}, symbols)
            self.assertEqual(forecast["ledger"]["inserted"], 3)
            self.assertEqual(forecast["ledger"]["baseline_inserted"], 15)
            self.assertFalse(forecast["review_state"]["live_approval"])
            expected = {}
            for row in forecast["forecasts"]:
                sym = row["symbol"]
                self.assertEqual(row["target_session"], target)
                self.assertEqual(row["status"], "abstain")
                self.assertEqual(set(row["baseline_probabilities"]),
                                 {"neutral", "historical", "ticker_prior", "momentum", "trailing_frequency"})
                self.assertEqual(set(row["expert_probabilities"]), set(EXPERTS))
                expected[(mid, sym)] = row["p_up"]
                expected[(mid + ":policy:reference_core_v1", sym)] = row["cognitive_core"]["reference_p"]
                for group, kind in (("baseline_probabilities", "baseline"), ("expert_probabilities", "expert")):
                    for name, value in row[group].items():
                        expected[(mid + ":" + kind + ":" + name, sym)] = value
                for name, entry in row["research_experts"].items():
                    if entry["p_up"] is not None:
                        expected[(mid + ":research:" + name, sym)] = entry["p_up"]
                expected[(mid + ":policy:" + BANDIT, sym)] = row["bandit_shadow"]["p_up"]
                expected[(mid + ":policy:" + FUSION, sym)] = row["adaptive_fusion"]["p_up"]
            self.assertEqual(forecast["ledger"]["expert_inserted"], 3 * len(EXPERTS))
            self.assertEqual(forecast["ledger"]["bandit_inserted"], 3)
            self.assertEqual(forecast["ledger"]["fusion_inserted"], 3)
            self.assertEqual(sum(forecast["ledger"][k] for k in (
                "inserted", "baseline_inserted", "expert_inserted", "research_inserted",
                "bandit_inserted", "fusion_inserted")), len(expected))
            with sqlite3.connect(ledger) as db:
                recorded = db.execute("SELECT model_id,symbol,origin,target,horizon,p FROM forecasts").fetchall()
                self.assertEqual(len(recorded), len(expected))
                self.assertEqual({(r[0], r[1]): r[5] for r in recorded}, expected)
                self.assertEqual({(r[2], r[3], r[4]) for r in recorded}, {(origin, target, 3)})
                self.assertEqual(db.execute("SELECT COUNT(*) FROM outcomes").fetchone()[0], 0)

            # Release withheld outcomes only after every forecast has been recorded.
            with outcomes.open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
            settled = cli.report("settle", "--prices", outcomes, "--ledger", ledger,
                                 clock=clock(target))
            self.assertEqual(settled, {"settled": len(expected), "missing_prices": 0,
                                       "origin_price_revisions": 0, "reconciled_revisions": 0})
            frame = pd.read_csv(outcomes).set_index(["symbol", "date"]).close
            actual = {s: float(frame.loc[(s, target)] / frame.loc[(s, origin)] - 1) for s in symbols}
            with sqlite3.connect(ledger) as db:
                recorded_outcomes = db.execute("SELECT model_id,symbol,origin,horizon,actual_return FROM outcomes").fetchall()
                self.assertEqual(len(recorded_outcomes), len(expected))
                self.assertEqual({(r[0], r[1]) for r in recorded_outcomes}, set(expected))
                for _, sym, day, h, value in recorded_outcomes:
                    self.assertEqual((day, h), (origin, 3))
                    self.assertAlmostEqual(value, actual[sym], places=12)
            monitor = cli.report("monitor", "--ledger", ledger, "--model-id", mid, clock=clock(target))
            self.assertEqual(monitor, {"dates": 1, "unsettled_matured": 0,
                                       "status": "insufficient_prospective_history"})
            forecast_file.write_text(json.dumps(forecast, allow_nan=False), encoding="utf-8")
            snapshot = cli.report("command-center", "--snapshot", "--report", forecast_file,
                                  "--registry", registry, "--ledger", ledger,
                                  "--model-id", mid, clock=clock(target))
            self.assertEqual(snapshot["selected_model"], mid)
            self.assertEqual(snapshot["sources"]["report"]["status"], "available")
            self.assertEqual(snapshot["sources"]["registry"]["status"], "available")
            self.assertEqual(snapshot["forecast"]["total"], 3)
            self.assertEqual(snapshot["forecast"]["target_status"], "matured")
            self.assertTrue(snapshot["research_only"])
            self.assertFalse(snapshot["live_approval"])
            source = snapshot["sources"]["ledger"]
            self.assertEqual(source["status"], "available")
            self.assertEqual(source["counts"]["total"], 3)
            self.assertEqual(source["counts"]["settled"], 3)
            self.assertEqual(source["counts"]["settled_origins"], 1)
            self.assertEqual(source["counts"]["matured_unsettled"], 0)
            brier = sum((expected[(mid, s)] - int(actual[s] > 0)) ** 2 for s in symbols) / 3
            self.assertAlmostEqual(source["counts"]["brier"], brier, places=12)
            self.assertEqual({k: source["cohort"][k] for k in
                              ("recorded", "expected", "missing", "unexpected", "mismatched")},
                             {"recorded": 3, "expected": 3, "missing": 0, "unexpected": 0, "mismatched": 0})
            self.assertEqual([json.loads(s) for s in journal.read_text().splitlines()], [run])
            self.assertEqual({p.relative_to(registry): hashlib.sha256(p.read_bytes()).hexdigest()
                              for p in registry.rglob("*") if p.is_file()}, before)
            self.assertFalse((root / "guard-violation").exists())
            self.assertFalse((root / "artifacts").exists())
            self.assertFalse((root / "data").exists())


if __name__ == "__main__":
    unittest.main()
