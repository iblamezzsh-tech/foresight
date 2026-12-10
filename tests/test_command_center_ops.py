import json
import sqlite3
import tempfile
import unittest
from datetime import datetime, timezone, timedelta
from pathlib import Path

from foresight.command_center import snapshot, ledger_snapshot
from foresight.command_center_ops import Store, Sampler, checks
from foresight.command_center_ui import render

MID = "a"*24
NOW = datetime(2026,12,10,tzinfo=timezone.utc)


def fixture():
    return {"model_id":MID,"version":"test","forecast_as_of":"2026-12-01","horizon_sessions":3,
            "observation_cutoff":"2026-12-01T21:00:00+00:00","excluded_stale_symbols":[],
            "forecasts":[{"symbol":"A","as_of":"2026-12-01","target_session":"2026-12-04","p_up":.7,"status":"abstain"}]}


class OperationsTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name)
        self.report=self.root/"report.json"
        self.report.write_text(json.dumps(fixture()))
        self.store=Store(self.root/"operations.db",{"test":1})

    def state(self, offset=0, completed="2026-12-09"):
        return snapshot(self.report,completed=completed,now=NOW+timedelta(seconds=offset))

    def test_incident_lifecycle_restart_unknown_and_reopen(self):
        a=self.store.record(self.state())
        self.assertEqual(a["open_count"],2)
        self.assertEqual(a["events"][0]["transition"],"opened")
        reopened=Store(self.root/"operations.db",{"test":1})
        b=reopened.record(self.state(1))
        self.assertEqual(b["incidents"][0]["occurrences"],2)
        unknown=self.state(2)
        unknown["forecast"]=None
        self.assertEqual(reopened.record(unknown)["open_count"],2)
        c=reopened.record(self.state(3,"2026-12-01"))
        self.assertEqual(c["open_count"],0)
        self.assertEqual(c["events"][0]["transition"],"resolved")
        d=reopened.record(self.state(4))
        self.assertEqual(d["incidents"][0]["generation"],2)
        self.assertEqual(len(d["history"]),5)

    def test_out_of_order_and_wrong_scope_rejected(self):
        self.store.record(self.state(1))
        with self.assertRaises(ValueError):
            self.store.record(self.state(0))
        with self.assertRaises(ValueError):
            Store(self.root/"operations.db",{"other":1})

    def test_foreign_db_untouched(self):
        p=self.root/"foreign.db"
        with sqlite3.connect(p) as db:
            db.execute("CREATE TABLE forecasts (p REAL)")
        before=p.read_bytes()
        with self.assertRaises(ValueError):
            Store(p,{"test":1})
        self.assertEqual(p.read_bytes(),before)

    def test_native_autonomy_envelope_and_coverage(self):
        p=self.root/"cycle.jsonl"
        event={"status":"recorded","forecast":fixture(),"collection":{"complete":True}}
        p.write_text(json.dumps(event)+"\n")
        state=snapshot(cycle_path=p,completed="2026-12-03",now=NOW)
        self.assertEqual(state["selected_model"],MID)
        self.assertEqual(checks(state)["operations.cycle"]["outcome"],"pass")
        self.assertEqual(checks(state)["forecast.coverage"]["outcome"],"pass")
        with p.open("a") as f:
            f.write(json.dumps({"status":"collection_failed"})+"\n")
        state=snapshot(cycle_path=p,completed="2026-12-03",now=NOW)
        self.assertIsNone(state["forecast"])
        self.assertEqual(checks(state)["operations.cycle"]["outcome"],"fail")
        ops=self.store.record(state)
        self.assertTrue(any(v["key"]=="source:operations.cycle" for v in ops["incidents"]))
        p.write_text(json.dumps(event)+"\n")
        recovered=snapshot(cycle_path=p,completed="2026-12-01",now=NOW+timedelta(seconds=1))
        ops=self.store.record(recovered)
        self.assertFalse(any(v["key"]=="source:operations.cycle" for v in ops["incidents"]))

    def test_cohort_probability_mismatch(self):
        from foresight.ledger import SCHEMA
        p=self.root/"ledger.db"
        with sqlite3.connect(p) as db:
            db.executescript(SCHEMA)
            db.execute("INSERT INTO forecasts VALUES (?,?,?,?,?,?,?,?,?)",
                       (MID,"A","2026-12-01","2026-12-04",3,"2026-12-01T22:00:00+00:00",.6,100,"abstain"))
        state=snapshot(self.report,ledger=p,completed="2026-12-03",now=NOW)
        check=checks(state)["contract.recorded_cohort"]
        self.assertEqual(check["outcome"],"fail")
        self.assertEqual(check["detail"]["mismatched"],1)

    def test_sampler_failure_exposes_stale_cache(self):
        def fail():
            raise OSError("private path")
        sampler=Sampler(lambda:self.state(),self.store,5)
        sampler.tick()
        self.assertEqual(sampler.get()["monitor"]["status"],"sampling")
        sampler.collect=fail
        sampler.tick()
        state=sampler.get()
        self.assertEqual(state["monitor"]["status"],"degraded")
        self.assertIn("Monitoring degraded",render(state))
        self.assertNotIn("private path",render(state))

    def test_overflow_json_fails_closed(self):
        raw=json.dumps(fixture()).replace('"p_up": 0.7','"p_up": 1e999')
        self.report.write_text(raw)
        self.assertEqual(self.state()["sources"]["report"]["status"],"error")


if __name__=="__main__":
    unittest.main()
