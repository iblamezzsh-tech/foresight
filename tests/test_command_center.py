import json
import sqlite3
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from threading import Thread
from http.client import HTTPConnection
from http.server import HTTPServer

from foresight.command_center import read_report, snapshot, ledger_snapshot
from foresight.command_center_ui import render, handler_for

MID = "a" * 24
NOW = datetime(2026, 12, 10, tzinfo=timezone.utc)


def report():
    return {"model_id": MID, "version": "test", "horizon_sessions": 3,
            "forecast_as_of": "2026-12-01", "observation_cutoff": "2026-12-01T21:00:00+00:00",
            "forecasts": [{"symbol": "<script>x</script>", "as_of": "2026-12-01",
                           "target_session": "2026-12-04", "p_up": .7,
                           "p_not_up": .3, "status": "abstain", "return_interval90": [-.1, .2]}]}


class CommandCenterTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.path = self.root / "forecast.json"
        self.path.write_text(json.dumps(report()))

    def test_real_report_projection_and_escaping(self):
        state = snapshot(self.path, completed="2026-12-09", now=NOW)
        self.assertEqual(state["forecast"]["abstentions"], 1)
        self.assertEqual(state["forecast"]["target_status"], "matured")
        self.assertFalse(state["live_approval"])
        self.assertEqual(state["modules"]["Data Intelligence"]["status"], "not_reported")
        page = render(state)
        self.assertNotIn("<script>x</script>", page)
        self.assertIn("&lt;script&gt;", page)
        self.assertIn("70.0%", page)
        self.assertIn("historical output", page)

    def test_bad_and_mismatched_reports(self):
        state = snapshot(self.path, model_id="b"*24, completed="2026-12-09", now=NOW)
        self.assertIsNone(state["forecast"])
        self.assertEqual(state["sources"]["report"]["status"], "model_mismatch")
        for value in (float("nan"), 1.1, True):
            data = report()
            data["forecasts"][0]["p_up"] = value
            self.path.write_text(json.dumps(data))
            self.assertEqual(snapshot(self.path, now=NOW)["sources"]["report"]["status"], "error")

    def test_journal_partial_is_not_hidden(self):
        path = self.root / "forecast.jsonl"
        path.write_text(json.dumps(report()) + "\n")
        self.assertEqual(read_report(path)["model_id"], MID)
        with path.open("a") as stream:
            stream.write('{"model_id":')
        self.assertEqual(snapshot(path, now=NOW)["sources"]["report"]["status"], "error")

    def test_registry_does_not_load_artifacts(self):
        dest = self.root / MID
        dest.mkdir()
        (dest / "manifest.json").write_text(json.dumps({"model_id": MID, "horizon": 3}))
        (dest / "model.joblib").write_bytes(b"not a pickle")
        state = snapshot(self.path, self.root, completed="2026-12-09", now=NOW)
        model = state["sources"]["registry"]["models"][0]
        self.assertTrue(model["artifact_present"])
        self.assertFalse(model["integrity_verified"])

    def test_ledger_uses_real_schema_and_never_creates_missing_db(self):
        from foresight.ledger import SCHEMA
        path = self.root / "ledger.db"
        with sqlite3.connect(path) as db:
            db.executescript(SCHEMA)
            for mid, symbol in ((MID,"A"),(MID,"B"),(MID+":baseline:neutral","A")):
                db.execute("INSERT INTO forecasts VALUES (?,?,?,?,?,?,?,?,?)",
                           (mid,symbol,"2026-12-01","2026-12-04",3,"2026-12-01T22:00:00+00:00",.7,100,"abstain"))
            db.execute("INSERT INTO outcomes VALUES (?,?,?,?,?,?)",
                       (MID,"A","2026-12-01",3,"2026-12-04T22:00:00+00:00",.02))
        before = path.read_bytes()
        state = ledger_snapshot(path, MID, "2026-12-09")
        self.assertEqual(state["counts"]["total"], 2)
        self.assertEqual(state["counts"]["matured_unsettled"], 1)
        self.assertAlmostEqual(state["counts"]["brier"], .09)
        self.assertEqual(path.read_bytes(), before)
        missing = self.root / "missing.db"
        self.assertEqual(snapshot(self.path, ledger=missing, completed="2026-12-09", now=NOW)["sources"]["ledger"]["status"], "unavailable")
        self.assertFalse(missing.exists())

    def test_http_read_only_host_and_routes(self):
        state = snapshot(self.path, completed="2026-12-09", now=NOW)
        with HTTPServer(("127.0.0.1", 0), handler_for(lambda: state, 8765)) as server:
            thread = Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                def request(method, path, host="localhost:8765"):
                    conn = HTTPConnection("127.0.0.1", server.server_port, timeout=3)
                    try:
                        conn.request(method, path, headers={"Host": host})
                        response = conn.getresponse()
                        return response.status, response.read(), response.getheader("Cache-Control")
                    finally:
                        conn.close()
                status, body, cache = request("GET", "/api/snapshot")
                self.assertEqual(status, 200)
                self.assertEqual(json.loads(body)["selected_model"], MID)
                self.assertEqual(cache, "no-store")
                self.assertEqual(request("GET", "/", "example.org")[0], 403)
                self.assertEqual(request("GET", "/?file=secret")[0], 404)
                self.assertEqual(request("POST", "/")[0], 405)
            finally:
                server.shutdown()
                thread.join()


if __name__ == "__main__":
    unittest.main()
