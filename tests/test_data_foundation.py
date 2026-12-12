"""Offline synthetic tests for bounded Data Foundation operations."""
import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stdout, redirect_stderr
from pathlib import Path
from unittest.mock import patch, Mock

import pandas as pd
from foresight.data_intelligence import Warehouse, csv_bytes, canonical, utc
from foresight.data_records import RecordStore
from foresight.data_operations import maintain, monitor
from foresight.data_capture import PROVIDER
from foresight.data_pipeline import sync, ADAPTERS
from foresight.sessions import sessions


class FoundationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.w = Warehouse(Path(self.tmp.name) / "warehouse.db")

    def fixture_market(self, symbols, start, end):
        days = sessions(start, end)
        raw = {}
        frames = []
        for symbol in symbols:
            bars = pd.DataFrame({"Open": 100., "High": 102., "Low": 99., "Close": 101.,
                                 "Adj Close": 101., "Volume": 1000.,
                                 "Dividends": 0., "Stock Splits": 0.}, index=days)
            raw[symbol] = bars.to_csv()
            frames.append(pd.DataFrame({"date": days.strftime("%Y-%m-%d"), "symbol": symbol,
                                        "open": 100., "high": 102., "low": 99.,
                                        "close": 101., "volume": 1000.}))
        return (csv_bytes(pd.concat(frames)), canonical(raw).encode(),
                {"start": start, "end": end, "symbols": symbols})

    def test_historical_collection_resume_and_observation_boundary(self):
        plan = {"mapping": {"AAA": "ID1", "BBB": "ID2"}, "start": "2024-07-01",
                "start_by_ticker": {"BBB": "2024-07-03"}, "end": "2024-07-06",
                "max_catchup_sessions": 2}
        with patch("foresight.data_operations.latest_completed", return_value=pd.Timestamp("2024-07-08")), \
             patch("foresight.data_capture.collect_market", side_effect=self.fixture_market) as provider:
            first = maintain(self.w, plan)
            self.assertFalse(first["complete"])
            self.assertEqual(first["jobs"][0]["checkpoint"], "2024-07-02")
            self.assertEqual(first["jobs"][1]["checkpoint"], "2024-07-05")
            second = maintain(self.w, plan)
            self.assertTrue(second["complete"])
            self.assertEqual(second["target_session"], "2024-07-05")
            self.assertEqual(second["scope"], "historical")
            self.assertEqual(provider.call_count, 3)
            self.assertTrue(maintain(self.w, plan)["complete"])
            self.assertEqual(provider.call_count, 3)
            store = RecordStore(self.w)
            count = store.verify()["records"]
            self.assertEqual(count, 30)
            self.assertTrue(maintain(self.w, plan, force=True)["complete"])
            self.assertEqual(store.verify()["records"], count)
            self.assertTrue(monitor(self.w, plan)["healthy"])
            self.assertEqual(monitor(self.w, plan)["scope"], "historical")
            self.assertTrue(store.asof(PROVIDER, "2024-07-05T23:00:00Z").empty)
            self.assertTrue(store.asof(PROVIDER, "2024-07-05T23:00:00Z",
                mode="reconstructed", archive_cutoff=utc()).empty)
            self.assertEqual(self.w.verify()["integrity"], "ok")

    def test_future_range_rejected_before_collection(self):
        plan = {"mapping": {"AAA": "ID1"}, "start": "2024-07-01", "end": "2024-07-09"}
        with patch("foresight.data_operations.latest_completed", return_value=pd.Timestamp("2024-07-08")), \
             patch("foresight.data_operations.capture_market") as capture:
            with self.assertRaisesRegex(ValueError, "latest completed"):
                maintain(self.w, plan)
            capture.assert_not_called()

    def test_failed_refresh_invalidates_cache(self):
        data, raw, spec = self.fixture_market(["AAA"], "2024-07-01", "2024-07-02")
        good = Mock(return_value=(data, raw, spec))
        job = {"dataset": "prices", "adapter": "market", "args": {}, "refresh_hours": 24}
        with patch.dict(ADAPTERS, {"market": ("prices", "fixture", good)}):
            self.assertEqual(sync(self.w, [job])["jobs"][0]["status"], "collected")
            self.assertEqual(sync(self.w, [job])["jobs"][0]["status"], "fresh")
            self.w.failure("prices", "fixture", "synthetic_failure")
            self.assertEqual(sync(self.w, [job])["jobs"][0]["status"], "collected")
            self.assertEqual(good.call_count, 2)

    def test_missing_credentials_report_blockers_and_continue(self):
        data, raw, spec = self.fixture_market(["AAA"], "2024-07-01", "2024-07-02")
        good = Mock(return_value=(data, raw, spec))
        jobs = [{"dataset": "macro", "adapter": "alfred", "args": {}},
                {"dataset": "fundamentals", "adapter": "sec", "args": {}},
                {"dataset": "prices", "adapter": "market", "args": {}}]
        with patch.dict(os.environ, {"FRED_API_KEY": "", "SEC_USER_AGENT": ""}), \
             patch.dict(ADAPTERS, {"market": ("prices", "fixture", good)}):
            result = sync(self.w, jobs)
        self.assertFalse(result["complete"])
        self.assertEqual([r["status"] for r in result["jobs"]], ["blocked", "blocked", "collected"])
        self.assertEqual(result["jobs"][0]["required_env"], "FRED_API_KEY")
        self.assertEqual(result["jobs"][1]["required_env"], "SEC_USER_AGENT")
        good.assert_called_once()

    def test_cli_validate_and_news_alias(self):
        from foresight.data_cli import main
        with redirect_stdout(io.StringIO()) as out:
            main(["--db", str(self.w.path), "validate"])
        self.assertEqual(json.loads(out.getvalue())["records"]["integrity"], "ok")
        universe = Path(self.tmp.name) / "universe.json"
        universe.write_text('{"AAA":{"aliases":["Example Corp"]}}')
        with patch("foresight.information_capture.collect",
                   return_value=[{"symbol":"AAA","status":"partial","records":1}]) as collect, \
             redirect_stdout(io.StringIO()) as out, redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit) as exc:
                main(["--db", str(self.w.path), "news", "--archive",
                      str(Path(self.tmp.name)/"news.db"), "--universe", str(universe)])
        self.assertEqual(exc.exception.code, 1)
        self.assertFalse(json.loads(out.getvalue())["complete"])
        self.assertTrue(collect.call_args.kwargs["yahoo"])


if __name__ == "__main__":
    unittest.main()
