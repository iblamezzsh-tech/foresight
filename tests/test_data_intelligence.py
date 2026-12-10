import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch, Mock

import pandas as pd

from foresight.data_intelligence import (Warehouse, csv_bytes, vintage_asof,
    validate_vintages, reconcile_prices, digest)
from foresight.data_providers import get

T0 = "2024-07-03T21:00:00.000000+00:00"
T1 = "2024-07-05T21:00:00.000000+00:00"
PRICES = b"date,symbol,close,volume\n2024-07-02,X,100,1000\n2024-07-03,X,101,1000\n"
SPEC = {"start":"2024-07-02","end":"2024-07-03","symbols":["X"]}


class DataTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.w = Warehouse(self.root/"data.db")

    def ingest(self, data=PRICES, at=T0, **kwargs):
        with patch("foresight.data_intelligence.utc", return_value=at):
            return self.w.ingest("market","prices","test",data,spec=SPEC,**kwargs)

    def test_observed_snapshot_and_revisions(self):
        a = self.ingest()
        b = self.ingest(PRICES.replace(b"101",b"102"),at=T1)
        self.assertNotEqual(a["snapshot"],b["snapshot"])
        self.assertEqual(self.w.snapshot("market",T0)[0]["id"],a["snapshot"])
        self.assertEqual(self.w.snapshot("market",T1)[0]["id"],b["snapshot"])
        with self.assertRaises(ValueError):
            self.w.snapshot("market","2024-07-01T00:00:00Z")
        self.assertEqual(self.w.health()["snapshot_count"],2)

    def test_content_deduplication_and_quarantine(self):
        a = self.ingest()
        b = self.ingest(at=T1)
        self.assertEqual(a["snapshot"],b["snapshot"])
        self.assertEqual(self.w.health()["snapshot_count"],1)
        with self.assertRaises(ValueError):
            self.ingest(PRICES.replace(b"101",b"-1"),at=T1)
        self.assertEqual(len(self.w.health()["recent_failures"]),1)
        self.assertEqual(self.w.snapshot("market",T1)[0]["id"],a["snapshot"])

    def test_missing_boundary(self):
        with self.assertRaises(ValueError):
            self.ingest(PRICES.splitlines(keepends=True)[0]+PRICES.splitlines(keepends=True)[1])

    def test_export_checksums_and_staleness(self):
        self.ingest()
        path = self.root/"prices.csv"
        result = self.w.export("market",T0,path,max_age_hours=1)
        self.assertEqual(digest(path.read_bytes()),result["export_sha"])
        self.assertTrue(Path(str(path)+".manifest.json").exists())
        with self.assertRaises(ValueError):
            self.w.export("market",T1,path,max_age_hours=1)
        with self.w.connect() as db:
            db.execute("UPDATE payloads SET body=?",(b"broken",))
        with self.assertRaisesRegex(ValueError,"checksum"):
            self.w.snapshot("market",T0)

    def test_vintage_revision_no_future_and_missing(self):
        f = pd.DataFrame([["CPI","2024-01-01","2024-02-13","2024-03-11",100],
                          ["CPI","2024-01-01","2024-03-12","9999-12-31",101]],
                         columns=["series","date","realtime_start","realtime_end","value"])
        self.assertEqual(vintage_asof(f,"2024-03-12").value.tolist(),[100])
        self.assertEqual(vintage_asof(f,"2024-03-13").value.tolist(),[101])
        self.assertTrue(vintage_asof(f,"2024-02-13").empty)
        f.loc[0,"realtime_end"]="2024-03-12"
        with self.assertRaises(ValueError):
            validate_vintages(f)

    def test_event_availability_export(self):
        data=b"symbol,available_on,kind,value,source,event_id\nX,2024-07-03,revenue,100,SEC:a,a\nX,2024-07-04,revenue,120,SEC:b,b\n"
        with patch("foresight.data_intelligence.utc",return_value=T0):
            self.w.ingest("events","events","test",data)
        path=self.root/"events.csv"
        self.w.export("events",T0,path)
        self.assertEqual(pd.read_csv(path).value.tolist(),[100])

    def test_backup_and_manifest_integrity(self):
        self.ingest()
        backup=self.root/"backup.db"
        self.w.backup(backup)
        self.assertEqual(Warehouse(backup).verify()["snapshots"],1)
        with self.assertRaises(ValueError):
            self.w.backup(backup)
        with self.w.connect() as db:
            db.execute("UPDATE snapshots SET spec='{}'")
        with self.assertRaisesRegex(ValueError,"manifest checksum"):
            self.w.snapshot("market",T0)

    def test_sync_failure_isolation_and_resume(self):
        from foresight.data_pipeline import sync, ADAPTERS
        good=Mock(return_value=(PRICES,PRICES,SPEC))
        bad=Mock(side_effect=RuntimeError("secret"))
        jobs=[{"dataset":"good","adapter":"market","args":{},"refresh_hours":24},
              {"dataset":"bad","adapter":"sec","args":{}}]
        with patch.dict(ADAPTERS,{"market":("prices","test",good),"sec":("events","test",bad)}):
            result=sync(self.w,jobs)
            self.assertFalse(result["complete"])
            self.assertEqual([x["status"] for x in result["jobs"]],["collected","failed"])
            self.assertEqual(sync(self.w,jobs)["jobs"][0]["status"],"fresh")
            self.assertEqual(good.call_count,1)
            self.assertEqual(bad.call_count,2)
            self.assertEqual(len(self.w.health()["recent_failures"]),2)

    def test_macro_panel_revisions_and_missing_latest(self):
        from foresight.data_intelligence import macro_panel
        f=pd.DataFrame([["CPI","2024-01-01","2024-02-13","2024-03-11",100],
                        ["CPI","2024-01-01","2024-03-12","9999-12-31",101],
                        ["CPI","2024-02-01","2024-03-13","9999-12-31",None]],
                       columns=["series","date","realtime_start","realtime_end","value"])
        p=macro_panel(f,["2024-03-12","2024-03-13","2024-03-14"])
        self.assertEqual(p.value.iloc[:2].tolist(),[100,101])
        self.assertTrue(pd.isna(p.value.iloc[2]))

    def test_financial_exact_periods_and_q4(self):
        from foresight.financial_data import matched_events,financial_facts
        def fact(start,end,val,acc="a",filed="2025-02-01"):
            return {"start":start,"end":end,"val":val,"filed":filed,"accn":acc,"form":"10-K"}
        def payload(rev,profit):
            return {"facts":{"us-gaap":{"Revenues":{"units":{"USD":rev}},
                    "NetIncomeLoss":{"units":{"USD":profit}}}}}
        rev=[fact("2024-01-01","2024-12-31",400),fact("2024-01-01","2024-09-30",300)]
        profit=[fact("2024-01-01","2024-12-31",80),fact("2024-01-01","2024-09-30",60)]
        p=payload(rev,profit)
        f=matched_events("X",p).set_index("kind").value
        self.assertEqual(f["revenue"],100)
        self.assertEqual(f["net_income"],20)
        self.assertAlmostEqual(f["fund_profit_margin"],.2)
        self.assertEqual(len(financial_facts("X",p)),4)
        bad=payload([fact("2024-10-01","2024-12-31",100)],
                    [fact("2024-10-02","2024-12-31",20)])
        self.assertTrue(matched_events("X",bad).empty)

    def test_reconciliation(self):
        result = reconcile_prices(io.BytesIO(PRICES),io.BytesIO(PRICES.replace(b"101",b"110")))
        self.assertEqual(result["matched"],2)
        self.assertEqual(result["disagreements"],1)

    @patch("foresight.data_providers.time.sleep")
    @patch("foresight.data_providers.requests.get")
    def test_retry_and_permanent_error(self, request, sleep):
        request.side_effect=[Mock(status_code=429,headers={"Retry-After":"2"}),Mock(status_code=200)]
        self.assertEqual(get("https://example.com").status_code,200)
        self.assertEqual(request.call_count,2)
        sleep.assert_called_once_with(2)
        request.reset_mock(side_effect=True)
        request.return_value=Mock(status_code=403)
        with self.assertRaises(RuntimeError):
            get("https://example.com",params={"apikey":"secret"})
        self.assertEqual(request.call_count,1)


if __name__ == "__main__":
    unittest.main()
