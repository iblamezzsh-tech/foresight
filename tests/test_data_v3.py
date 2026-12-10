import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd
import numpy as np

from foresight.data_actions import total_returns,summarize
from foresight.data_intelligence import Warehouse,utc,csv_bytes
from foresight.data_records import RecordStore,COLUMNS
from foresight.data_quality import compare

T="2024-07-05T22:00:00Z"
def rec(day,at,value,metric="close",kind="price",unit="USD",rev=0):
    return ["ID",kind,metric,day,at,at,rev,value,unit,"source"]
def batch(rows):return csv_bytes(pd.DataFrame(rows,columns=COLUMNS))

class V3Tests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.w=Warehouse(Path(self.temp.name)/"w.db")
        self.store=RecordStore(self.w)

    def test_split_dividend_and_missing_coverage(self):
        dates=["2024-07-02","2024-07-03","2024-07-05"]
        close=pd.Series([100.,50.,49.],index=dates)
        acts=pd.DataFrame([[dates[1],"split_ratio",2.],[dates[2],"cash_dividend",1.]],
                          columns=["effective_on","metric","value"])
        cov=pd.DataFrame([(d,m,1.) for d in dates for m in ("raw_close","corporate_actions")],
                         columns=["effective_on","metric","value"])
        ret,status=total_returns(close,acts,cov)
        self.assertEqual(status,"ok")
        np.testing.assert_allclose(ret,[0.,0.])
        self.assertEqual(total_returns(close,acts,cov.iloc[:-1])[1],"action_coverage_unknown")
        acts.loc[len(acts)]=[dates[1],"cash_dividend",1.]
        self.assertEqual(total_returns(close,acts,cov)[1],"ambiguous_same_day_action")

    def test_batch_revision_order_and_atomicity(self):
        a=rec("2024-07-03","2024-07-03T18:00:00Z",100)
        b=rec("2024-07-03","2024-07-05T20:00:00Z",101,rev=1)
        with patch("foresight.data_records.utc",side_effect=lambda v=None:utc(T if v is None else v)):
            self.assertEqual(self.store.ingest("vendor",batch([b,a]))["added"],2)
            c=rec("2024-07-03","2024-07-03T18:00:00Z",103,rev=2)
            with self.assertRaisesRegex(ValueError,"Revision order"):
                self.store.ingest("vendor",batch([c]))
        self.assertEqual(self.store.asof("vendor",T).value.tolist(),[101.])
        self.assertEqual(self.store.verify()["records"],2)

    def test_expected_scope_detects_both_missing(self):
        a=rec("2024-07-03","2024-07-03T18:00:00Z",100)
        b=list(a);b[-1]="other"
        with patch("foresight.data_records.utc",side_effect=lambda v=None:utc(T if v is None else v)):
            self.store.ingest("a",batch([a]))
            self.store.ingest("b",batch([b]))
        _,report=compare(self.store,"a","b",T,expected_keys=[["ID","2024-07-03"],["ID","2024-07-05"]])
        self.assertEqual(report["counts"]["missing_both_providers"],1)
        self.assertEqual(report["coverage"],.5)
        self.assertFalse(report["passed"])

    def test_selected_receipt_tamper_detected(self):
        a=rec("2024-07-03","2024-07-03T18:00:00Z",100)
        with patch("foresight.data_records.utc",side_effect=lambda v=None:utc(T if v is None else v)):
            self.store.ingest("a",batch([a]))
        with self.w.connect() as db:
            db.execute("UPDATE data_records SET received_at=?",(utc("2024-07-03T18:00:00Z"),))
        with self.assertRaisesRegex(ValueError,"receipt lineage"):
            self.store.asof("a",T)

    def test_feature_total_return_integration(self):
        from foresight.data_features import feature_panel
        import pandas_market_calendars as mcal
        sched=mcal.get_calendar("NASDAQ").schedule("2024-03-01","2024-07-03")
        rows=[]
        for i,(day,r) in enumerate(sched.iterrows()):
            d=day.date().isoformat();at=r.market_close.isoformat()
            rows.append(rec(d,at,100 if i<50 else 50))
            for metric in ("raw_close","corporate_actions"):
                rows.append(rec(d,at,1,metric,"coverage","boolean"))
            if i==50: rows.append(rec(d,at,2,"split_ratio","action","ratio"))
        rows.append(rec("2024-03-01","2024-02-29T20:00:00Z",1,"active","membership","boolean"))
        with patch("foresight.data_records.utc",side_effect=lambda v=None:utc(T if v is None else v)):
            self.store.ingest("vendor",batch(rows))
        f,r=feature_panel(self.store,"vendor",["ID"],"2024-07-03","2024-07-03",mode="reconstructed",archive_cutoff=T,price_policy="raw_total_return")
        self.assertEqual(f.price_status.tolist(),["ok"])
        self.assertAlmostEqual(f.ret60.iloc[0],0)
        self.assertFalse(r["model_eligible"])


    def test_maintenance_catchup_backoff_and_resume(self):
        from foresight.data_operations import maintain,monitor
        plan={"mapping":{"X":"ID","Y":"ID2"},"start":"2024-07-02","max_catchup_sessions":1}
        calls=[]
        def capture(w,mapping,*,start,end):
            ticker=next(iter(mapping))
            calls.append((ticker,start,end))
            if ticker=="Y":raise RuntimeError("provider error")
            return {"snapshot":"fixture","added":1}
        with patch("foresight.data_operations.latest_completed",return_value=pd.Timestamp("2024-07-05")),patch("foresight.data_operations.capture_market",side_effect=capture):
            r=maintain(self.w,plan)
            self.assertFalse(r["complete"])
            self.assertEqual(r["jobs"][0]["checkpoint"],"2024-07-02")
            self.assertEqual(r["jobs"][1]["status"],"failed")
            r=maintain(self.w,plan)
            self.assertEqual(r["jobs"][0]["checkpoint"],"2024-07-03")
            self.assertEqual(r["jobs"][1]["status"],"backoff")
            self.assertEqual(len(calls),3)
            r=maintain(self.w,plan)
            self.assertEqual(r["jobs"][0]["checkpoint"],"2024-07-05")
            self.assertFalse(monitor(self.w,plan)["healthy"])
            self.assertEqual(maintain(self.w,plan)["jobs"][0]["status"],"up_to_date")

    def test_maintenance_lease_recovery(self):
        from foresight.data_operations import _setup,_claim,_finish
        _setup(self.w)
        state,skip=_claim(self.w,"market:ID","config","first",False)
        self.assertIsNone(skip)
        self.assertEqual(_claim(self.w,"market:ID","config","second",True)[1],"busy")
        with self.w.connect() as db:
            db.execute("UPDATE data_maintenance SET lease_until='2000-01-01T00:00:00.000000+00:00'")
        state,skip=_claim(self.w,"market:ID","config","second",False)
        self.assertIsNone(skip)
        with self.assertRaisesRegex(RuntimeError,"lease lost"):
            _finish(self.w,"market:ID","first","success",checkpoint="2024-07-05")
        _finish(self.w,"market:ID","second","success",checkpoint="2024-07-05")


    def test_market_identity_rebinding_rejected(self):
        from foresight.data_capture import _bind_identities
        _bind_identities(self.w,{"X":"ID"})
        _bind_identities(self.w,{"X":"ID"})
        with self.assertRaisesRegex(ValueError,"already bound"):
            _bind_identities(self.w,{"X":"OTHER"})
        with self.assertRaisesRegex(ValueError,"already bound"):
            _bind_identities(self.w,{"Y":"ID"})

    def test_bulk_ingestion_benchmark(self):
        # Deterministic generated workload, not external market data.
        import time
        start=time.perf_counter()
        rows=[]
        for i in range(20000):
            r=rec("2024-07-03","2024-07-03T18:00:00Z",100+i/1000)
            r[0]="B"+str(i)
            rows.append(r)
        data=batch(rows)
        with patch("foresight.data_records.utc",side_effect=lambda v=None:utc(T if v is None else v)):
            self.assertEqual(self.store.ingest("bench",data)["added"],20000)
            self.assertEqual(self.store.ingest("bench",data)["added"],0)
        elapsed=time.perf_counter()-start
        start=time.perf_counter()
        self.assertEqual(len(self.store.asof("bench",T)),20000)
        query=time.perf_counter()-start
        print(f"DATA_V3_SYNTHETIC_BENCH rows=20000 ingest_and_idempotent_replay_seconds={elapsed:.3f} asof_seconds={query:.3f}",flush=True)


    def test_feature_routing_between_sources(self):
        from foresight.data_features import feature_panel
        import pandas_market_calendars as mcal
        sched=mcal.get_calendar("NASDAQ").schedule("2024-03-01","2024-07-03")
        rows=[]
        for i,(day,r) in enumerate(sched.iterrows()):
            rows.append(rec(day.date().isoformat(),r.market_close.isoformat(),100+i))
        membership=rec("2024-03-01","2024-02-29T20:00:00Z",1,"active","membership","boolean")
        macro=rec("2024-06-01","2024-07-01T20:00:00Z",3.5,"rate","macro","percent")
        macro[0]="CPI"
        with patch("foresight.data_records.utc",side_effect=lambda v=None:utc(T if v is None else v)):
            self.store.ingest("market",batch(rows))
            self.store.ingest("universe",batch([membership]))
            self.store.ingest("economy",batch([macro]))
        f,r=feature_panel(self.store,"market",["ID"],"2024-07-03","2024-07-03",
            mode="reconstructed",archive_cutoff=T,macro_instruments=["CPI"],
            providers={"membership":"universe","macro":"economy"})
        self.assertEqual(f.price_status.tolist(),["ok"])
        self.assertEqual(f["macro:CPI:rate"].tolist(),[3.5])
        self.assertEqual(r["providers"]["macro"],"economy")
        self.assertEqual(len(r["source_batches"]),3)
        self.assertFalse(r["model_eligible"])
