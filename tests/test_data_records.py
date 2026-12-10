import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from foresight.data_intelligence import Warehouse,csv_bytes
from foresight.data_records import RecordStore,COLUMNS
from foresight.data_features import feature_panel,quality_gate,origins

T0="2024-07-03T20:30:00Z"
T1="2024-07-05T20:30:00Z"
def row(day="2024-07-03",at=T0,revision=0,value=100,kind="price",metric="close",unit="USD",instrument="ID1"):
    return [instrument,kind,metric,day,at,at,revision,value,unit,"fixture"]
def batch(*rows):return csv_bytes(pd.DataFrame(rows,columns=COLUMNS))

class RecordTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.w=Warehouse(Path(self.tmp.name)/"w.db")
        self.store=RecordStore(self.w)
    def ingest(self,data,at=T1):
        with patch("foresight.data_records.utc",side_effect=lambda value=None:pd.Timestamp(at if value is None else value).tz_convert("UTC").isoformat(timespec="microseconds")):
            return self.store.ingest("vendor",data)
    def test_bitemporal_revisions_and_late_arrival(self):
        a=batch(row())
        self.ingest(a,T1)
        self.assertTrue(self.store.asof("vendor",T0).empty)
        self.assertEqual(self.store.asof("vendor",T0,mode="reconstructed",archive_cutoff=T1).value.tolist(),[100])
        self.ingest(batch(row(at=T1,revision=1,value=105)),T1)
        self.assertEqual(self.store.asof("vendor",T1).value.tolist(),[105])
        self.assertEqual(self.ingest(a,T1)["added"],0)
        self.assertEqual(self.store.verify()["records"],2)
    def test_conflict_atomicity(self):
        self.ingest(batch(row()))
        with self.assertRaisesRegex(ValueError,"Immutable"):
            self.ingest(batch(row(value=99),row(metric="volume",unit="shares",value=12)))
        self.assertEqual(self.store.verify()["records"],1)
        self.assertEqual(len(self.w.health()["recent_failures"]),1)
    def test_invalid_clock_and_membership(self):
        with self.assertRaises(ValueError):
            self.ingest(batch(row(at="2024-07-03T20:30:00")))
        with self.assertRaises(ValueError):
            self.ingest(batch(row(kind="membership",metric="active",unit="boolean",value=2)))
        with self.assertRaises(ValueError):
            self.ingest(batch(row(at=T1)),T0)
    def test_explicit_missing_revision(self):
        self.ingest(batch(row(),row(at=T1,revision=1,value=None)))
        self.assertTrue(pd.isna(self.store.asof("vendor",T1).value.iloc[0]))
    def test_feature_panel_reconstruction_and_gate(self):
        import pandas_market_calendars as mcal
        cal=mcal.get_calendar("NASDAQ")
        sched=cal.schedule("2024-03-01","2024-07-03")
        bars=[]
        for i,(d,r) in enumerate(sched.iterrows()):
            day=d.date().isoformat()
            at=r.market_close.isoformat()
            bars.append(row(day,at,value=100+i))
        bars.append(row("2024-03-01","2024-02-29T20:00:00Z",kind="membership",metric="active",unit="boolean",value=1))
        self.ingest(batch(*bars),T1)
        f,r=feature_panel(self.store,"vendor",["ID1"],"2024-07-02","2024-07-03",mode="reconstructed",archive_cutoff=T1)
        self.assertEqual(len(f),2)
        self.assertTrue((f.price_status=="ok").all())
        self.assertTrue((f.ret60>0).all())
        self.assertFalse(quality_gate(f,r)["passed"])
        a,_=feature_panel(self.store,"vendor",["ID1"],"2024-07-02","2024-07-03")
        self.assertTrue(a.empty)
    def test_early_close_origin(self):
        d,t=origins("2024-07-03","2024-07-03")[0]
        self.assertEqual(d,"2024-07-03")
        self.assertEqual(pd.Timestamp(t).hour,18)

    def test_preclose_and_holiday_bars_rejected(self):
        with self.assertRaisesRegex(ValueError,"completed"):
            self.ingest(batch(row(at="2024-07-03T16:00:00Z")))
        with self.assertRaisesRegex(ValueError,"completed"):
            self.ingest(batch(row(day="2024-07-04",at="2024-07-04T21:00:00Z")))
    def test_row_and_batch_corruption_rejected(self):
        self.ingest(batch(row()))
        with self.w.connect() as db:
            db.execute("UPDATE data_records SET value=999")
        with self.assertRaisesRegex(ValueError,"checksum"):
            self.store.asof("vendor",T1)
        with self.assertRaisesRegex(ValueError,"checksum"):
            self.store.verify()
    def test_provider_agreement_distinguishes_source_and_missing(self):
        from foresight.data_quality import compare
        self.ingest(batch(row()))
        other=row(value=100.1)
        other[-1]="other-source"
        with patch("foresight.data_records.utc",side_effect=lambda value=None:pd.Timestamp(T1 if value is None else value).tz_convert("UTC").isoformat(timespec="microseconds")):
            self.store.ingest("other",batch(other))
            self.store.ingest("copy",batch(row()))
        _,report=compare(self.store,"vendor","other",T1)
        self.assertTrue(report["passed"])
        self.assertEqual(report["independent_agreements"],1)
        _,report=compare(self.store,"vendor","copy",T1)
        self.assertFalse(report["passed"])
        _,report=compare(self.store,"vendor","missing",T1)
        self.assertEqual(report["counts"]["missing_provider"],1)
