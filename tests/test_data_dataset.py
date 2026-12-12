"""Synthetic, isolated regression tests for native dataset contracts."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from foresight.data_intelligence import Warehouse, canonical, csv_bytes, utc
from foresight.data_operations import maintain, monitor
from foresight.data_dataset import assemble_prices, build_dataset, native_features, validate_dataset
from foresight.sessions import sessions


class DatasetTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)
        self.w=Warehouse(self.root/"warehouse.sqlite")
        self.plan={"mapping":{"AAA":"ID1","BBB":"ID2","SPY":"ETF1","QQQ":"ETF2"},
                   "start":"2024-01-02","end":"2024-05-31","max_catchup_sessions":90}

    def fixture(self,symbols,start,end):
        days=sessions(start,end)
        raw={}
        frames=[]
        for symbol in symbols:
            i=np.array([(d-pd.Timestamp("2024-01-01")).days for d in days])
            close=100+i*.05+np.sin(i*.2+len(symbol))*(1+sum(map(ord,symbol))%5)
            bars=pd.DataFrame({"Open":close-.2,"High":close+1,"Low":close-1,
                "Close":close,"Adj Close":close,"Volume":1000+i,
                "Stock Splits":0.,"Dividends":0.},index=days)
            raw[symbol]=bars.to_csv(float_format="%.17g")
            frames.append(pd.DataFrame({"date":days.strftime("%Y-%m-%d"),"symbol":symbol,
                "close":close,"volume":1000+i,"open":close-.2,"high":close+1,"low":close-1}))
        return csv_bytes(pd.concat(frames)),canonical(raw).encode(),{"start":start,"end":end,"symbols":symbols}

    def acquire(self):
        with patch("foresight.data_capture.collect_market",side_effect=self.fixture) as collect:
            self.assertFalse(maintain(self.w,self.plan)["complete"])
            self.assertTrue(maintain(self.w,self.plan)["complete"])
            count=collect.call_count
            self.assertTrue(maintain(self.w,self.plan)["complete"])
            self.assertEqual(collect.call_count,count)
        return utc()

    def test_capture_to_engine_dataset_and_hashes(self):
        cutoff=self.acquire()
        a=build_dataset(self.w,self.plan,cutoff,self.root/"a",validation_start="2024-04-01")
        b=build_dataset(self.w,self.plan,cutoff,self.root/"b",validation_start="2024-04-01")
        self.assertEqual(a["dataset_id"],b["dataset_id"])
        self.assertEqual(a["files"],b["files"])
        self.assertFalse(a["quality_gate"]["production_eligible"])
        self.assertEqual(a["evidence"],"retrospective_vendor_adjusted_not_historical_pit")
        self.assertEqual(validate_dataset(self.root/"a")["integrity"],"ok")
        prices=pd.read_csv(self.root/"a"/"prices.csv")
        self.assertEqual(set(prices.symbol),{"AAA","BBB","CTX:SPY","CTX:QQQ"})
        self.assertEqual(len(prices),4*len(sessions(self.plan["start"],self.plan["end"])))
        labels=pd.read_csv(self.root/"a"/"labels.csv")
        self.assertTrue((labels.loc[labels.partition=="train","label_end"]<"2024-04-01").all())
        self.assertTrue((labels.loc[labels.partition=="validation","date"]>="2024-04-01").all())
        self.assertTrue((labels.label_end<="2024-05-31").all())
        features=pd.read_csv(self.root/"a"/"features.csv")
        self.assertEqual(list(features.columns),["date","symbol",*a["feature_columns"],"partition"])
        self.assertNotIn("target",features)
        self.assertNotIn("label_end",features)
        self.assertNotIn("future_return",features)
        self.assertEqual(set(features.symbol),{"AAA","BBB"})
        path=self.root/"a"/"features.csv"
        path.write_bytes(path.read_bytes()+b"corrupt")
        with self.assertRaisesRegex(ValueError,"payload integrity"):
            validate_dataset(self.root/"a")

    def test_native_feature_prefix_parity(self):
        cutoff=self.acquire()
        prices,_=assemble_prices(self.w,self.plan,cutoff)
        full,cols=native_features(prices,self.plan["end"])
        origin="2024-05-15"
        prefix,other=native_features(prices.loc[prices.date<=origin],origin)
        self.assertEqual(cols,other)
        keys=["date","symbol",*cols]
        a=full.loc[full.date==origin,keys].sort_values("symbol").reset_index(drop=True)
        b=prefix.loc[prefix.date==origin,keys].sort_values("symbol").reset_index(drop=True)
        pd.testing.assert_frame_equal(a,b,check_exact=False,rtol=1e-12,atol=1e-12)

    def test_cutoff_and_failure_are_fail_closed(self):
        before=utc()
        cutoff=self.acquire()
        with self.assertRaisesRegex(ValueError,"No successful capture"):
            assemble_prices(self.w,self.plan,before)
        self.w.failure("capture-market:AAA","yfinance","fixture_failure")
        self.assertFalse(monitor(self.w,self.plan)["healthy"])
        with self.assertRaisesRegex(ValueError,"Unresolved provider failure"):
            assemble_prices(self.w,self.plan,utc())
        prices,_=assemble_prices(self.w,self.plan,cutoff)
        self.assertFalse(prices.empty)
        with self.assertRaisesRegex(ValueError,"protected 2025"):
            assemble_prices(self.w,{**self.plan,"end":"2025-01-10"},utc())

    def test_missing_session_rejected(self):
        cutoff=self.acquire()
        with self.assertRaisesRegex(ValueError,"Missing sessions"):
            assemble_prices(self.w,{**self.plan,"start":"2023-12-28"},cutoff)

    def test_live_and_prospective_candidate_have_no_labels(self):
        cutoff=self.acquire()
        # Synthetic origin only; actual fixture receipt is not backdated.
        with patch("foresight.data_dataset.latest_completed",return_value=pd.Timestamp(self.plan["end"])):
            a=build_dataset(self.w,self.plan,cutoff,self.root/"live",kind="live")
            b=build_dataset(self.w,self.plan,cutoff,self.root/"prospective",kind="prospective")
        self.assertEqual(a["label_rows"],0)
        self.assertEqual(a["feature_rows"],2)
        self.assertEqual(a["feature_columns"],b["feature_columns"])
        self.assertEqual(a["files"],b["files"])
        self.assertFalse((self.root/"live"/"labels.csv").exists())
        self.assertEqual(validate_dataset(self.root/"live")["integrity"],"ok")


if __name__=="__main__":
    unittest.main()
