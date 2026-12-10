import unittest
import tempfile
from unittest.mock import patch
import numpy as np
import pandas as pd
from foresight.__main__ import demo
from foresight.economic import parse_yields,macro_features
from foresight.fundamental import parse_fundamentals,fundamental_features
from foresight.intelligence import panel
from foresight.ledger import record,connect,review_baselines

class InformationTests(unittest.TestCase):
    def test_macro_publication_and_prefix(self):
        raw=pd.DataFrame({"DATE":["2019-01-02","2019-01-03","2019-01-04"],
                          "DGS3MO":[2.,2.1,2.2],"DGS2":[2.2,2.3,2.4],"DGS10":[3.,3.1,3.2]})
        ev=parse_yields(raw);ev.available_on=pd.to_datetime(ev.available_on)
        self.assertEqual(ev.available_on.min(),pd.Timestamp("2019-01-04"))
        prices=demo();prices.date=pd.to_datetime(prices.date)
        a,cols=panel(prices,ev,3)
        cut=pd.Timestamp("2019-01-07")
        b,_=panel(prices[prices.date<=cut],ev,3)
        pd.testing.assert_frame_equal(a.loc[a.date<=cut,cols].reset_index(drop=True),b[cols].reset_index(drop=True))
        self.assertTrue(a.loc[a.date<pd.Timestamp("2019-01-04"),"macro_yield10y"].isna().all())
        self.assertTrue(a.loc[a.date>pd.Timestamp("2019-01-20"),"macro_yield10y"].isna().all())

    def test_same_filing_ratios_and_no_backfill(self):
        def item(start,end,value,acc="a",filed="2024-05-01"):
            return dict(start=start,end=end,val=value,accn=acc,filed=filed,form="10-Q")
        revenue=[item("2024-01-01","2024-03-31",120),item("2023-01-01","2023-03-31",100)]
        income=[item("2024-01-01","2024-03-31",24),item("2023-01-01","2023-03-31",10)]
        payload={"facts":{"us-gaap":{"Revenues":{"units":{"USD":revenue}},"NetIncomeLoss":{"units":{"USD":income}}}}}
        ev=parse_fundamentals("X",payload);ev.available_on=pd.to_datetime(ev.available_on)
        values=ev.set_index("kind").value
        self.assertAlmostEqual(values["fund_revenue_yoy"],.2)
        self.assertAlmostEqual(values["fund_margin_yoy_delta"],.1)
        frame=pd.DataFrame({"symbol":"X","date":pd.to_datetime(["2024-05-01","2024-05-02","2024-11-01"])})
        f,_=fundamental_features(frame,ev)
        self.assertTrue(pd.isna(f.fund_revenue_yoy.iloc[0]))
        self.assertAlmostEqual(f.fund_revenue_yoy.iloc[1],.2)
        self.assertTrue(pd.isna(f.fund_revenue_yoy.iloc[2]))

    def test_fundamental_ambiguous_accessions_do_not_mix(self):
        ev=pd.DataFrame({"symbol":["X","X"],"available_on":pd.to_datetime(["2024-05-02","2024-05-02"]),
            "kind":["fund_revenue_yoy","fund_profit_margin"],"value":[.2,.1],
            "event_id":["a:2024-03-31","b:2024-03-31"]})
        frame=pd.DataFrame({"symbol":["X"],"date":pd.to_datetime(["2024-05-02"])})
        f,_=fundamental_features(frame,ev)
        self.assertTrue(pd.isna(f.fund_revenue_yoy.iloc[0]))
        self.assertTrue(pd.isna(f.fund_profit_margin.iloc[0]))

    def test_prospective_baselines_are_atomic_and_immutable(self):
        from pathlib import Path
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"ledger.db"
            bundle={"synthetic":False,"holdout_end":"2024-06-01","model_id":"m","horizon":3,"data_universe":["X"]}
            f={"symbol":"X","as_of":"2024-07-02","target_session":"2024-07-08","p_up":.6,
               "status":"abstain","reference_close":100.,"baseline_probabilities":{"neutral":.5}}
            report={"forecast_as_of":"2024-07-02","forecasts":[f]}
            with patch("foresight.ledger.latest_completed",return_value=pd.Timestamp("2024-07-02")),patch("foresight.ledger.origin_window_open",return_value=True):
                self.assertEqual(record(path,report,bundle)["baseline_inserted"],1)
                self.assertEqual(record(path,report,bundle)["inserted"],0)
                f["baseline_probabilities"]["neutral"]=.4
                with self.assertRaises(ValueError):record(path,report,bundle)
            db=connect(path)
            self.assertEqual(db.execute("SELECT COUNT(*) FROM forecasts").fetchone()[0],2)
            self.assertEqual(db.execute("SELECT p FROM forecasts WHERE status='baseline'").fetchone()[0],.5)
            db.close()

if __name__=="__main__":
    unittest.main()
