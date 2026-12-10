import tempfile
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
from foresight.__main__ import demo
from foresight.intelligence import panel, weight_from_loss, select_features
from foresight.sessions import validate_sessions, target_session, sessions
from foresight.distribution import distribution_metrics
from foresight.engine import normalize
from foresight.registry import register, load
from foresight.ledger import connect, compare


class EngineTests(unittest.TestCase):
    def setUp(self):
        self.prices=demo()
        self.prices.date=pd.to_datetime(self.prices.date)

    def test_calendar_missing_and_holiday(self):
        validate_sessions(self.prices)
        with self.assertRaises(ValueError):
            validate_sessions(self.prices.drop(self.prices.index[100]))
        self.assertEqual(target_session("2024-07-03",1),pd.Timestamp("2024-07-05"))

    def test_new_feature_prefix_invariance(self):
        end=self.prices.date.sort_values().iloc[1200]
        a,cols=panel(self.prices,None,7)
        b,_=panel(self.prices.loc[self.prices.date<=end],None,7)
        pd.testing.assert_frame_equal(a.loc[a.date<=end,cols].reset_index(drop=True),
                                      b[cols].reset_index(drop=True))

    def test_exact_future_returns(self):
        a,_=panel(self.prices,None,7)
        first=a[a.symbol=="DEMO_A"].reset_index(drop=True)
        self.assertAlmostEqual(first.future_return.iloc[0],first.close.iloc[7]/first.close.iloc[0]-1)
        self.assertTrue(first.future_return.tail(7).isna().all())

    def test_feature_filter(self):
        frame=pd.DataFrame({"signal":np.arange(100.),"copy":np.arange(100.)*2,
                            "constant":1.,"missing":np.nan})
        self.assertEqual(select_features(frame,list(frame.columns)),["signal"])

    def test_weights_bounded(self):
        w=weight_from_loss({"a":0.1,"b":0.9,"c":2.})
        self.assertAlmostEqual(sum(w.values()),1.)
        self.assertGreaterEqual(min(w.values()),1/6)
        self.assertGreater(w["a"],w["b"])

    def test_distribution_metrics(self):
        q=np.array([[-.1,0.,.1],[-.1,0.,.1]])
        s=distribution_metrics(np.array([0.,.2]),q,np.zeros(2))
        self.assertAlmostEqual(s["coverage90"],.5)
        self.assertAlmostEqual(s["mae_mean"],.1)

    def test_registry_reuse_checksum(self):
        with tempfile.TemporaryDirectory() as tmp:
            b={"model_id":"a"*24,"version":"test","horizon":7,
               "holdout_start":"2021-01-01","holdout_end":"2021-12-31",
               "historical_evidence":True,"distribution_evidence":True}
            self.assertTrue(register(tmp,b,{"evidence":{}})["fresh_holdout"])
            self.assertEqual(load(tmp,b["model_id"])["horizon"],7)
            c=dict(b,model_id="b"*24)
            self.assertFalse(register(tmp,c,{"evidence":{}})["fresh_holdout"])
            self.assertFalse(load(tmp,c["model_id"])["historical_evidence"])
            Path(tmp,b["model_id"],"model.joblib").write_bytes(b"broken")
            with self.assertRaises(ValueError): load(tmp,b["model_id"])

    def test_ledger_immutable_and_no_evidence(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"ledger.db"
            db=connect(path)
            with db:
                db.execute("INSERT INTO forecasts VALUES(?,?,?,?,?,?,?,?,?)",
                           ("a","AAPL","2024-07-03","2024-07-05",1,"2024-07-03T23:00:00Z",.6,100.,"abstain"))
            with self.assertRaises(Exception):
                db.execute("UPDATE forecasts SET p=.9")
            db.close()
            self.assertFalse(compare(path,"a","b","2024-07-01","2024-08-01")["passed"])

    def test_as_of_is_real_prefix(self):
        end=self.prices.date.sort_values().iloc[1200]
        p,_=normalize(self.prices,None,end.date().isoformat())
        self.assertEqual(p.date.max(),end)


if __name__=="__main__":
    unittest.main()
