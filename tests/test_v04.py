import unittest
import numpy as np
import pandas as pd
from foresight.__main__ import demo
from foresight.intelligence import panel
from foresight.engine import split
from foresight.evaluation import date_scores, probability_support
from foresight.sessions import origin_window_open

class V04Tests(unittest.TestCase):
    def setUp(self):
        self.prices=demo()
        self.prices.date=pd.to_datetime(self.prices.date)

    def test_explicit_holdout(self):
        data,_=panel(self.prices,None,7)
        data=data.dropna(subset=["ret60","vol20","target","label_end","future_return"])
        date=sorted(data.date.unique())[-100]
        tr,cal,test,_,start=split(data,7,pd.Timestamp(date))
        self.assertEqual(start,pd.Timestamp(date))
        self.assertLess(cal.label_end.max(),start)
        self.assertLess(tr.label_end.max(),cal.date.min())
        self.assertEqual(test.date.min(),start)

    def test_price_scale_invariance(self):
        a,cols=panel(self.prices,None,7)
        copy=self.prices.copy()
        copy.loc[copy.symbol=="DEMO_A","close"]*=10
        b,_=panel(copy,None,7)
        np.testing.assert_allclose(a[cols],b[cols],rtol=1e-6,atol=1e-6,equal_nan=True)

    def test_date_weighting(self):
        frame=pd.DataFrame({"date":pd.to_datetime(["2024-01-02","2024-01-02","2024-01-03"]),
                            "target":[1,1,0]})
        s=date_scores(frame,np.array([.9,.9,.9]))
        self.assertAlmostEqual(s["date_brier"],(.01+.81)/2)
        self.assertEqual(sum(x["count"] for x in probability_support(frame.target,[.9,.9,.9]).values()),3)

    def test_prospective_cutoff(self):
        self.assertTrue(origin_window_open("2024-07-03","2024-07-04T12:00:00Z"))
        self.assertFalse(origin_window_open("2024-07-03","2024-07-05T14:00:00Z"))
        self.assertFalse(origin_window_open("2024-07-03","2024-07-03T12:00:00Z"))

if __name__=="__main__":
    unittest.main()
