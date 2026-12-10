import unittest
import numpy as np
import pandas as pd
from foresight.__main__ import demo
from foresight.intelligence import panel
from foresight.observations import validate_bars
from foresight.events import parse_filings
from foresight.unified import fit_atoms,atoms,summarize,crps

class V07Tests(unittest.TestCase):
    def setUp(self):
        self.p=demo()
        self.p.date=pd.to_datetime(self.p.date)
        self.p["open"]=self.p.close*.99
        self.p["high"]=self.p.close*1.02
        self.p["low"]=self.p.close*.98

    def test_bar_prefix_and_scale(self):
        a,cols=panel(self.p,None,3)
        cut=self.p.date.sort_values().iloc[1200]
        b,_=panel(self.p[self.p.date<=cut],None,3)
        pd.testing.assert_frame_equal(a.loc[a.date<=cut,cols].reset_index(drop=True),b[cols].reset_index(drop=True))
        self.assertIn("overnight_gap",cols)
        scaled=self.p.copy()
        for c in ["open","high","low","close"]:
            scaled[c]*=10
        c,_=panel(scaled,None,3)
        np.testing.assert_allclose(a[cols],c[cols],rtol=1e-6,atol=1e-6,equal_nan=True)

    def test_invalid_bars(self):
        bad=self.p.copy()
        bad.loc[0,"high"]=bad.loc[0,"low"]*.5
        with self.assertRaises(ValueError): validate_bars(bad)
        with self.assertRaises(ValueError): validate_bars(bad.drop(columns=["open"]))

    def test_filing_time_and_counts(self):
        ev=parse_filings("DEMO_A",{"form":["8-K","4"],"filingDate":["2019-02-01","2019-05-01"],"accessionNumber":["a","b"]})
        ev.available_on=pd.to_datetime(ev.available_on)
        self.assertEqual(ev.available_on.iloc[0],pd.Timestamp("2019-02-02"))
        a,cols=panel(self.p,ev,3)
        cut=pd.Timestamp("2019-04-15")
        before=a.loc[a.date<=cut,cols].reset_index(drop=True)
        b,_=panel(self.p[self.p.date<=cut],ev,3)
        pd.testing.assert_frame_equal(before,b[cols].reset_index(drop=True))
        self.assertTrue(a.loc[(a.symbol=="DEMO_B"),"filing_8k_count3"].isna().all())

    def test_joint_probability_and_quantiles(self):
        f,_=panel(self.p,None,3)
        train=f.dropna(subset=["future_return","vol20"])
        state=fit_atoms(train,3,"scaled",False)
        sample=train.iloc[:3]
        p=np.array([.01,.5,.99])
        v,w=atoms(state,sample,p,3)
        s=summarize(v,w)
        np.testing.assert_allclose(w.sum(axis=1),1.)
        np.testing.assert_allclose(s["p_up"],p)
        self.assertLess(s["q"][0,2],0.)
        self.assertGreater(s["q"][2,0],0.)
        self.assertTrue(np.all(np.diff(s["q"],axis=1)>=0))
        self.assertTrue(np.all(crps(sample.future_return,v,w)>=-1e-10))

if __name__=="__main__":
    unittest.main()
