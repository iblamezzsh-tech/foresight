import unittest
import numpy as np
import pandas as pd
from foresight import signal_engine as s

def fixture(noise=False):
    rng=np.random.default_rng(42)
    dates=pd.bdate_range("2018-01-01",periods=520)
    n=len(dates)*4
    date=np.repeat(dates,4)
    x=rng.normal(size=n);m=np.repeat(rng.normal(size=len(dates)),4)
    r=.025*(x+m)+rng.normal(0,.004,n)
    if noise:r=rng.normal(0,.025,n)
    f=pd.DataFrame({"date":date,"symbol":np.tile(["A","B","C","D"],len(dates)),
       "label_end":pd.DatetimeIndex(date)+pd.offsets.BDay(3),"target":(r>0).astype(int),
       "future_return":r,"vol20":.02,"ret1":x,"ret3":x+rng.normal(0,.1,n),
       "ret5":x+rng.normal(0,.2,n),"universe_ret5":m})
    a,b=dates[300],dates[410]
    return f[(f.date<a)&(f.label_end<a)],f[(f.date>=a)&(f.label_end<b)],f[f.date>=b]

class SignalTests(unittest.TestCase):
    def test_signal_improves_and_missing_falls_back(self):
        tr,e,l=fixture()
        state=s.fit(tr,e,l,np.full(len(e),.5),np.full(len(l),.5),{"historical":np.full(len(l),.5)})
        self.assertEqual(state["policy"],"learned_signal")
        p,d=s.apply(state,l,np.full(len(l),.5))
        self.assertLess(np.mean((p-l.target)**2),.15)
        missing,details=s.apply(state,l.drop(columns="ret1"),np.full(len(l),.5))
        np.testing.assert_allclose(missing,.5)
        row={"predictive_signal":d[0],"p_up":float(p[0])}
        self.assertEqual(s.validate(row,state),.5)
        row["p_up"]=.5
        with self.assertRaises(ValueError):s.validate(row,state)
        # Inference cannot use target or future return.
        q,_=s.apply(state,l.assign(target=0,future_return=999),np.full(len(l),.5))
        np.testing.assert_allclose(p,q)

    def test_noise_and_purge(self):
        tr,e,l=fixture(True)
        state=s.fit(tr,e,l,np.full(len(e),.5),np.full(len(l),.5),{"historical":np.full(len(l),.5)})
        self.assertEqual(state["policy"],"incumbent")
        with self.assertRaises(ValueError):
            s.fit(tr.assign(label_end=e.date.min()),e,l,np.full(len(e),.5),np.full(len(l),.5),{})
