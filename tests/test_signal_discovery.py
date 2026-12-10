import unittest
import numpy as np
import pandas as pd
from foresight import signal_discovery as s

def fixture():
    rng=np.random.default_rng(42)
    days=pd.bdate_range("2017-01-02",periods=850)
    n=len(days)*3
    x=rng.normal(size=n);m=rng.normal(size=n)
    f=pd.DataFrame({"symbol":np.tile(["A","B","C"],len(days)),"date":np.repeat(days,3),
        "label_end":np.repeat(days+pd.offsets.BDay(3),3),"target":(x+m+rng.normal(0,.1,n)>0).astype(int),
        "ret1":x,"ret5":x+rng.normal(0,.1,n),"ret20":x+rng.normal(0,.1,n),
        "vol20":.02,"horizon_up_rate60":.5,"macro_yield2y":m})
    return f[f.label_end<days[550]],f[(f.date>=days[550])&(f.label_end<days[700])],f[f.date>=days[700]]

class DiscoveryTests(unittest.TestCase):
    def test_learned_multimodal_signal_and_no_future(self):
        tr,e,l=fixture()
        cols=["ret1","ret5","ret20","vol20","macro_yield2y","target","label_end"]
        state=s.fit(tr,e,l,cols,3)
        self.assertEqual(state["policy"],"learned_signal")
        self.assertNotIn("target",state["model"]["features"])
        p,q,good=s.apply(state,l,np.full(len(l),.5))
        self.assertLess(np.mean((p-l.target)**2),.18)
        pp,_,_=s.apply(state,l.assign(target=0,label_end=l.date),np.full(len(l),.5))
        np.testing.assert_allclose(p,pp)
        self.assertIn("macro",state["model"]["groups"])
        missing,_,good=s.apply(state,l.drop(columns="macro_yield2y"),np.full(len(l),.5))
        np.testing.assert_allclose(missing,.5)
        self.assertFalse(good.any())

    def test_purge(self):
        tr,e,l=fixture()
        with self.assertRaises(ValueError):
            s.fit(tr.assign(label_end=e.date.min()),e,l,["ret1","ret5","ret20"],3)
