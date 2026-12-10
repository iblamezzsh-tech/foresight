import unittest
import numpy as np
import pandas as pd
from foresight.online import delayed_mix,extract

class OnlineTests(unittest.TestCase):
    def frame(self):
        dates=pd.bdate_range("2023-01-02",periods=45)
        return pd.DataFrame({"date":dates[:40],"label_end":dates[3:43],
                             "target":np.ones(40)})
    def test_strict_maturity(self):
        f=self.frame()
        pred={"correct":np.full(len(f),.9),"wrong":np.full(len(f),.1)}
        r=delayed_mix(f,pred,20,35)
        np.testing.assert_allclose(r["p"][:4],.5)
        self.assertGreater(r["p"][4],.5)
        self.assertGreater(r["p"][-1],.8)
        self.assertEqual(r["matured_cohorts"][3],0)
    def test_future_label_invariance(self):
        f=self.frame()
        pred={"a":np.full(len(f),.8),"b":np.full(len(f),.2)}
        a=delayed_mix(f,pred,20,35)
        altered=f.copy()
        altered.loc[altered.label_end>=f.date.iloc[20],"target"]=0
        b=delayed_mix(altered,pred,20,35)
        np.testing.assert_allclose(a["p"][:21],b["p"][:21])
    def test_prefix_and_cross_section(self):
        f=self.frame()
        f=pd.concat([f,f.assign(target=0.)],ignore_index=True)
        pred={"a":np.full(len(f),.8),"b":np.full(len(f),.2)}
        a=delayed_mix(f,pred,20,35)
        self.assertTrue(np.allclose(a["p"],.5))
        subset=f[f.date<=f.date.iloc[15]]
        b=delayed_mix(subset,{k:v[subset.index] for k,v in pred.items()},20,35)
        np.testing.assert_allclose(extract(f,a,subset)[0],b["p"])
    def test_unknown_outcomes_never_update(self):
        f=self.frame();f["target"]=np.nan
        r=delayed_mix(f,{"a":np.full(len(f),.9),"b":np.full(len(f),.1)},20,35)
        np.testing.assert_allclose(r["p"],.5)
        self.assertEqual(r["matured_cohorts"].sum(),0)

if __name__=="__main__":
    unittest.main()
