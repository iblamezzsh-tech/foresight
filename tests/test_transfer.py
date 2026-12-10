import unittest
import numpy as np
import pandas as pd
from foresight.transfer import BASELINES,CONTEXT,panel,choose,validate_groups,fold,fit,predict
from foresight.__main__ import demo

class TransferTests(unittest.TestCase):
    def test_group_overlap(self):
        with self.assertRaises(ValueError):validate_groups(["X"],["Y"],["X"])
    def test_robust_selection_rejects_one_lucky_period(self):
        folds=[{**dict.fromkeys(BASELINES,.69),"unstable":v,"stable":.687}
               for v in (.60,.70,.70,.70)]
        self.assertEqual(choose(folds)[0],"stable")
        for f in folds:f.pop("stable")
        self.assertIn(choose(folds)[0],BASELINES)
    def test_prefix_and_context(self):
        p=demo();p.date=pd.to_datetime(p.date)
        q=p[p.symbol=="DEMO_A"]
        p=pd.concat([p]+[q.assign(symbol=s) for s in CONTEXT],ignore_index=True)
        a,cols=panel(p)
        cut=p.date.sort_values().iloc[len(p)//2]
        b,_=panel(p[p.date<=cut])
        pd.testing.assert_frame_equal(a.loc[a.date<=cut,cols].reset_index(drop=True),b[cols].reset_index(drop=True))
        self.assertEqual(set(a.symbol),{"DEMO_A","DEMO_B","DEMO_C"})
    def test_fold_purge(self):
        d=pd.bdate_range("2019-01-01","2023-01-10")
        f=pd.concat([pd.DataFrame({"date":d[:-3],"label_end":d[3:],"symbol":s,
                                   "target":np.arange(len(d)-3)%2}) for s in ("X","Y")],ignore_index=True)
        tr,te=fold(f,["X"],["Y"],2022)
        self.assertLess(tr.label_end.max(),te.date.min())
        self.assertLess(te.label_end.max(),pd.Timestamp("2023-01-01"))
        self.assertEqual(set(tr.symbol),{"X"})
    def test_prediction_does_not_use_labels(self):
        p=demo();p.date=pd.to_datetime(p.date)
        q=p[p.symbol=="DEMO_A"]
        f,cols=panel(pd.concat([p]+[q.assign(symbol=s) for s in CONTEXT],ignore_index=True))
        f=f.dropna(subset=["target","beta60","resid_vol20"])
        f["all_missing"]=np.nan
        f["constant"]=1.
        state=fit(f.iloc[:1000],cols+["all_missing","constant"])
        self.assertNotIn("all_missing",state["cols"])
        self.assertNotIn("constant",state["cols"])
        test=f.iloc[1000:1030]
        a=predict(state,test);b=predict(state,test.assign(target=1-test.target,market_target=1-test.market_target))
        for k in a:np.testing.assert_allclose(a[k],b[k])

if __name__=="__main__":unittest.main()
