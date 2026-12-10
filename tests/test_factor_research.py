import unittest
import numpy as np
import pandas as pd
from foresight.__main__ import demo
from foresight.factor_research import (factor_panel,COLS,marginalize,fit_candidate,predictions,split)

class FactorTests(unittest.TestCase):
    def setUp(self):
        p=demo();p.date=pd.to_datetime(p.date)
        q=p.loc[p.symbol=="DEMO_A"].copy();q["symbol"]="QQQ"
        self.p=pd.concat([p,q],ignore_index=True)

    def test_marginalization(self):
        np.testing.assert_allclose(marginalize([.25,.75],[.9,.9],[.1,.1]),[.3,.7])

    def test_future_prefix_and_other_symbols(self):
        a=factor_panel(self.p)
        cut=self.p.date.sort_values().iloc[1200]
        b=factor_panel(self.p.loc[self.p.date<=cut])
        pd.testing.assert_frame_equal(a.loc[a.date<=cut,COLS].reset_index(drop=True),b[COLS].reset_index(drop=True))
        c=factor_panel(self.p.loc[self.p.symbol!="DEMO_C"])
        pd.testing.assert_frame_equal(a.loc[a.symbol!="DEMO_C",COLS].reset_index(drop=True),c[COLS].reset_index(drop=True))

    def test_inference_ignores_future_labels(self):
        f=factor_panel(self.p).dropna(subset=["beta60","resid_vol20","target","market_target"])
        train=f.loc[f.date<pd.Timestamp("2020-10-01")]
        test=f.loc[f.date>=pd.Timestamp("2020-10-01")].iloc[:30]
        state=fit_candidate(train)
        a=predictions(state,test)
        b=predictions(state,test.assign(target=1-test.target,market_target=1-test.market_target))
        for k in a: np.testing.assert_allclose(a[k],b[k])
        self.assertTrue(np.all((a["factor"]>0)&(a["factor"]<1)))

    def test_no_symbol_overlap(self):
        f=factor_panel(self.p)
        with self.assertRaises(ValueError):
            split(f,["DEMO_A"],["DEMO_A"],"2020-01-01","2021-01-01")

if __name__=="__main__":unittest.main()
