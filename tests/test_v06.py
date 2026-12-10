import unittest
import numpy as np
import pandas as pd
from foresight.__main__ import demo
from foresight.intelligence import panel
from foresight.context import context_complete, split_context
from foresight.stacking import fit_short_expert, short_prediction, learn_stack, EXPERTS
from foresight.core import features
from foresight.sessions import target_session

class V06Tests(unittest.TestCase):
    def setUp(self):
        self.p=demo()
        self.p.date=pd.to_datetime(self.p.date)
        context=self.p[self.p.symbol=="DEMO_A"].copy()
        context["symbol"]="CTX:QQQ"
        self.with_context=pd.concat([self.p,context],ignore_index=True)

    def test_three_session_default(self):
        f=features(self.p)
        a=f[f.symbol=="DEMO_A"].reset_index(drop=True)
        self.assertEqual(a.label_end.iloc[0],a.date.iloc[3])
        self.assertEqual(target_session("2024-07-02",3),pd.Timestamp("2024-07-08"))
        self.assertTrue(a.target.tail(3).isna().all())

    def test_context_is_not_forecast_target(self):
        f,cols=panel(self.with_context,None,3)
        self.assertEqual(set(f.symbol),set(self.p.symbol))
        self.assertIn("ctx_qqq_ret3",cols)
        self.assertIn("relative_qqq_ret3",cols)
        a=f[f.symbol=="DEMO_A"].relative_qqq_ret3.dropna()
        np.testing.assert_allclose(a,0.,atol=1e-12)

    def test_context_has_no_future_fill(self):
        end=self.p.date.max()
        raw=self.with_context.loc[~((self.with_context.symbol=="CTX:QQQ")&(self.with_context.date==end))]
        f,cols=panel(raw,None,3)
        self.assertFalse(context_complete(f[f.date==end],cols).any())
        cutoff=self.p.date.sort_values().iloc[1200]
        a,cols=panel(self.with_context,None,3)
        b,_=panel(self.with_context[self.with_context.date<=cutoff],None,3)
        pd.testing.assert_frame_equal(a.loc[a.date<=cutoff,cols].reset_index(drop=True),b[cols].reset_index(drop=True))

    def test_short_expert_is_probabilistic(self):
        f,cols=panel(self.with_context,None,3)
        eligible=f.dropna(subset=["ret60","target"])
        state=fit_short_expert(eligible.iloc[:1000],cols)
        p=short_prediction(state,eligible.iloc[1000:1020])
        self.assertTrue(np.isfinite(p).all())
        self.assertTrue(((p>0)&(p<1)).all())

    def test_neutral_expert_can_win(self):
        y=np.tile([0,1],100)
        frame=pd.DataFrame({"date":pd.bdate_range("2020-01-01",periods=len(y)),"target":y})
        pred={k:np.full(len(y),.75) for k in EXPERTS}
        pred["neutral"]=np.full(len(y),.5)
        weights,_=learn_stack(frame,pred)
        self.assertEqual(weights,{"neutral":1.})

    def test_invalid_context(self):
        p=self.p.copy()
        p["symbol"]="CTX:INVALID"
        with self.assertRaises(ValueError): split_context(pd.concat([self.p,p]))

if __name__=="__main__":
    unittest.main()
