import unittest
import numpy as np
import pandas as pd
from foresight.__main__ import demo
from foresight.intelligence import panel as _panel

def panel(*args,**kwargs):
    kwargs.setdefault('world_version',2)
    return _panel(*args,**kwargs)
from foresight.world_state import COLUMNS, MARKER, STATES, contract, build, drift, drift_reference

class WorldStateTests(unittest.TestCase):
    def setUp(self):
        self.p=demo()
        self.p.date=pd.to_datetime(self.p.date)
        ctx=self.p[self.p.symbol=="DEMO_A"].copy()
        ctx["symbol"]="CTX:SPY"
        self.p=pd.concat([self.p,ctx],ignore_index=True)

    def test_schema_and_legacy(self):
        a,cols=panel(self.p,None,3)
        b,old=panel(self.p,None,3,world_version=1)
        self.assertEqual(cols,old+list(COLUMNS))
        self.assertEqual(len(cols),len(set(cols)))
        self.assertNotIn(MARKER,old)
        self.assertEqual(len(contract()["sha256"]),64)
        pd.testing.assert_frame_equal(a[["symbol","date","target","label_end"]],b[["symbol","date","target","label_end"]])

    def test_prefix_and_future_label_invariance(self):
        a,cols=panel(self.p,None,3)
        cut=sorted(self.p.date.unique())[250]
        b,_=panel(self.p[self.p.date<=cut],None,3)
        pd.testing.assert_frame_equal(a.loc[a.date<=cut,cols+["regime"]].reset_index(drop=True),b[cols+["regime"]].reset_index(drop=True))
        legacy,_=panel(self.p,None,3,world_version=1)
        ctx=self.p[self.p.symbol.str.startswith("CTX:")]
        first,_=build(legacy,ctx,3)
        other,_=build(legacy.assign(target=0,future_return=999),ctx,3)
        pd.testing.assert_frame_equal(first[list(COLUMNS)+["regime"]],other[list(COLUMNS)+["regime"]])

    def test_state_mass_and_missing_reference(self):
        a,_=panel(self.p,None,3)
        ps=["ws_v2_p_"+s for s in STATES]
        observed=a[ps].dropna()
        self.assertGreater(len(observed),100)
        np.testing.assert_allclose(observed.sum(axis=1),1.,atol=1e-12)
        self.assertTrue(((observed>=0)&(observed<=1)).all().all())
        cut=self.p.date.max()
        b,_=panel(self.p.loc[~((self.p.symbol=="CTX:SPY")&(self.p.date==cut))],None,3)
        self.assertTrue(b.loc[b.date==cut,ps].isna().all().all())
        self.assertTrue((b.loc[b.date==cut,"regime"]=="unknown").all())

    def test_cross_asset_independent_of_unrelated_target(self):
        a,_=panel(self.p,None,3)
        b,_=panel(self.p[self.p.symbol!="DEMO_C"],None,3)
        cols=["ws_v2_"+n for n in ("beta60","residual1","correlation60","reference_ret20","stress_score")]
        pd.testing.assert_frame_equal(a.loc[a.symbol!="DEMO_C",cols].reset_index(drop=True),b[cols].reset_index(drop=True))

    def test_late_context_does_not_rewrite_world_history(self):
        p=self.p.copy()
        cut=sorted(p.date.unique())[250]
        p=p.loc[~((p.symbol=="CTX:SPY")&(p.date<=cut))]
        a,_=panel(p,None,3)
        b,_=panel(p[p.date<=cut],None,3)
        # Full legacy schema can differ, but all V2 features and states cannot.
        cols=list(COLUMNS)+["regime"]
        pd.testing.assert_frame_equal(a.loc[a.date<=cut,cols].reset_index(drop=True),b[cols].reset_index(drop=True))

    def test_scale_and_drift(self):
        a,cols=panel(self.p,None,3)
        p=self.p.copy();p.loc[p.symbol=="DEMO_B","close"]*=10
        p.loc[p.symbol=="DEMO_B","volume"]*=5
        b,_=panel(p,None,3)
        np.testing.assert_allclose(a[list(COLUMNS)],b[list(COLUMNS)],rtol=1e-5,atol=1e-5,equal_nan=True)
        profile=drift_reference(a)
        result=drift(profile,a)
        self.assertTrue(result)
        for row in result.values():
            if row["quantile_shift"] is not None:self.assertAlmostEqual(row["quantile_shift"],0.)
            self.assertAlmostEqual(row["missing_delta"],0.)

if __name__=="__main__":unittest.main()
