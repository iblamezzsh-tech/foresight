import unittest
import numpy as np
import pandas as pd
from foresight.__main__ import demo
from foresight.intelligence import panel, select_features
from foresight.world_state_v3 import COLUMNS, MARKER, contract, schema_version, _ridge, systemic, profile, drift

class WorldStateV3Tests(unittest.TestCase):
    def setUp(self):
        self.p=demo()
        self.p.date=pd.to_datetime(self.p.date)
        base=self.p[self.p.symbol=="DEMO_A"].copy()
        rng=np.random.default_rng(123)
        parts=[self.p]
        for name in ("SPY","QQQ","TLT","HYG"):
            x=base.copy()
            x["symbol"]="CTX:"+name
            x["close"]=100*np.exp(np.cumsum(rng.normal(0,.012,len(x))))
            parts.append(x)
        self.p=pd.concat(parts,ignore_index=True)

    def test_v3_schema_prefix_and_legacy(self):
        a,cols=panel(self.p,None,3)
        legacy,old=panel(self.p,None,3,world_version=2)
        self.assertEqual(cols,old+list(COLUMNS))
        self.assertEqual(schema_version(cols),3)
        self.assertEqual(schema_version(old),2)
        self.assertEqual(schema_version([]),1)
        self.assertEqual(len(contract()["sha256"]),64)
        pd.testing.assert_frame_equal(a[old+["regime"]],legacy[old+["regime"]])
        cut=sorted(self.p.date.unique())[250]
        b,_=panel(self.p[self.p.date<=cut],None,3)
        pd.testing.assert_frame_equal(a.loc[a.date<=cut,cols].reset_index(drop=True),b[cols].reset_index(drop=True))

    def test_factor_recovery_prior_only(self):
        rng=np.random.default_rng(45)
        x=pd.DataFrame(rng.normal(0,.01,(160,3)),columns=["equity","duration","credit"])
        y=x@np.array([1.2,-.5,.8])
        a=_ridge(y,x)
        self.assertTrue(a.iloc[-1,:3].notna().all())
        np.testing.assert_allclose(a.iloc[-1,:3].to_numpy(),[1.2,-.5,.8],atol=.18)
        altered=y.copy();altered.iloc[-1]+=1.
        b=_ridge(altered,x)
        np.testing.assert_allclose(a.iloc[-1,:3],b.iloc[-1,:3])
        self.assertAlmostEqual(b.factor_residual.iloc[-1]-a.factor_residual.iloc[-1],1.)
        x.iloc[-5,0]=np.nan
        c=_ridge(y,x)
        self.assertTrue(c.iloc[-1,:3].isna().all())

    def test_no_context_no_fabrication(self):
        a,_=panel(self.p[~self.p.symbol.str.startswith("CTX:")],None,3)
        self.assertTrue(a[MARKER].isna().all())
        self.assertTrue(a.ws_v3_correlation_concentration.isna().all())
        self.assertTrue((a.ws_v3_reference_source==0).all())

    def test_drift_and_selection(self):
        a,cols=panel(self.p,None,3)
        ref=profile(a)
        d=drift(ref,a)
        self.assertTrue(d)
        for v in d.values():
            if v["psi"] is not None:self.assertAlmostEqual(v["psi"],0.)
        shifted=a.copy()
        shifted["ws_v3_factor_beta_equity"]+=100
        self.assertGreater(drift(ref,shifted)[MARKER]["psi"],.2)
        cut=sorted(a.date.unique())[250]
        b=a[a.date<=cut].copy()
        b["ws_v3_sparse"]=np.where(b.date==b.date.max(),1.,np.nan)
        self.assertNotIn("ws_v3_sparse",select_features(b,cols+["ws_v3_sparse"]))

    def test_scale(self):
        a,_=panel(self.p,None,3)
        p=self.p.copy()
        p.loc[p.symbol=="DEMO_B","close"]*=10
        p.loc[p.symbol=="DEMO_B","volume"]*=5
        b,_=panel(p,None,3)
        np.testing.assert_allclose(a[list(COLUMNS)],b[list(COLUMNS)],rtol=1e-5,atol=1e-5,equal_nan=True)

if __name__=="__main__":unittest.main()
