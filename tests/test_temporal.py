import unittest
import numpy as np
import pandas as pd
from unittest.mock import patch
from foresight.__main__ import demo
from foresight.intelligence import panel
from foresight.temporal import add_sequences,fit_temporal,temporal_predictions
from foresight.economic import collect_yields

class TemporalTests(unittest.TestCase):
    def test_sequence_prefix(self):
        p=demo();p.date=pd.to_datetime(p.date)
        a,cols=panel(p,None,3)
        cut=p.date.sort_values().iloc[1200]
        b,_=panel(p[p.date<=cut],None,3)
        seq=[c for c in cols if c.startswith("seq_")]
        self.assertTrue(seq)
        pd.testing.assert_frame_equal(a.loc[a.date<=cut,seq].reset_index(drop=True),b[seq].reset_index(drop=True))
        for _,g in a.groupby("symbol"):
            self.assertTrue(pd.isna(g.seq_ret1_01.iloc[0]))
            np.testing.assert_allclose(g.seq_ret1_01.iloc[1:],g.seq_ret1_00.iloc[:-1],equal_nan=True)

    def test_learns_ordered_signal(self):
        rng=np.random.default_rng(42)
        x=rng.normal(size=(1200,2))
        f=pd.DataFrame(x,columns=["seq_ret1_00","seq_ret1_01"])
        f["target"]=(x[:,1]>0).astype(int)
        model=fit_temporal(f.iloc[:900],list(f.columns))
        for p in temporal_predictions(model,f.iloc[900:]).values():
            self.assertTrue(np.isfinite(p).all())
            self.assertGreater(np.mean((p>=.5)==f.target.iloc[900:].to_numpy()),.8)

    def test_provider_bounds_enforced(self):
        from unittest.mock import Mock
        response=Mock()
        response.content=b"DATE,DGS3MO,DGS2,DGS10\n2020-01-02,1,2,3\n2021-01-04,1,2,3\n2022-01-03,1,2,3\n"
        with patch("foresight.economic.requests.get",return_value=response):
            result=collect_yields("2021-01-01","2021-12-31")
        self.assertEqual(len(result),3)
        self.assertEqual(set(result.event_id),{"2021-01-04"})

if __name__=="__main__":
    unittest.main()
