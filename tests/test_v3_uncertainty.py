import unittest
import numpy as np
import pandas as pd
from foresight.unified import fit_unified,forecast,score

class V3UncertaintyTests(unittest.TestCase):
    def test_signed_calibration_preserves_direction_mass(self):
        rng=np.random.default_rng(42)
        def data(start,n,scale):
            dates=pd.bdate_range(start,periods=n)
            y=rng.normal(0,scale,n)
            return pd.DataFrame({"date":dates,"future_return":y,"vol20":np.full(n,.02)})
        train=data("2018-01-01",500,.03)
        early=data("2020-01-01",140,.02)
        late=data("2021-01-01",140,.015)
        p=np.full(len(late),.57)
        state,report=fit_unified(train,early,late,np.full(len(early),.57),p,3)
        self.assertIn("selected_tail_scale",report)
        self.assertIn("negative_multiplier",state)
        self.assertIn("positive_multiplier",state)
        joint=forecast(state,late,p,3)
        np.testing.assert_allclose(joint["p_up"],p,atol=1e-12)
        self.assertTrue(np.all(joint["q"][:,0]<=joint["q"][:,1]))
        self.assertTrue(np.all(joint["q"][:,1]<=joint["q"][:,2]))
        self.assertTrue(np.isfinite(score(state,late,p,3)["crps"]))
