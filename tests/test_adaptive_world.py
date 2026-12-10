import unittest
import numpy as np
import pandas as pd
from foresight import adaptive_world as a
from foresight.neural_world import panel,FEATURES,OUTPUTS
from scripts.world_model_benchmark import synthetic

class AdaptiveWorldTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        f=panel(synthetic())
        cutoff=pd.Timestamp("2021-01-04")
        cls.train=f[(f.date<cutoff)&(f.label_end<cutoff)].dropna(subset=[*FEATURES,*OUTPUTS])
        cls.test=f[(f.date>=cutoff)&f.target.notna()].head(12)
        cls.state=a.select(cls.train,list(FEATURES),OUTPUTS)

    def test_temporal_architecture_and_maturity(self):
        s=self.state
        self.assertIn(s["mode"],a.MODES)
        self.assertLess(s["selection"]["fit_label_end"],s["selection"]["selection_start"])
        self.assertLess(s["trained_until"],self.test.date.min().date().isoformat())
        self.assertTrue(np.isfinite(a.predict(s,self.test)).all())

    def test_memory_no_future_and_labels_not_features(self):
        s=self.state
        memory=a.recall(s,self.test)
        for r,m in zip(self.test.itertuples(),memory):
            self.assertGreater(m["matched_dates"],0)
            self.assertTrue(all(e["label_end"]<r.date.date().isoformat() for e in m["examples"]))
        np.testing.assert_allclose(a.predict(s,self.test),a.predict(s,self.test.assign(target=0)))
        with self.assertRaises(ValueError):a.recall(s,self.train.tail(4))
