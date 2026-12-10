import unittest
import numpy as np
import pandas as pd
from foresight.continual_research import run,_choose
from scripts.world_model_benchmark import synthetic

class ContinualResearchTests(unittest.TestCase):
    def test_actual_refits_and_matured_strategy(self):
        result=run(synthetic(),"2022-01-03",block=40,max_blocks=3)
        self.assertEqual(len(result["blocks"]),3)
        self.assertEqual(result["promotion"],"disabled")
        for b in result["blocks"]:
            self.assertLess(b["train_label_end"],b["origin"])
            self.assertEqual(b["parameter_refits"],3)
        self.assertEqual(result["blocks"][0]["matured_strategy_dates"],0)
        self.assertTrue(np.isfinite(result["metrics"]["brier"]))

    def test_late_outcomes_do_not_select_strategy(self):
        h=[{"label_end":"2024-05-01","dates":90,"loss":{"expanding":.3,"rolling252":.1,"rolling504":.2}}]
        self.assertEqual(_choose(h,pd.Timestamp("2024-04-30")),("expanding",0))
        self.assertEqual(_choose(h,pd.Timestamp("2024-05-02")),("rolling252",90))
