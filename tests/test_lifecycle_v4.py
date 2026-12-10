import unittest
from unittest.mock import patch
import tempfile
from pathlib import Path
import numpy as np
import pandas as pd
from foresight.lifecycle import contributions,attach_feedback,request,resume
from foresight.recurrent import RecurrentTransition

class LifecycleV4(unittest.TestCase):
    def test_recurrent_parameters_actually_learn(self):
        rng=np.random.default_rng(3)
        x=rng.normal(size=(256,6));y=(x[:,0]+x[:,4])[:,None]
        m=RecurrentTransition([[0,1],[2,3],[4,5]],epochs=12).fit(x[:200],y[:200])
        self.assertGreater(m.recurrent_update_norm,.001)
        self.assertTrue(np.isfinite(m.predict(x[200:])).all())
        self.assertLess(np.mean((m.predict(x[200:])-y[200:])**2),np.mean(y[200:]**2))
    def test_contribution_reconciles_and_distinguishes_shadow(self):
        row={"p_up":.6,"cognitive_core":{"reference_p":.5,"effective_weights":{"reference":.5,"deep":.5}},
             "research_experts":{"deep":{"status":"shadow_prediction","weight":0.,"p_up":.7}}}
        c=contributions(row)
        self.assertEqual(next(x for x in c if x["expert"]=="deep")["primary_weight"],.5)
        self.assertAlmostEqual(sum(x["weighted_probability"] for x in c),.6)
        row["p_up"]=.8
        with self.assertRaises(ValueError):contributions(row)
    @patch("foresight.bandit.attach")
    @patch("foresight.adaptive_fusion.attach")
    def test_shared_feedback_cutoff(self,fusion,bandit):
        report={"observation_cutoff":"2024-07-03T18:00Z","forecasts":[{"p_up":.5}]}
        attach_feedback("db",report,{"horizon":3},"2024-07-03T18:00Z")
        self.assertEqual(bandit.call_args.args[-1],fusion.call_args.args[-1])
        with self.assertRaises(ValueError):attach_feedback("db",report,{"horizon":3},"2024-07-03T19:00Z")
    def test_information_delay_requires_whole_window(self):
        from test_information_v2 import record
        from foresight.information_v2 import parse,panel
        k=pd.DataFrame({"symbol":["X"],"date":pd.to_datetime(["2024-07-02"])})
        r=parse(record(observed_at="2024-07-02T20:30:00Z"))
        self.assertTrue(panel([r],k).empty)
        self.assertTrue(panel([r],k,60,"2024-07-02T20:45Z").empty)
        self.assertEqual(len(panel([r],k,60,"2024-07-02T21:00Z")),1)
    def test_checkpoint_missing_does_not_fabricate(self):
        with tempfile.TemporaryDirectory() as td:
            self.assertEqual(resume({"ledger":Path(td)/"db"},{"model_id":"m"},"2024-07-02")["status"],"no_research_checkpoint")

    def test_attempt_consumes_retrospective_window(self):
        from foresight.experiment_history import audit_attempt,reserve
        with tempfile.TemporaryDirectory() as td:
            path=Path(td)/"experiments.db"
            self.assertEqual(audit_attempt("a","2027-01-01","2027-03-01",path)["prior_overlapping_attempts"],0)
            self.assertEqual(audit_attempt("b","2027-02-01","2027-04-01",path)["prior_overlapping_attempts"],1)
            self.assertFalse(reserve(path,{"model_id":"x","horizon":3,"holdout_start":"2027-03-01","holdout_end":"2027-05-01"}))
