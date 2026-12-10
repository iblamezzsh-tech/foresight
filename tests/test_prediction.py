import unittest

import numpy as np
import pandas as pd

from foresight.__main__ import demo
from foresight.core import EVENT_COLS
from foresight.prediction import (before, build_panel, evidence_gate, paired_block_ci,
                                  run_prediction, reliability)


class PredictionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.prices = demo()
        cls.prices.date = pd.to_datetime(cls.prices.date)
        cls.report = run_prediction(cls.prices)

    def test_report_and_abstention(self):
        r = self.report
        self.assertEqual(r["version"], "0.6.1")
        self.assertEqual(r["horizon_sessions"],3)
        self.assertEqual(len(r["forecasts"]), 3)
        self.assertEqual(len(r["selection"]["weights"]), 3)
        self.assertAlmostEqual(sum(r["selection"]["weights"].values()), 1)
        self.assertLess(r["selection"]["selection_end"],
                        r["calibration"]["historical"]["calibration_start"])
        self.assertLess(r["calibration"]["historical"]["calibration_start"], r["holdout_start"])
        for f in r["forecasts"]:
            self.assertAlmostEqual(f["p_up"] + f["p_not_up"], 1)
            if not r["evidence"]["passed"]:
                self.assertEqual(f["status"], "abstain")

    def test_prefix_invariance(self):
        cut = self.prices.date.sort_values().iloc[1200]
        prefix = self.prices.loc[self.prices.date <= cut]
        event = pd.DataFrame([["DEMO_A", cut + pd.Timedelta(days=1),
                               "news_sentiment", 0.9, "test", "future"]],
                             columns=EVENT_COLS)
        all_features, cols = build_panel(self.prices, event, 7)
        past_features, _ = build_panel(prefix, event, 7)
        left = all_features.loc[all_features.date <= cut, cols].reset_index(drop=True)
        right = past_features[cols].reset_index(drop=True)
        pd.testing.assert_frame_equal(left, right)

    def test_boundary_purges_overlapping_labels(self):
        p, _ = build_panel(self.prices, None, 7)
        cutoff = p.date.sort_values().iloc[1000]
        training = before(p, cutoff)
        self.assertTrue((training.label_end < cutoff).all())
        self.assertTrue((training.date < cutoff).all())

    def test_block_bootstrap(self):
        dates = pd.bdate_range("2020-01-01", periods=100)
        frame = pd.DataFrame({"date": dates.repeat(2), "target": np.tile([0, 1], 100)})
        correct = np.where(frame.target == 1, 0.9, 0.1)
        baseline = np.full(len(frame), 0.5)
        ci = paired_block_ci(frame, correct, baseline, 7)
        self.assertLess(ci["ci95"][1], 0)
        self.assertIsNone(paired_block_ci(frame.iloc[:20], correct[:20], baseline[:20], 7)["ci95"])

    def test_gate_never_accepts_weak_evidence(self):
        good = {"brier": 0.15, "log_loss": 0.4}
        bad = {"brier": 0.25, "log_loss": 0.7}
        self.assertFalse(evidence_gate(good, {"b": bad}, {"ci95": [-0.1, 0.01]}, True)[0])
        self.assertFalse(evidence_gate(good, {"b": bad}, {"ci95": [-0.1, -0.02]}, False)[0])
        self.assertTrue(evidence_gate(good, {"b": bad}, {"ci95": [-0.1, -0.02]}, True)[0])

    def test_reliability_counts(self):
        result = reliability([0, 1, 1], [0.1, 0.9, 1.0])
        self.assertEqual(sum(x["count"] for x in result), 3)


if __name__ == "__main__":
    unittest.main()
