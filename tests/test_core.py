import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from foresight.__main__ import demo
from foresight.core import chronological_split, features, read_prices, run, EVENT_COLS


class CoreTests(unittest.TestCase):
    def setUp(self):
        self.prices = demo()
        self.prices.date = pd.to_datetime(self.prices.date)

    def test_label_and_purge(self):
        frame = features(self.prices, horizon=7)
        first = frame.loc[frame.symbol == "DEMO_A"].reset_index(drop=True)
        self.assertEqual(first.loc[0, "label_end"], first.loc[7, "date"])
        self.assertEqual(first.loc[0, "target"], float(first.loc[7, "close"] > first.loc[0, "close"]))
        self.assertTrue(first.target.tail(7).isna().all())
        labeled = frame.dropna(subset=["ret20", "vol20", "target", "label_end"])
        train, test, cutoff = chronological_split(labeled)
        self.assertLess(train.label_end.max(), test.date.min())
        self.assertEqual(test.date.min(), cutoff)

    def test_future_event_not_visible(self):
        when = self.prices.date.min() + pd.Timedelta(days=60)
        event = pd.DataFrame([["DEMO_A", when, "revenue", 123, "test", "1"]], columns=EVENT_COLS)
        frame = features(self.prices, event)
        subset = frame.loc[frame.symbol == "DEMO_A"]
        self.assertTrue(subset.loc[subset.date < when, "revenue"].isna().all())
        self.assertTrue((subset.loc[subset.date >= when, "revenue"] == 123).all())

    def test_end_to_end(self):
        report = run(self.prices)
        self.assertEqual(len(report["forecasts"]), 3)
        for row in report["forecasts"]:
            self.assertTrue(0 <= row["p_up"] <= 1)
            self.assertAlmostEqual(row["p_up"] + row["p_not_up"], 1)
        self.assertTrue(np.isfinite(report["metrics"]["model"]["log_loss"]))

    def test_duplicate_prices_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "prices.csv"
            pd.concat([self.prices, self.prices.iloc[:1]]).to_csv(path, index=False)
            with self.assertRaises(ValueError):
                read_prices(path)


if __name__ == "__main__":
    unittest.main()
