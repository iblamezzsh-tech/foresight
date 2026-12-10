import unittest
from unittest.mock import patch
from foresight.prospective import weights_from_records,MIN_COHORTS

class ProspectiveTests(unittest.TestCase):
    def records(self):
        rows=[]
        import pandas as pd
        for day in pd.bdate_range("2024-01-01",periods=35):
            for symbol in ("X","Y"):
                for name,p in (("good",.9),("bad",.1),("neutral",.5)):
                    rows.append(dict(expert=name,symbol=symbol,origin=day.date().isoformat(),
                        target=(day+pd.Timedelta(days=3)).date().isoformat(),
                        created_at=day.isoformat(),settled_at=(day+pd.Timedelta(days=4)).isoformat(),
                        actual_return=.05,p=p))
        return rows

    @patch("foresight.prospective.origin_window_open",return_value=True)
    def test_no_learning_without_matured_cohorts(self,_):
        w,n=weights_from_records(self.records(),["good","bad","neutral"],"2024-01-03",["X","Y"])
        self.assertEqual(n,0)
        self.assertEqual(w["neutral"],1.)

    @patch("foresight.prospective.origin_window_open",return_value=True)
    def test_learning_and_incomplete_cohort(self,_):
        rows=self.records()
        w,n=weights_from_records(rows,["good","bad","neutral"],"2024-04-01",["X","Y"])
        self.assertGreaterEqual(n,MIN_COHORTS)
        self.assertGreater(w["good"],w["bad"])
        self.assertAlmostEqual(sum(w.values()),1.)
        w2,n2=weights_from_records(rows[1:],["good","bad","neutral"],"2024-04-01",["X","Y"])
        self.assertEqual(n2,n-1)

    @patch("foresight.prospective.origin_window_open",return_value=False)
    def test_late_records_rejected(self,_):
        w,n=weights_from_records(self.records(),["good","bad","neutral"],"2024-04-01",["X","Y"])
        self.assertEqual(n,0)
        self.assertEqual(w["neutral"],1.)

if __name__=="__main__":
    unittest.main()
