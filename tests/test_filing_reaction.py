import unittest
import numpy as np
import pandas as pd
from foresight.filing_reaction import align,panel_events

class FilingReactionTests(unittest.TestCase):
    def test_filing_not_announcement(self):
        raw=pd.DataFrame({"ticker":["X"],"announcement_date":["2024-07-01"],"filing_date":["2024-07-03"],
                          "accession":["a"],"form":["8-K"],"date_uncertain":["no"]})
        e=align(raw,["X"],"2024-07-01","2024-07-10")
        self.assertEqual(e.event_date.iloc[0],pd.Timestamp("2024-07-05"))
    def test_unknown_filing_date_certainty_rejected(self):
        raw=pd.DataFrame({"ticker":["X"]*3,"filing_date":["2024-07-03"]*3,
             "accession":["a","b","c"],"form":["8-K"]*3,"date_uncertain":[None,"unknown","yes"]})
        self.assertTrue(align(raw,["X"],"2024-07-01","2024-07-10").empty)
    def test_prefix_and_pre_event_scaling(self):
        dates=pd.bdate_range("2024-01-01",periods=8)
        p=pd.DataFrame({"date":dates,"symbol":"X","close":np.arange(100.,108.),
                         "resid1":.01,"resid_vol20":[.02,.02,.02,.04,.05,.06,.07,.08],
                         "volume_z20":1.,"overnight":.01})
        e=pd.DataFrame({"symbol":["X"],"event_date":[dates[3]]})
        a=panel_events(p,e)
        b=panel_events(p.iloc[:5],e)
        self.assertEqual(a.event_age.tolist(),[0,1,2])
        self.assertAlmostEqual(a.reaction_shock.iloc[0],.5)
        pd.testing.assert_frame_equal(a.iloc[:2].reset_index(drop=True),b.reset_index(drop=True))

if __name__=="__main__":unittest.main()
