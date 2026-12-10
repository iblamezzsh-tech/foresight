import unittest
import pandas as pd
import numpy as np
from foresight.earnings_research import align_earnings,merge_events

class EarningsTests(unittest.TestCase):
    def test_publication_not_weekly_date(self):
        raw=pd.DataFrame({"ticker":["X","X"],"date":["2024-06-01","2024-06-08"],
                          "date_pub":["2024-07-03","2024-07-03"],"actual_earning_result":[1.2,1.2],
                          "estimated_earning":[1.,1.],"surprise_probability":[.99,-.99]})
        a=align_earnings(raw,["X"],"2024-06-01","2024-08-01")
        self.assertEqual(len(a),1)
        self.assertEqual(a.date.iloc[0],pd.Timestamp("2024-07-05"))
        self.assertAlmostEqual(a.eps_relative_surprise.iloc[0],.2)
        self.assertNotIn("surprise_probability",a)
    def test_conflicting_revisions_discarded(self):
        raw=pd.DataFrame({"ticker":["X","X"],"date_pub":["2024-07-03"]*2,
                          "actual_earning_result":[1.2,1.4],"estimated_earning":[1.,1.]})
        self.assertTrue(align_earnings(raw,["X"],"2024-06-01","2024-08-01").empty)
    def test_reaction_uses_origin_only(self):
        raw=pd.DataFrame({"ticker":["X"],"date_pub":["2024-07-03"],"actual_earning_result":[1.2],"estimated_earning":[1.]})
        e=align_earnings(raw,["X"],"2024-07-01","2024-08-01")
        f=pd.DataFrame({"symbol":["X","X"],"date":pd.to_datetime(["2024-07-03","2024-07-05"]),
                        "resid1":[.01,.04],"resid_vol20":[.02,.02],"volume_z20":[1.,2.],
                        "overnight":[.01,.01],"s_vol20":[.02,.02],"m_vol_ratio":[1.,1.]})
        a=merge_events(f,e)
        self.assertEqual(len(a),1)
        self.assertAlmostEqual(a.earnings_reaction.iloc[0],2.)
        self.assertAlmostEqual(a.surprise_reaction.iloc[0],.4)

if __name__=="__main__":unittest.main()
