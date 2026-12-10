import unittest
from unittest.mock import patch
import numpy as np
import pandas as pd
from foresight.headlines import snapshot,fit_headline_expert,predict_headlines,matrix

class HeadlineTests(unittest.TestCase):
    def article(self,title,stamp="2024-07-02T20:01:00Z"):
        return {"id":title,"content":{"title":title,"pubDate":stamp,
              "provider":{"displayName":"Example"},"canonicalUrl":{"url":"https://example.org/a"}}}
    def test_snapshot_filters_future_and_duplicates(self):
        a=self.article("Revenue grows")
        result=snapshot("X",[a,a,self.article("future","2024-07-04T00:00:00Z")],
                        "2024-07-02","2024-07-03T00:00:00Z")
        self.assertEqual(len(result["articles"]),1)
        self.assertEqual(result["target"],"2024-07-08")
        self.assertNotIn("title",result["articles"][0])
        self.assertGreater(matrix([result]).nnz,0)
    def test_insufficient_data_fails_closed(self):
        self.assertIsNone(fit_headline_expert([],{},"2025-01-01T00:00:00Z")["model"])
    @patch("foresight.headlines.origin_window_open",return_value=True)
    @patch("foresight.headlines.target_session",side_effect=lambda origin,h:pd.Timestamp(origin)+pd.Timedelta(days=5))
    def test_independent_text_learning_and_future_exclusion(self,_target,_window):
        rows=[]; outcomes={}
        for i,day in enumerate(pd.bdate_range("2023-01-02",periods=120)):
            positive=i%2==0
            title="revenue growth strong profits" if positive else "loss bankruptcy declining sales"
            timestamp=day.tz_localize("UTC")+pd.Timedelta(hours=21)
            r=snapshot("X",[self.article(title,timestamp.isoformat())],day.date().isoformat(),timestamp)
            rows.append(r)
            outcomes["X",r["origin"]]={"target":r["target"],"settled_at":(timestamp+pd.Timedelta(days=6)).isoformat(),
                                      "actual_return":.05 if positive else -.05}
        state=fit_headline_expert(rows,outcomes,"2024-01-01T00:00:00Z")
        self.assertEqual(state["status"],"trained_research_only")
        p=predict_headlines(state,rows)
        self.assertGreater(p[0],p[1])
        self.assertIsNone(fit_headline_expert(rows,outcomes,"2023-01-10T00:00:00Z")["model"])

if __name__=="__main__":
    unittest.main()
