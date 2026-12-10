import unittest
import numpy as np
import pandas as pd
from foresight.event_research import align_news,EVENT_COLS,merge_news,fit,predict
from foresight.factor_research import factor_panel
from foresight.__main__ import demo

class EventResearchTests(unittest.TestCase):
    def test_news_cutoff_dedup(self):
        raw=pd.DataFrame({"ticker":["X","X","X"],"article_date":["2024-07-03T12:00Z","2024-07-03T12:00Z","2024-07-05T21:00Z"],
                          "article_headline":["Company raises guidance","Company raises guidance","EPS misses estimates"]})
        f=align_news(raw,["X"],"2024-07-01","2024-07-10")
        self.assertEqual(f.date.dt.strftime("%Y-%m-%d").tolist(),["2024-07-05","2024-07-08"])
        self.assertEqual(f.news_count.tolist(),[1,1])
        self.assertEqual(f.event_guidance.iloc[0],1.)
        self.assertEqual(f.event_negative.iloc[1],1.)
    def test_training_and_label_invariance(self):
        p=demo();p.date=pd.to_datetime(p.date)
        q=p[p.symbol=="DEMO_A"].copy();q["symbol"]="QQQ"
        f=factor_panel(pd.concat([p,q],ignore_index=True)).dropna(subset=["target","beta60"]).copy()
        f["text"]=np.where(f.target==1,"profit beats expectations","loss misses expectations")
        for c in EVENT_COLS:f[c]=1.
        tr=f.iloc[:1000];te=f.iloc[1000:1030]
        s=fit(tr)
        a=predict(s,te);b=predict(s,te.assign(target=1-te.target))
        for k in a:np.testing.assert_allclose(a[k],b[k])
        self.assertGreater(np.mean((a["text"]>=.5)==te.target),.8)
    def test_no_archive_not_no_news(self):
        f=pd.DataFrame({"symbol":["X","Y"],"date":pd.to_datetime(["2024-07-05"]*2),"m_vol_ratio":[1.,1.],"m_ret20":[0.,0.]})
        raw=pd.DataFrame({"ticker":["X"],"article_date":["2024-07-03T12:00Z"],"article_headline":["Company reports earnings"]})
        n=align_news(raw,["X"],"2024-07-01","2024-07-10")
        m=merge_news(f,n)
        self.assertEqual(m.has_archive_news.tolist(),[True,False])

if __name__=="__main__":unittest.main()
