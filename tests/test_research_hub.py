import unittest
import numpy as np
import pandas as pd
from foresight.__main__ import demo
from foresight import research_hub as hub
from foresight.factor_research import factor_panel

class ResearchHubTests(unittest.TestCase):
    def test_missing_inputs_and_zero_weight(self):
        p=demo();p.date=pd.to_datetime(p.date)
        past=p[p.date<pd.Timestamp("2020-01-01")]
        state=hub.fit(p,past[["symbol","date"]].assign(target=1,label_end=past.date),{},"2020-01-01")
        self.assertEqual(set(state["status"]),set(hub.NAMES))
        self.assertFalse(state["models"])
        report={"forecasts":[{"symbol":"DEMO_A","as_of":"2020-01-01","p_up":.6}]}
        hub.attach(report,state,{})
        self.assertEqual(report["forecasts"][0]["p_up"],.6)
        self.assertTrue(all(x["weight"]==0 and x["p_up"] is None for x in report["forecasts"][0]["research_experts"].values()))

    def test_factor_shared_training_and_live_keys(self):
        p=demo();p.date=pd.to_datetime(p.date)
        q=p[p.symbol=="DEMO_A"].assign(symbol="CTX:QQQ")
        data=pd.concat([p,q],ignore_index=True)
        f=factor_panel(pd.concat([p,q.assign(symbol="QQQ")],ignore_index=True))
        cutoff=pd.Timestamp("2021-01-01")
        train=f[(f.date<cutoff)&(f.label_end<cutoff)].dropna(subset=["target"])
        state=hub.fit(data,train,{},cutoff)
        self.assertIn("factor",state["models"])
        self.assertLess(pd.Timestamp(state["status"]["factor"]["train_label_end"]),cutoff)
        test=f[(f.date>=cutoff)&f.target.notna()].iloc[:100]
        pred=hub.predict(state,data,test,{})
        self.assertEqual(len(pred["factor"]),len(test))
        result=hub.evaluate_matched(state,pred,test,np.full(len(test),.5))
        self.assertEqual(result["experts"]["factor"]["coverage"],1.)
        self.assertEqual(result["experts"]["factor"]["weight"],0.)
        keys=f.loc[f.date==f.date.max(),["symbol","date"]]
        self.assertEqual(len(hub.predict(state,data,keys,{})["factor"]),3)

    def test_reject_mismatched_labels(self):
        f=pd.DataFrame({"symbol":["X"],"date":pd.to_datetime(["2024-01-02"]),
                        "target":[1.],"label_end":pd.to_datetime(["2024-01-05"])})
        with self.assertRaises(ValueError):hub.match(f,f.assign(target=0.),True)

    def test_all_six_train_and_predict(self):
        from unittest.mock import patch
        from foresight.transfer import CONTEXT
        p=demo();p.date=pd.to_datetime(p.date)
        q=p[p.symbol=="DEMO_A"].copy()
        data=pd.concat([p]+[q.assign(symbol="CTX:"+s) for s in CONTEXT],ignore_index=True)
        f=factor_panel(pd.concat([p,q.assign(symbol="QQQ")],ignore_index=True))
        cutoff=pd.Timestamp("2021-07-01")
        train=f[(f.date<cutoff)&(f.label_end<cutoff)].dropna(subset=["target"])
        dates=sorted(p.date.unique())
        news=[]; earn=[]; filings=[]
        for s in p.symbol.unique():
            for d in dates[::2]:
                pub=(pd.Timestamp(d)-pd.Timedelta(days=1)).date().isoformat()
                news.append({"ticker":s,"article_date":pub,"article_headline":"revenue beats guidance"})
                earn.append({"ticker":s,"date_pub":pub,"actual_earning_result":1.1,"estimated_earning":1.})
                filings.append({"ticker":s,"filing_date":pub,"accession":s+pub,"form":"8-K","date_uncertain":"no"})
        raw={"event":pd.DataFrame(news),"earnings":pd.DataFrame(earn),"filing":pd.DataFrame(filings)}
        snapshots=[]; outcomes={}
        eligible=f.dropna(subset=["target","label_end"])
        for r in eligible.itertuples():
            d=r.date.date().isoformat(); end=r.label_end.date().isoformat()
            snapshots.append({"schema":1,"dim":2048,"symbol":r.symbol,"origin":d,"target":end,
                              "observed_at":d+"T22:00:00Z","indices":[int(r.target)],"values":[1.]})
            outcomes[(r.symbol,d)]={"target":end,"actual_return":.01 if r.target else -.01,
                                   "settled_at":end+"T22:00:00Z"}
        raw.update(headline=snapshots,outcomes=outcomes)
        # Synthetic fixture only; clock validity is separately covered in test_headlines.
        with patch("foresight.headlines.origin_window_open",return_value=True),patch("foresight.research_hub.origin_window_open",return_value=True):
            state=hub.fit(data,train,raw,cutoff)
            self.assertEqual(set(state["models"]),set(hub.CORE_RESEARCH))
            test=f[(f.date>=cutoff)&f.target.notna()]
            sample=test.groupby("symbol").head(12)
            result=hub.predict(state,data,sample,raw)
            self.assertEqual(set(result),set(hub.CORE_RESEARCH))
            self.assertTrue(all(len(v)>0 for v in result.values()))
            score=hub.evaluate_matched(state,result,sample,np.full(len(sample),.5))
            self.assertTrue(all(v["weight"]==0 for v in score["experts"].values()))

    def test_record_shadow_only_when_available(self):
        import tempfile
        from pathlib import Path
        from unittest.mock import patch
        from foresight.ledger import record,connect
        origin="2024-07-02"
        f={"symbol":"X","as_of":origin,"target_session":"2024-07-08","reference_close":100.,"p_up":.6,"status":"abstain",
           "research_experts":{"factor":{"weight":0.,"status":"shadow_prediction","p_up":.55},
                               "event":{"weight":0.,"status":"unavailable","p_up":None}}}
        b={"synthetic":False,"holdout_end":"2024-06-01","model_id":"m","horizon":3}
        with tempfile.TemporaryDirectory() as tmp,patch("foresight.ledger.latest_completed",return_value=pd.Timestamp(origin)),patch("foresight.ledger.origin_window_open",return_value=True):
            path=Path(tmp)/"ledger.db"
            r=record(path,{"forecast_as_of":origin,"forecasts":[f]},b)
            self.assertEqual(r["research_inserted"],1)
            db=connect(path)
            self.assertEqual(db.execute("SELECT COUNT(*) FROM forecasts").fetchone()[0],2)
            self.assertEqual(db.execute("SELECT p FROM forecasts WHERE status='research'").fetchone()[0],.55)
            db.close()
            f["research_experts"]["factor"]["weight"]=.2
            with self.assertRaises(ValueError):record(path,{"forecast_as_of":origin,"forecasts":[f]},b)

if __name__=="__main__":unittest.main()
