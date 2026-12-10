import unittest
import numpy as np
import pandas as pd
from foresight.__main__ import demo
from foresight import research_hub as hub
from foresight.factor_research import factor_panel

class ResearchHubTests(unittest.TestCase):
    def test_missing_inputs_and_zero_weight(self):
        p=demo();p.date=pd.to_datetime(p.date)
        state=hub.fit(p,p[["symbol","date"]].assign(target=1,label_end=p.date),{},"2020-01-01")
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

if __name__=="__main__":unittest.main()
