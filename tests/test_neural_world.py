import unittest
import numpy as np
import pandas as pd
from foresight.neural_world import panel,fit,predict,FEATURES,OUTPUTS
from foresight.sessions import sessions
from foresight import research_hub as hub

def prices():
    rng=np.random.default_rng(123)
    days=sessions("2019-01-01","2021-12-31")
    chunks=[]
    for s in ("X","Y"):
        r=rng.normal(0,.01,len(days))
        chunks.append(pd.DataFrame({"symbol":s,"date":days,"close":100*np.exp(np.cumsum(r)),
                                    "volume":rng.integers(1000,2000,len(days))}))
    return pd.concat(chunks,ignore_index=True)

class WorldModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.prices=prices()
        cls.frame=panel(cls.prices)
        cls.boundary=pd.Timestamp("2021-01-01")
        cls.train=cls.frame[(cls.frame.date<cls.boundary)&(cls.frame.label_end<cls.boundary)].copy()
        cls.model=fit(cls.train)

    def test_purged_transition_training(self):
        m=self.model
        self.assertIsNotNone(m)
        self.assertLess(m["train_label_end"],m["calibration_start"])
        self.assertLess(pd.Timestamp(m["calibration_label_end"]),self.boundary)
        self.assertEqual(m["residuals"].shape,(512,len(OUTPUTS)))
        self.assertFalse(set(m["features"])&set(OUTPUTS))

    def test_future_changes_do_not_change_origin_features_or_prediction(self):
        cutoff=pd.Timestamp("2021-06-01")
        f=self.frame[self.frame.date==cutoff]
        a=predict(self.model,f)
        changed=self.prices.copy()
        changed.loc[changed.date>cutoff,"close"]*=2.
        g=panel(changed)
        b=predict(self.model,g[g.date==cutoff])
        np.testing.assert_allclose(a.p,b.p)
        self.assertEqual(a.scenario.tolist(),b.scenario.tolist())
        self.assertEqual(len(a),2)
        for sc in a.scenario:
            q=sc["return_path_quantiles"]
            self.assertTrue(np.all(np.array(q["p05"])<=np.array(q["p50"])))
            self.assertTrue(np.all(np.array(q["p50"])<=np.array(q["p95"])))

    def test_hypotheses_do_not_use_later_labels(self):
        from foresight.hypothesis_lab import discover,evaluate
        a=discover(self.train,self.boundary)
        modified=self.frame.copy()
        modified.loc[modified.label_end>=self.boundary,"target"]=1-modified.loc[modified.label_end>=self.boundary,"target"]
        self.assertEqual(a,discover(modified,self.boundary))
        self.assertTrue(all(x["trained_until"]<self.boundary.date().isoformat() for x in a))
        test=self.frame[(self.frame.date>=self.boundary)&self.frame.target.notna()]
        result=evaluate(a,test)
        self.assertEqual(len(a),len(result))

    def test_refuses_early_inference(self):
        with self.assertRaises(ValueError):predict(self.model,self.train.tail(20))

    def test_hub_integration_without_qqq(self):
        state=hub.fit(self.prices,self.train,{},self.boundary,only_world=True)
        self.assertEqual(set(state["models"]),{"neural_world"})
        keys=self.frame.loc[self.frame.date==self.frame.date.max(),["symbol","date"]]
        pred=hub.predict(state,self.prices,keys,{})
        report={"forecasts":[{"symbol":s,"as_of":d.date().isoformat(),"p_up":.51} for s,d in zip(keys.symbol,keys.date)]}
        hub.attach(report,state,pred)
        for r in report["forecasts"]:
            self.assertEqual(r["p_up"],.51)
            self.assertEqual(r["research_experts"]["neural_world"]["weight"],0.)
            self.assertIn("neural_world_scenarios",r)

if __name__=="__main__":unittest.main()
