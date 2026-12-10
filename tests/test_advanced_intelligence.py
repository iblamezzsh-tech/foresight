import unittest
from unittest.mock import patch,Mock
import numpy as np
import pandas as pd
from foresight.deep import fit_deep,predict_deep,ARCH
from foresight.bandit import select,MIN_COHORTS
from foresight.reasoning import analyze
from foresight.autonomy import plan_for_day,cycle,run

class AdvancedTests(unittest.TestCase):
    def test_deep_learns_synthetic_signal(self):
        rng=np.random.default_rng(42)
        from foresight.factor_research import COLS
        x=rng.normal(size=(1600,len(COLS)))
        f=pd.DataFrame(x,columns=COLS)
        f["date"]=pd.bdate_range("2010-01-01",periods=len(f))
        f["symbol"]="X"
        f["target"]=(x[:,0]+x[:,1]>.0).astype(int)
        m=fit_deep(f.iloc[:1200])
        self.assertEqual(m["architecture"],list(ARCH))
        p=predict_deep(m,f.iloc[1200:])
        self.assertGreater(np.mean((p>=.5)==f.target.iloc[1200:].to_numpy()),.8)
        np.testing.assert_allclose(p,predict_deep(m,f.iloc[1200:].assign(target=0)))
    def test_insufficient_deep_data(self):
        f=pd.DataFrame({"date":pd.to_datetime(["2024-01-02"]),"target":[1]})
        self.assertIsNone(fit_deep(f))
    @patch("foresight.bandit.origin_window_open",return_value=True)
    def test_bandit_learning_and_future_exclusion(self,_):
        rows=[]
        for day in pd.bdate_range("2023-01-02",periods=40):
            for arm,p in (("neutral",.5),("good",.9),("bad",.1)):
                rows.append(dict(arm=arm,symbol="X",origin=day.date().isoformat(),
                    target=(day+pd.Timedelta(days=3)).date().isoformat(),p=p,actual_return=.02,
                    created_at=day.isoformat()+"Z" if False else day.tz_localize("UTC").isoformat(),
                    settled_at=(day.tz_localize("UTC")+pd.Timedelta(days=4)).isoformat()))
        a=select(rows,["neutral","good","bad"],["X"],"2024-01-01","2024-01-01T22:00:00Z")
        self.assertGreaterEqual(a["cohorts"],MIN_COHORTS)
        self.assertEqual(a["action"],"good")
        b=select(rows,["neutral","good","bad"],["X"],"2023-01-03","2023-01-03T22:00:00Z")
        self.assertEqual(b["action"],"neutral")
        c=select([dict(r,settled_at="2025-01-01T00:00:00Z") for r in rows],
                 ["neutral","good","bad"],["X"],"2024-01-01","2024-01-01T22:00:00Z")
        self.assertEqual(c["cohorts"],0)
    def test_reasoning_does_not_modify_primary(self):
        f={"p_up":.6,"research_experts":{"deep":{"status":"shadow_prediction","p_up":.2}}}
        r=analyze(f)
        self.assertEqual(r["type"],"domain_reasoning_not_agi")
        self.assertEqual(f["p_up"],.6)
        self.assertIn("cross_domain_disagreement",r["limitations"])
        self.assertIn("headline",r["missing_experts"])
        self.assertAlmostEqual(sum(s["probability"] for s in r["scenarios"]),1.)
    def test_plan_is_immutable(self):
        p=[{"adapter":"market","args":{"end":"latest_completed"}}]
        self.assertEqual(plan_for_day(p,"2024-01-02")[0]["args"]["end"],"2024-01-02")
        self.assertEqual(p[0]["args"]["end"],"latest_completed")
    @patch("foresight.autonomy.origin_window_open",return_value=False)
    def test_closed_window_has_no_side_effects(self,_):
        self.assertEqual(cycle({})["status"],"outside_origin_window")
    def test_run_budget(self):
        with self.assertRaises(ValueError):list(run({},97,900))
        with self.assertRaises(ValueError):list(run({},1,1))

if __name__=="__main__":unittest.main()
