import unittest
from unittest.mock import patch
import numpy as np
import pandas as pd
from foresight.causal_research import study
from foresight.adaptive_fusion import learn,validate,POLICY

class CognitionResearchTests(unittest.TestCase):
    def test_observational_study_excludes_future_labels(self):
        rng=np.random.default_rng(42)
        days=pd.bdate_range("2020-01-01",periods=320)
        f=pd.DataFrame({"symbol":"X","date":days,"label_end":days+pd.offsets.BDay(3),
                        "ret1":rng.normal(size=len(days)),"ret5":rng.normal(size=len(days)),
                        "ret20":rng.normal(size=len(days)),"vol20":rng.uniform(.1,1,len(days)),
                        "volume_ratio":rng.uniform(0,2,len(days))})
        f["target"]=(f.ret1+rng.normal(size=len(f))>0).astype(int)
        origin=days[-1]
        a=study(f,origin,3)
        g=f.copy();g.loc[g.label_end>=origin,"target"]=1-g.loc[g.label_end>=origin,"target"]
        self.assertEqual(a,study(g,origin,3))
        self.assertEqual(a["identification"],"not_established")
        e=a["studies"]["positive_daily_return"]
        self.assertEqual(e["status"],"adjusted_association_only")
        self.assertGreater(e["estimate"],0)
        self.assertIn("weighted_control_balance",e)
        self.assertIn("0.05",e["additive_bias_sensitivity"])
        self.assertLess(e["train_label_end"],e["evaluation_start"])

    @patch("foresight.adaptive_fusion.origin_window_open",return_value=True)
    def test_learns_matched_experience_and_rejects_future(self,_):
        rows=[]; days=pd.bdate_range("2020-01-01",periods=200)
        arms=["primary","expert:neutral","expert:ensemble","research:deep"]
        for i,day in enumerate(days):
            y=i%2; target=day+pd.offsets.BDay(3)
            for arm,p in zip(arms,[.5,.5,.9 if y else .1,.9 if y else .1]):
                rows.append(dict(arm=arm,symbol="X",origin=day.date().isoformat(),target=target.date().isoformat(),
                                 created_at=day.tz_localize("UTC").isoformat(),settled_at=(target.tz_localize("UTC")+pd.Timedelta(hours=20)).isoformat(),p=p,actual_return=.02 if y else -.02))
        out=learn(rows,["X"],arms,"2022-01-01","2022-01-01T22:00Z")
        self.assertEqual(out["action"],"learned_mixture")
        self.assertIn("research:deep",out["weights"])
        self.assertAlmostEqual(sum(out["weights"].values()),1.)
        self.assertEqual(out["primary_weight"],0.)
        self.assertEqual(out["validation_protocol"],"prequential_actual_settlement_clock")
        self.assertGreater(out["validation_history_range"][1],out["validation_history_range"][0])
        late=[dict(r,settled_at="2021-12-31T22:00Z") for r in rows]
        self.assertEqual(learn(late,["X"],arms,"2022-01-01","2022-01-01T22:00Z")["action"],"primary_fallback")
        future=[dict(r,settled_at="2023-01-01T22:00Z") for r in rows]
        self.assertEqual(learn(future,["X"],arms,"2022-01-01","2022-01-01T22:00Z")["action"],"primary_fallback")
        sparse=[r for r in rows if r["arm"]!="research:deep"]
        self.assertNotIn("research:deep",learn(sparse,["X"],arms,"2022-01-01","2022-01-01T22:00Z")["weights"])

    def test_policy_provenance(self):
        row={"p_up":.6,"adaptive_fusion":{"policy":POLICY,"weight":0.,"p_up":.6,"status":"insufficient_matched_experience"}}
        policy={"policy":POLICY,"weights":{"primary":1.},"primary_weight":0.,
                "status":"insufficient_matched_experience","action":"primary_fallback"}
        self.assertEqual(validate(row,policy),.6)
        row["adaptive_fusion"]["p_up"]=.7
        with self.assertRaises(ValueError):validate(row,policy)

if __name__=="__main__":unittest.main()
