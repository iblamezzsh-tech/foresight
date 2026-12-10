import unittest
import numpy as np
import pandas as pd
from foresight.cognitive_core import fit,apply,validate,ELIGIBLE

def fixture():
    days=pd.bdate_range("2020-01-01",periods=240)
    rows=pd.DataFrame({"symbol":"X","date":days,"label_end":days+pd.offsets.BDay(3),
                       "target":np.arange(len(days))%2,"regime":np.where(np.arange(len(days))%3,"normal","stress")})
    cut=days[130]
    early=rows[rows.label_end<cut]
    late=rows[rows.date>=cut]
    pred={"neural_world":rows[["symbol","date"]].assign(p=np.where(rows.target,.95,.05)),
          "information_v2":rows[["symbol","date"]].assign(p=np.where(rows.target,.85,.15))}
    return early,late,pred

class CognitiveCoreTests(unittest.TestCase):
    def test_active_gate_changes_probability(self):
        early,late,pred=fixture()
        s=fit(early,late,np.full(len(early),.5),np.full(len(late),.5),pred,pred)
        self.assertNotEqual(s["policy"],"reference")
        p,d=apply(s,late,np.full(len(late),.5),pred)
        self.assertLess(np.mean((p-late.target)**2),.1)
        from foresight.unified import forecast
        risk={"mode":"static","multiplier":1.,"negative":[-.02]*64,"positive":[.03]*64}
        joint=forecast(risk,late,p,3)
        np.testing.assert_allclose(joint["p_up"],p,atol=1e-12)
        np.testing.assert_allclose(joint["mean"],.03*p-.02*(1-p),atol=1e-12)
        self.assertGreater(d[0]["effective_weights"].get("neural_world",0),0.)
        self.assertGreaterEqual(d[0]["effective_weights"]["reference"],.2-1e-9)
        missing,details=apply(s,late,np.full(len(late),.5),{})
        np.testing.assert_allclose(missing,.5)
        self.assertAlmostEqual(details[0]["effective_weights"]["reference"],1.)
        row={"symbol":"X","as_of":late.iloc[0].date.date().isoformat(),"regime":late.iloc[0].regime,
             "p_up":float(p[0]),"cognitive_core":d[0],
             "research_experts":{n:{"status":"shadow_prediction","weight":0.,"p_up":float(q.loc[q.date==late.iloc[0].date,"p"].iloc[0])} for n,q in pred.items()}}
        self.assertEqual(validate(row,s),.5)
        row["p_up"]=.5
        with self.assertRaises(ValueError):validate(row,s)

    def test_bad_experts_rejected_and_purge_enforced(self):
        early,late,pred=fixture()
        bad={n:q.assign(p=1-q.p) for n,q in pred.items()}
        s=fit(early,late,np.full(len(early),.5),np.full(len(late),.5),bad,bad)
        self.assertEqual(s["policy"],"reference")
        with self.assertRaises(ValueError):
            fit(early.assign(label_end=late.date.min()),late,np.full(len(early),.5),np.full(len(late),.5),pred,pred)

    def test_excluded_archive_cannot_change_primary(self):
        early,late,pred=fixture()
        p={"event":pred["neural_world"]}
        s=fit(early,late,np.full(len(early),.5),np.full(len(late),.5),p,p)
        self.assertEqual(s["policy"],"reference")

if __name__=="__main__":unittest.main()
