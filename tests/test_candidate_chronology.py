"""Candidate chronology contracts; synthetic evidence, never market-skill claims."""
import copy
import hashlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import pandas as pd
from foresight import engine
from foresight.prediction import run_prediction
from foresight.registry import load
from foresight.sessions import sessions

def labeled():
    dates=sessions("2016-01-01","2026-11-30")
    return pd.DataFrame([(s,d,dates[i+3],float((i+j)%2),.02 if (i+j)%2 else -.02,"normal")
        for j,s in enumerate(("X","Y")) for i,d in enumerate(dates) if 60<=i<len(dates)-3],
        columns=["symbol","date","label_end","target","future_return","regime"])

class CandidateChronologyTests(unittest.TestCase):
    def test_reviewed_real_span_budget_and_strict_maturity(self):
        frame=labeled()
        parts,manifest=engine.candidate_blocks(frame,"2024-01-02",["X","Y"])
        counts=[parts[n].date.nunique() for n in (*engine.CANDIDATE_STAGES,"F")]
        self.assertEqual(counts,[815,125,122,249,125,121,124,121,123,728])
        self.assertEqual(sum(counts),2653)
        self.assertEqual(sum(x["purged_origins"] for x in manifest["stages"].values()),27)
        ordered=list(parts.values())
        for a,b in zip(ordered,ordered[1:]):
            self.assertLess(a.label_end.max(),b.date.min())
            self.assertTrue(set(a.date).isdisjoint(set(b.date)))
        self.assertEqual(manifest["evaluation_scope"],"retrospective_exploratory_not_confirmatory")

    def test_fail_closed_short_span_incomplete_cohort_and_maturity(self):
        frame=labeled()
        for bad in (frame.iloc[1:],frame.assign(label_end=frame.date),frame[frame.date>="2022-01-01"]):
            with self.subTest(rows=len(bad)),self.assertRaises(ValueError):
                engine.candidate_blocks(bad,"2024-01-02",["X","Y"])
        with self.assertRaisesRegex(ValueError,"explicit historical"):
            engine.candidate_blocks(frame,None,["X","Y"])

    def test_late_label_intervention_preserves_earlier_vintages(self):
        parts,_=engine.candidate_blocks(labeled(),"2024-01-02",["X","Y"])
        original=pd.concat([parts[n] for n in ("B","C","D1","D2","E1","E2")])
        # A fixed synthetic expert signal; later interventions modify labels,
        # never the pre-existing predictions.
        pred={"deep":original[["symbol","date"]].assign(p=np.where(original.target==1,.95,.05))}
        def run(blocks):
            visited=[];risk_inputs=[]
            def ref(rows):
                name=next(n for n,f in blocks.items() if rows is f)
                visited.append(name)
                return np.full(len(rows),.5)
            def fit_risk(train,early,late,p1,p2,horizon):
                self.assertIs(train,blocks["A1"]);self.assertIs(early,blocks["D1"]);self.assertIs(late,blocks["D2"])
                risk_inputs.append((tuple(float(x).hex() for x in p1),tuple(float(x).hex() for x in p2)))
                return {"fixed":True},{}
            with patch.object(engine,"fit_unified",side_effect=fit_risk),patch.object(engine,"unified_score",return_value={"crps":.01}):
                result=engine.candidate_development(blocks,ref,pred)
            self.assertEqual(visited,["B","C","D1","D2","E1","E2"])
            return result,risk_inputs
        baseline,base_inputs=run(parts)
        self.assertNotEqual(baseline[0]["policy"],"reference")
        altered={n:f.copy() for n,f in parts.items()}
        for n in ("D2","E2","F"):
            altered[n]["target"]=1-altered[n].target
            altered[n]["future_return"]=-altered[n].future_return
        changed,changed_inputs=run(altered)
        self.assertEqual(baseline[0],changed[0])
        self.assertEqual(base_inputs,changed_inputs)
        # Gate label intervention is allowed to affect only the later policy;
        # the fixed B inputs, A1 training rows and earlier reference remain.
        inverted={n:f.copy() for n,f in parts.items()}
        inverted["C"]["target"]=1-inverted["C"].target
        rejected,_=run(inverted)
        self.assertEqual(rejected[0]["policy"],"reference")

    def test_explicit_candidate_end_to_end_and_saved_replay(self):
        days=sessions("2016-01-01","2023-01-01")[:1500]
        rng=np.random.default_rng(812)
        prices=pd.concat([pd.DataFrame({"symbol":s,"date":days,
            "close":100*np.exp(np.cumsum(rng.normal(.0003,.012,len(days)))),
            "volume":rng.integers(10000,100000,len(days))}) for s in ("DEMO_X","DEMO_Y","DEMO_Z")],ignore_index=True)
        with tempfile.TemporaryDirectory() as td:
            report=run_prediction(prices,horizon=3,registry=td,
                holdout_start=days[-255].date().isoformat(),model_family="2.0-cognitive")
            mid=report["model_id"]
            self.assertEqual(report["model_family"],"2.0-cognitive")
            self.assertFalse(report["evidence"]["passed"])
            b=load(td,mid)
            self.assertEqual(b["model_family"],"2.0-cognitive")
            self.assertFalse(b["historical_evidence"])
            self.assertEqual(b["candidate_chronology"]["stages"]["F"]["dates"],252)
            def hashes():return {str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in Path(td).rglob("*") if p.is_file()}
            before=hashes()
            replay=engine.predict_saved(b,prices,as_of=days[-1].date().isoformat())
            self.assertEqual(replay["model_family"],"2.0-cognitive")
            self.assertEqual({x["symbol"]:float(x["p_up"]).hex() for x in report["forecasts"]},
                             {x["symbol"]:float(x["p_up"]).hex() for x in replay["forecasts"]})
            self.assertEqual(before,hashes())

    def test_wrong_horizon_fails_before_training(self):
        with self.assertRaisesRegex(ValueError,"three-session"):
            run_prediction(None,horizon=7,model_family="2.0-cognitive")
