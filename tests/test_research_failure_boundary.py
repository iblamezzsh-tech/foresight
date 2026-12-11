"""Synthetic fixed-reference replay only; no authentic V0.9 golden."""
from contextlib import ExitStack
import copy
import unittest
from unittest.mock import patch
import numpy as np
import pandas as pd
from foresight import research_hub as hub, cognitive_core as cognition
from foresight.engine import predict_saved
from foresight.prediction import VERSION

DAY=pd.Timestamp("2024-07-03")

def fixture(active=False):
    keys=pd.DataFrame({"symbol":["X"],"date":[DAY]})
    prices=keys.assign(close=100.,volume=1000.)
    data=prices.assign(ret60=.125,vol20=.02,regime="normal")
    state={"schema":hub.SCHEMA,"models":{"event":{},"deep":{}},
           "status":{"event":{"status":"trained_shadow"},"deep":{"status":"trained_shadow"}}}
    bundle={"model_id":"synthetic-reference-fixture","version":VERSION,"horizon":3,
            "context_universe":[],"features":["ret60","vol20"],"calibrated_until":"2024-06-28",
            "research_shadow":state,"profile":{},"baseline_state":{},
            "unified":{"mode":"static","multiplier":1.,"negative":[-.02]*64,"positive":[.03]*64},
            "online_policy":"static","stack_weights":{"neutral":1.},
            "financial_features":False,"historical_evidence":False,"distribution_evidence":False,
            "synthetic":True}
    if active:
        weights=[.5]+[0.]*len(cognition.ELIGIBLE)
        weights[1+cognition.ELIGIBLE.index("deep")]=.5
        bundle["cognitive_core"]={"schema":cognition.SCHEMA,"arms":["reference",*cognition.ELIGIBLE],
            "policy":"global","reason":"fixture","weights":{"global":weights,"regimes":{}},
            "validation":{"global":{"passed":True}}}
    return keys,prices,data,bundle

def saved_forecast(event_error=None,deep_error=None,active=False,missing_deep=False):
    keys,prices,data,bundle=fixture(active)
    frames={"event":keys,"deep":keys}
    if missing_deep:frames.pop("deep")
    before=copy.deepcopy(bundle)
    with ExitStack() as stack:
        mocks={
            "foresight.engine.latest_completed":DAY,
            "foresight.engine.panel":(data,bundle["features"]),
            "foresight.engine.forecast_replay":(np.array([.625]),np.array([0.]),None,None),
            "foresight.engine.drift_report":{},
            "foresight.engine.baseline_predictions":{},
            "foresight.intelligence.expert_predictions":({},None),
            "foresight.engine.support":{"outlier_fraction":0.,"unexpected_missing":[]},
            "foresight.engine.sensitivity":{},
            "foresight.engine.grouped_sensitivity":{},
            "foresight.causal_research.study":{},
            "foresight.research_hub.inputs":({},{}),
            "foresight.research_hub.panels":(frames,{},None),
        }
        for name,value in mocks.items():
            stack.enter_context(patch(name,return_value=value))
        stack.enter_context(patch("socket.socket.connect",side_effect=AssertionError("Unexpected network")))
        stack.enter_context(patch("foresight.research_hub.event.predict",
            return_value={"joint":np.array([.25])},side_effect=event_error))
        stack.enter_context(patch("foresight.research_hub.predict_deep",
            return_value=np.array([.75]),side_effect=deep_error))
        report=predict_saved(bundle,prices,as_of="2024-07-03")
    if bundle!=before:raise AssertionError("Frozen synthetic bundle mutated")
    return report

class ResearchFailureBoundaryTests(unittest.TestCase):
    def test_optional_expert_exception_does_not_abort_reference(self):
        before=saved_forecast()
        with self.assertLogs("foresight.research_hub",level="WARNING") as log:
            after=saved_forecast(event_error=RuntimeError("private fixture error"))
        a,b=before["forecasts"][0],after["forecasts"][0]
        self.assertEqual(a["p_up"].hex(),float(.625).hex())
        self.assertEqual(b["p_up"].hex(),a["p_up"].hex())
        for key in ("p_not_up","expected_return","median_return","return_interval90",
                    "p_loss_3pct","p_gain_3pct"):
            self.assertEqual(a[key],b[key])
        self.assertEqual(a["research_experts"]["deep"],b["research_experts"]["deep"])
        entry=b["research_experts"]["event"]
        self.assertEqual(entry["status"],"unavailable")
        self.assertIsNone(entry["p_up"])
        self.assertEqual(entry["weight"],0.)
        self.assertEqual(entry["reason"],"optional_expert_failure")
        self.assertEqual(entry["error_type"],"RuntimeError")
        self.assertEqual(after["research_expert_failures"]["event"]["error_type"],"RuntimeError")
        self.assertNotIn("research_expert_failures",before)
        self.assertNotIn("private fixture error",str(after)+str(log.output))
        self.assertIn("RuntimeError",str(log.output))

    def test_optional_typed_exceptions_and_invalid_probabilities(self):
        keys,prices,_,bundle=fixture()
        state=bundle["research_shadow"]
        before=copy.deepcopy(state)
        cases=[(RuntimeError("secret"),None,"RuntimeError"),(OSError("secret"),None,"OSError"),
               (ValueError("secret"),None,"ValueError"),(FloatingPointError("secret"),None,"FloatingPointError"),
               (None,np.array([np.nan]),"ValueError"),(None,np.array([1.01]),"ValueError")]
        for exc,p,kind in cases:
            with self.subTest(kind=kind,p=p),patch("foresight.research_hub.panels",
                return_value=({"event":keys,"deep":keys},{},None)),patch(
                "foresight.research_hub.event.predict",return_value={"joint":p},side_effect=exc),patch(
                "foresight.research_hub.predict_deep",return_value=np.array([.75])),self.assertLogs(
                "foresight.research_hub",level="WARNING") as log:
                failures={}
                pred=hub.predict(state,prices,keys,{},failures=failures)
                self.assertNotIn("event",pred)
                self.assertEqual(float(pred["deep"].p.iloc[0]).hex(),float(.75).hex())
                self.assertEqual(failures["event"]["error_type"],kind)
                self.assertNotIn("secret",str(failures)+str(log.output))
        self.assertEqual(state,before)

    def test_required_shared_inputs_and_keys_fail_closed(self):
        keys,prices,_,bundle=fixture()
        state=bundle["research_shadow"]
        with patch("foresight.research_hub.panels",side_effect=RuntimeError("shared input")):
            with self.assertRaisesRegex(RuntimeError,"shared input"):
                hub.predict(state,prices,keys,{})
        with self.assertRaisesRegex(ValueError,"Duplicate research prediction keys"):
            hub.predict(state,prices,pd.concat([keys,keys]),{})
        with self.assertRaisesRegex(ValueError,"Unsupported research schema"):
            hub.predict(dict(state,schema=-1),prices,keys,{})
        with patch("foresight.engine.latest_completed",return_value=DAY),patch(
                "foresight.research_hub.predict") as predict:
            with self.assertRaisesRegex(ValueError,"Context universe differs"):
                predict_saved(dict(bundle,context_universe=["CTX:QQQ"]),prices,as_of="2024-07-03")
            predict.assert_not_called()

    def test_programming_errors_not_swallowed(self):
        keys,prices,_,bundle=fixture()
        for error in (KeyError("missing model field"),TypeError("bad call")):
            with self.subTest(error=type(error).__name__),patch("foresight.research_hub.panels",
                    return_value=({"event":keys},{},None)),patch("foresight.research_hub.event.predict",side_effect=error):
                with self.assertRaises(type(error)):
                    hub.predict(bundle["research_shadow"],prices,keys,{})

    def test_optional_candidate_arm_failure_transfers_only_its_mass(self):
        normal=saved_forecast(active=True)["forecasts"][0]
        missing=saved_forecast(active=True,missing_deep=True)["forecasts"][0]
        with self.assertLogs("foresight.research_hub",level="WARNING"):
            failed=saved_forecast(active=True,deep_error=RuntimeError("fixture"))["forecasts"][0]
        self.assertEqual(normal["p_up"].hex(),float(.6875).hex())
        self.assertEqual(failed["p_up"].hex(),missing["p_up"].hex())
        self.assertEqual(failed["p_up"].hex(),float(.625).hex())
        self.assertEqual(failed["cognitive_core"]["reference_p"].hex(),normal["cognitive_core"]["reference_p"].hex())
        self.assertEqual(failed["cognitive_core"]["effective_weights"],{"reference":1.})
        self.assertEqual(failed["research_experts"]["event"],normal["research_experts"]["event"])
        self.assertEqual(failed["research_experts"]["deep"]["error_type"],"RuntimeError")

    def test_specialized_expert_outputs_use_same_boundary(self):
        keys,prices,_,_=fixture()
        state={"schema":hub.SCHEMA,"models":{"headline":{},"neural_world":{},"information_v2":{}},
               "status":{}}
        with patch("foresight.research_hub.panels",return_value=({"neural_world":keys},{},None)),patch(
                "foresight.research_hub.headline_predictions",return_value=keys.assign(p=np.inf)),patch(
                "foresight.research_hub.neural_world.predict",return_value=keys.assign(p=-.1)),patch(
                "foresight.research_hub.information.panel",return_value=keys),patch(
                "foresight.research_hub.information.predict",side_effect=OSError("fixture")),self.assertLogs(
                "foresight.research_hub",level="WARNING"):
            failures={}
            self.assertEqual(hub.predict(state,prices,keys,{},failures=failures),{})
            self.assertEqual({n:x["error_type"] for n,x in failures.items()},
                             {"headline":"ValueError","neural_world":"ValueError","information_v2":"OSError"})
