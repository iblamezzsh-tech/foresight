"""Canonical forecast routing contract. No model artifacts are modified."""
import contextlib
import io
import json
import sys
import unittest
from argparse import Namespace
from unittest.mock import patch
from foresight import __main__ as cli

class ReferenceRoutingTests(unittest.TestCase):
    def call(self,*args):
        out=io.StringIO()
        with patch.object(sys,"argv",["foresight","forecast","--prices","fixture.csv",*args]),contextlib.redirect_stdout(out):
            cli.main()
        return json.loads(out.getvalue())

    def test_default_uses_only_designated_original_runtime(self):
        expected={"model_id":"b2a08f6413ca3637d657a4b3","forecasts":[{"p_up":.625}]}
        with patch.object(cli,"_frozen_forecast",return_value=expected) as route,patch.object(cli,"load") as load,patch.object(cli,"predict_saved") as pred:
            report=self.call()
            self.assertEqual(report["forecasts"][0]["p_up"].hex(),float(.625).hex())
            self.assertEqual(route.call_args.args[0].model_family,"reference")
            load.assert_not_called();pred.assert_not_called()

    def test_non_designated_default_model_rejected_before_runtime(self):
        args=Namespace(model_id="a"*24,observed_before=None,pit_config=None,research_dir=None)
        with self.assertRaisesRegex(ValueError,"designated frozen model ID"):
            cli._frozen_forecast(args)

    def test_missing_original_runtime_fails_without_fallback(self):
        args=Namespace(model_id=None,observed_before=None,pit_config=None,research_dir=None,reference_python=None,reference_source=None)
        with patch.dict("os.environ",{},clear=True):
            with self.assertRaisesRegex(ValueError,"requires --reference-python"):
                cli._frozen_forecast(args)

    def test_reference_does_not_silently_ignore_unsupported_inputs(self):
        for flag in ("observed_before","pit_config","research_dir"):
            args=Namespace(model_id=None,observed_before=None,pit_config=None,research_dir=None)
            setattr(args,flag,"fixture")
            with self.subTest(flag=flag),self.assertRaisesRegex(ValueError,"refusing to ignore"):
                cli._frozen_forecast(args)

    def test_candidate_and_legacy_explicit_id_required(self):
        for name in ("2.0-cognitive","legacy-replay"):
            with self.subTest(name=name),patch.object(cli,"load") as load,contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit):self.call("--model-family",name)
                load.assert_not_called()

    def test_candidate_requires_family_not_legacy_cognitive_state(self):
        with patch.object(cli,"load",return_value={"cognitive_core":{}}),patch.object(cli,"predict_saved") as predict,contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):self.call("--model-family","2.0-cognitive","--model-id","a"*24)
            predict.assert_not_called()

    def test_explicit_candidate_and_legacy_route_without_probability_change(self):
        for name,bundle in (("2.0-cognitive",{"model_family":"2.0-cognitive","cognitive_core":{}}),("legacy-replay",{})):
            expected={"forecasts":[{"p_up":.6875}]}
            with self.subTest(name=name),patch.object(cli,"load",return_value=bundle),patch.object(cli,"read_prices"),patch.object(cli,"read_events"),patch.object(cli,"predict_saved",return_value=expected.copy()) as predict,patch("foresight.review_state.apply",side_effect=lambda report,*a:report),patch.object(cli,"_frozen_forecast") as frozen:
                actual=self.call("--model-family",name,"--model-id","a"*24)
                self.assertEqual(actual["forecasts"][0]["p_up"].hex(),float(.6875).hex())
                predict.assert_called_once();frozen.assert_not_called()
