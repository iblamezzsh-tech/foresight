"""Offline paired-cohort retrospective engineering comparison, not confirmatory evidence."""
import hashlib
import json
import os
import socket
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

from foresight.core import read_prices
from foresight.prediction import run_prediction
from foresight.registry import load
from foresight.engine import predict_saved

p=Path(sys.argv[1])
expected="37dd1e6e3281e009a879d8c86052bcca121f5a24d61d4acb4b61865b78d6c9cc"
def digest(f):return hashlib.sha256(f.read_bytes()).hexdigest()
assert digest(p)==expected
prices=read_prices(p)
os.environ.pop("FORESIGHT_EXPERIMENT_DB",None)
results={}
with tempfile.TemporaryDirectory(prefix="foresight-candidate-audit-") as tmp,patch.object(socket.socket,"connect",side_effect=AssertionError("No network in research replay")):
    for name,extra in (("legacy",{}),("candidate",{"model_family":"2.0-cognitive"})):
        registry=Path(tmp)/name
        report=run_prediction(prices,horizon=3,registry=registry,holdout_start="2024-01-02",as_of="2026-11-30",**extra)
        model=load(registry,report["model_id"])
        before={str(f):digest(f) for f in registry.rglob("*") if f.is_file()}
        replay=predict_saved(model,prices,as_of="2026-11-30")
        def forecast_hex(r):return sorted((x["symbol"],x["as_of"],float(x["p_up"]).hex()) for x in r["forecasts"])
        assert forecast_hex(report)==forecast_hex(replay)
        assert before=={str(f):digest(f) for f in registry.rglob("*") if f.is_file()}
        core=report["cognitive_core"]
        research=report["research"]["experts"]
        results[name]={"model_id":report["model_id"],"rows":report["test_rows"],
            "keys":report["evaluation_keys_sha256"],"metrics":report["metrics"],
            "risk":report["distribution"]["model"],"evidence":report["evidence"]["passed"],
            "cognitive_policy":core["policy"],"cognitive_reason":core["reason"],
            "cognitive_validation":core["validation"],
            "internal_reference":core["holdout_reference"],
            "expert_coverage":{n:v.get("coverage",0.) for n,v in research.items()},
            "stages":report.get("candidate_chronology",{}).get("stages"),
            "saved_replay_exact":True,"registry_unchanged_after_replay":True}
        print("RETROSPECTIVE_MODEL "+json.dumps({"family":name,**results[name]},allow_nan=False),flush=True)
assert results["legacy"]["keys"]==results["candidate"]["keys"]
assert results["legacy"]["rows"]==results["candidate"]["rows"]==4368
assert digest(p)==expected
print("PAIRED_COMPARISON "+json.dumps({"scope":"consumed retrospective; price-only, not frozen V0.9 confirmatory comparison",
    "input_sha256":expected,"identical_evaluation_keys":True,
    "candidate_minus_legacy_date_brier":results["candidate"]["metrics"]["model"]["date_brier"]-results["legacy"]["metrics"]["model"]["date_brier"],
    "candidate_minus_legacy_date_log_loss":results["candidate"]["metrics"]["model"]["date_log_loss"]-results["legacy"]["metrics"]["model"]["date_log_loss"]},allow_nan=False),flush=True)
