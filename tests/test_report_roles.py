"""Report-only role metadata; no authentic V0.9 golden is claimed."""
import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from foresight.cognitive_core import ELIGIBLE, apply, SCHEMA
from foresight.expert_catalog import NAMES
from foresight.lifecycle import annotate, contributions
from foresight.ledger import record, connect


def report_fixture(policy=None, missing=False):
    keys=pd.DataFrame({"symbol":["X"],"date":pd.to_datetime(["2024-07-03"])})
    pred={"deep":keys.assign(p=.75)} if not missing else {}
    state=None
    if policy:
        weights=[1.]+[0.]*len(ELIGIBLE)
        if policy=="global":
            weights[0]=.5
            weights[1+ELIGIBLE.index("deep")]=.5
        state={"schema":SCHEMA,"arms":["reference",*ELIGIBLE],"policy":policy,
               "reason":"fixture","weights":{"global":weights,"regimes":{}},
               "validation":{"global":{"passed":True}}}
    p,details=apply(state,keys,[.625],pred)
    row={"symbol":"X","as_of":"2024-07-03","target_session":"2024-07-09",
         "reference_close":100.,"p_up":float(p[0]),"status":"abstain",
         "research_experts":{"event":{"p_up":.25,"status":"shadow_prediction","weight":0.},
             "deep":{"p_up":None if missing else .75,
                     "status":"unavailable" if missing else "shadow_prediction","weight":0.}}}
    if details[0] is not None:
        row["cognitive_core"]=details[0]
    mid="reference-fixture" if policy is None else "candidate-fixture"
    return {"model_id":mid,"forecast_as_of":"2024-07-03","forecasts":[row]}


class ReportRoleTests(unittest.TestCase):
    def test_report_roles_distinguish_raw_and_effective_weights(self):
        for policy,missing in ((None,False),("reference",False),("global",False),("global",True)):
            with self.subTest(policy=policy,missing=missing):
                report=report_fixture(policy,missing)
                row=report["forecasts"][0]
                old=copy.deepcopy(report)
                old["forecasts"][0]["expert_contributions"]=contributions(row)
                before_hex=row["p_up"].hex()
                annotate(report)
                roles=row["contribution_roles"]
                self.assertEqual(roles["model_id"],report["model_id"])
                arms=roles["arms"]
                self.assertEqual(set(arms),{"reference",*NAMES})
                self.assertEqual(arms["reference"]["role"],"reference")
                weights=row.get("cognitive_core",{}).get("effective_weights",{"reference":1.})
                for name,entry in arms.items():
                    expected="reference" if name=="reference" else (
                        "cognitive_input" if policy is not None and name in ELIGIBLE else "diagnostic_shadow")
                    self.assertEqual(entry["role"],expected)
                    self.assertEqual(entry["effective_weight"],weights.get(name,0.))
                    if expected=="diagnostic_shadow":
                        self.assertEqual(entry["effective_weight"],0.)
                self.assertEqual(arms["deep"]["effective_weight"],.5 if policy=="global" and not missing else 0.)
                self.assertEqual(sum(a["effective_weight"] for a in arms.values()),1.)
                self.assertTrue(all(x["weight"]==0. for x in row["research_experts"].values()))
                self.assertEqual(row["p_up"].hex(),before_hex)
                if policy is None or policy=="reference" or missing:
                    self.assertEqual(row["p_up"].hex(),float(.625).hex())
                else:
                    self.assertEqual(row["p_up"].hex(),float(.6875).hex())
                # Strip only the new namespace: every old JSON value is unchanged.
                result=copy.deepcopy(report)
                del result["forecasts"][0]["contribution_roles"]
                self.assertEqual(json.dumps(result,sort_keys=True,allow_nan=False),
                                 json.dumps(old,sort_keys=True,allow_nan=False))
                annotate(report)
                self.assertEqual(report["forecasts"][0]["contribution_roles"],roles)

    def test_report_roles_do_not_persist_or_rewrite_ledger(self):
        old=report_fixture()
        old["forecasts"][0]["expert_contributions"]=contributions(old["forecasts"][0])
        new=annotate(copy.deepcopy(old))
        bundle={"model_id":old["model_id"],"synthetic":False,"horizon":3,"holdout_end":"2024-06-01"}
        with tempfile.TemporaryDirectory() as td, patch(
                "foresight.ledger.latest_completed",return_value=pd.Timestamp("2024-07-03")), patch(
                "foresight.ledger.origin_window_open",return_value=True):
            path=Path(td)/"ledger.db"
            record(path,old,bundle)
            def rows():
                db=connect(path)
                try:
                    return (db.execute("SELECT * FROM forecasts ORDER BY model_id").fetchall(),
                            db.execute("SELECT * FROM policy_decisions ORDER BY policy").fetchall())
                finally:
                    db.close()
            before=rows()
            self.assertEqual(record(path,new,bundle)["inserted"],0)
            self.assertEqual(rows(),before)
            self.assertNotIn("contribution_roles",str(before))
            self.assertNotIn("effective_weight",str(before))
            self.assertNotIn('"role"',str(before))
            other=Path(td)/"new.db"
            record(other,new,bundle)
            db=connect(other)
            try:
                self.assertEqual(db.execute("SELECT * FROM policy_decisions ORDER BY policy").fetchall(),before[1])
            finally:
                db.close()

    def test_unscoped_legacy_report_does_not_invent_model_identity(self):
        report=report_fixture()
        del report["model_id"]
        annotate(report)
        self.assertNotIn("contribution_roles",report["forecasts"][0])
