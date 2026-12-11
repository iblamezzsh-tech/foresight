"""Common receipt-clocked feedback and recoverable research lifecycle."""
import io
import json
import math
import pandas as pd
from .expert_catalog import NAMES, shadow_value

def contributions(row):
    d=row.get("cognitive_core")
    ref=float(d["reference_p"] if d else row["p_up"])
    weights=d["effective_weights"] if d else {"reference":1.}
    parts=[]
    for name in ("reference",*NAMES):
        p=ref if name=="reference" else shadow_value(row,name)
        w=float(weights.get(name,0.))
        if not math.isfinite(w) or w<0 or (w>0 and p is None):raise ValueError("Invalid contribution")
        parts.append({"expert":name,"available":p is not None,"p_up":p,"primary_weight":w,
                      "weighted_probability":w*p if p is not None else 0.})
    if set(weights)-{"reference",*NAMES} or not math.isclose(sum(x["primary_weight"] for x in parts),1.,abs_tol=1e-9):
        raise ValueError("Invalid contribution weights")
    if not math.isclose(sum(x["weighted_probability"] for x in parts),row["p_up"],abs_tol=2e-6):
        raise ValueError("Contribution probability mismatch")
    return parts

def annotate(report):
    from .cognitive_core import ELIGIBLE
    for row in report["forecasts"]:
        parts=contributions(row)
        row["expert_contributions"]=parts
        # Keep the ledger-validated contribution_v1 payload byte-compatible.
        # Role eligibility is scoped to this report model, not the frozen V0.9 claim.
        if report.get("model_id") is not None:
            cognitive=row.get("cognitive_core") is not None
            row["contribution_roles"]={"model_id":report["model_id"],"arms":{
                part["expert"]:{
                    "role":"reference" if part["expert"]=="reference" else (
                        "cognitive_input" if cognitive and part["expert"] in ELIGIBLE else "diagnostic_shadow"),
                    "effective_weight":part["primary_weight"]} for part in parts}}
    return report

def attach_feedback(path,report,bundle,cutoff):
    from .bandit import attach as bandit
    from .adaptive_fusion import attach as fusion
    from .reasoning import attach as reasoning
    t=pd.Timestamp(cutoff)
    if t.tzinfo is None or t>pd.Timestamp.now(tz="UTC") or t!=pd.Timestamp(report["observation_cutoff"]):
        raise ValueError("Invalid feedback cutoff")
    if bundle["horizon"]==3:
        bandit(path,report,bundle,t)
        fusion(path,report,bundle,t)
    report["learning_lifecycle"]={"feedback_cutoff":t.isoformat(),"primary":"frozen_cognitive_policy",
       "bandit":"shadow_only","adaptive_fusion":"shadow_only","refit":"bounded_research_only",
       "promotion":"manual_prospective_review","historical_replay":"not_receipt_certified"}
    return annotate(reasoning(report))

def request(report,dataset,snapshot,cutoff):
    t=pd.Timestamp(cutoff)
    if t!=pd.Timestamp(report["observation_cutoff"]):raise ValueError("Different snapshot cutoff")
    report["lifecycle_request"]={"dataset":dataset,"snapshot":snapshot,"cutoff":t.isoformat()}

def resume(config,bundle,origin):
    from .ledger import connect
    from .data_intelligence import Warehouse
    from .core import read_prices
    from .continual_research import autonomous_audit
    db=connect(config["ledger"])
    try:
        r=db.execute("SELECT details FROM policy_decisions WHERE model_id=? AND origin=? AND policy=?",
                     (bundle["model_id"],origin,"lifecycle_research_v1")).fetchone()
    finally:db.close()
    if r is None:return {"status":"no_research_checkpoint"}
    if not config.get("continual_research"):return {"status":"research_disabled"}
    job=json.loads(r[0])
    info,raw=Warehouse(config["warehouse"]).snapshot(job["dataset"],job["cutoff"])
    if info["id"]!=job["snapshot"]:raise ValueError("Checkpoint snapshot mismatch")
    return autonomous_audit(read_prices(io.BytesIO(raw)),config["ledger"],bundle["model_id"],origin,
         job["cutoff"],config["continual_research"]["output_dir"])

def recover_pending(config,bundle,limit=2):
    """Recover older checkpoints without reissuing any forecast."""
    if not config.get("continual_research"):return []
    from .ledger import connect
    db=connect(config["ledger"])
    try:
        rows=db.execute("""SELECT p.origin FROM policy_decisions p WHERE p.model_id=? AND p.policy='lifecycle_research_v1'
          AND NOT EXISTS(SELECT 1 FROM policy_decisions q WHERE q.model_id=p.model_id AND q.origin=p.origin AND q.policy='lifecycle_research_done_v1')
          ORDER BY p.origin LIMIT ?""",(bundle["model_id"],limit)).fetchall()
    finally:db.close()
    result=[]
    for (origin,) in rows:
        try:
            r=resume(config,bundle,origin)
            if r["status"] in {"research_completed","already_researched","monitor","collect_experience","insufficient_research_history"}:
                db=connect(config["ledger"])
                try:
                    with db:db.execute("INSERT OR IGNORE INTO policy_decisions VALUES(?,?,?,?,?)",
                        (bundle["model_id"],origin,"lifecycle_research_done_v1",r["status"],json.dumps(r,sort_keys=True,allow_nan=False)))
                finally:db.close()
            result.append({"origin":origin,**r})
        except Exception as exc:
            result.append({"origin":origin,"status":"research_failed_after_record","error_type":type(exc).__name__})
    return result
