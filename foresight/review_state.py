"""Expose reviewed research status without implying live approval."""
import json
from pathlib import Path
from .reasoning import attach

def apply(report,bundle,registry):
    state={"status":"prospective_validation_required","live_approval":False}
    path=Path(registry)/f"champion-{bundle['horizon']}.json"
    if path.is_file():
        review=json.loads(path.read_text())
        evidence=review.get("review",{})
        if (review.get("active")==bundle["model_id"] and evidence.get("passed") is True
                and evidence.get("baseline_review",{}).get("model_id")==bundle["model_id"]
                and evidence["baseline_review"].get("all_individual_gates_passed") is True
                and evidence.get("end","")<report["forecast_as_of"]
                and bundle.get("historical_evidence") and bundle.get("distribution_evidence")
                and not bundle.get("synthetic")):
            state={"status":"prospectively_reviewed_research_champion","live_approval":False,
                   "review_end":review["review_end"]}
    report["review_state"]=state
    for row in report["forecasts"]:
        if state["status"]=="prospectively_reviewed_research_champion":
            row["abstention_reasons"]=[r for r in row["abstention_reasons"] if r!="prospective_validation_required"]
            row["abstention_reasons"].append("research_only_no_live_approval")
        row["status"]="abstain"
    return attach(report)
