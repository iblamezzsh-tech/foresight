"""Bounded evidence synthesis across financial domains, not AGI.

No free-form claims, causal inference or external language model. The
report is a deterministic reasoning graph over available forecast facts.
"""
import math

def analyze(row):
    p=float(row["p_up"])
    if not math.isfinite(p) or not 0<=p<=1:raise ValueError("Invalid primary probability")
    facts=[{"domain":"market","source":"primary","value":p}]
    if "cognitive_core" in row:
        facts.append({"domain":"market","source":"reference_core","value":row["cognitive_core"]["reference_p"]})
    from .expert_catalog import DOMAINS as domains, shadow_value
    missing=[]; values=[]
    for name,domain in domains.items():
        value=shadow_value(row,name)
        if value is None:
            missing.append(name);continue
        value=float(value)
        if not math.isfinite(value) or not 0<=value<=1:raise ValueError("Invalid shadow probability")
        facts.append({"domain":domain,"source":name,"value":value})
        values.append(value)
    if "bandit_shadow" in row:
        value=float(row["bandit_shadow"]["p_up"])
        if not math.isfinite(value) or not 0<=value<=1:raise ValueError("Invalid bandit probability")
        facts.append({"domain":"experience","source":"bandit","value":value})
    if "adaptive_fusion" in row:
        fusion=row["adaptive_fusion"]
        value=float(fusion["p_up"])
        if not math.isfinite(value) or not 0<=value<=1:raise ValueError("Invalid fusion probability")
        facts.append({"domain":"experience","source":"adaptive_fusion","value":value})
    # Compare opinions, not independent observations; correlated experts
    # cannot be treated as independent evidence or votes of confidence.
    interval=row.get("return_interval90")
    spread=max([p]+values)-min([p]+values)
    flags=list(row.get("abstention_reasons",[]))
    if spread>.2:flags.append("cross_domain_disagreement")
    if missing:flags.append("missing_research_domains")
    domain_views={}
    for fact in facts:
        domain_views.setdefault(fact["domain"],[]).append(fact["value"])
    summary={d:{"opinions":len(v),"min_probability":min(v),"max_probability":max(v),
                "direction":"positive" if min(v)>.55 else "nonpositive" if max(v)<.45 else "mixed_or_neutral"} for d,v in domain_views.items()}
    return {"domain_views":summary,"type":"domain_reasoning_not_agi","facts":facts,"missing_experts":missing,
        "scenarios":[{"name":"positive_return","probability":p},
                     {"name":"nonpositive_return","probability":1-p}],
        "empirical_return_interval90":interval,"expert_spread":spread,
        "limitations":sorted(set(flags+["no_causal_or_independent_evidence_claim","research_only"])),
        "conclusion":"research_only"}

def attach(report):
    studies=report.get("scenario_research",{})
    for row in report["forecasts"]:
        row["reasoning"]=analyze(row)
        row["reasoning"]["scenario_evidence"]={"scope":"market_panel_not_symbol_specific","identification":studies.get("identification","not_established"),"studies":studies.get("studies",{})}
        if "cognitive_core" in row:row["reasoning"]["active_cognition"]=row["cognitive_core"]
        if "signal_discovery" in row:row["reasoning"]["signal_discovery"]=row["signal_discovery"]
        row["reasoning"]["experience_policy"]=report.get("adaptive_fusion",{}).get("status","no_prospective_ledger")
        if "neural_world_scenarios" in row:
            sc=row["neural_world_scenarios"]
            row["reasoning"]["world_simulation"]={"source":"neural_world","scope":"joint_empirical_residual_scenarios","scenarios":sc}
            if sc.get("out_of_distribution"):
                row["reasoning"]["limitations"]=sorted(set(row["reasoning"]["limitations"]+["neural_world_outside_memory_support"]))
        # Bounded research priorities; recommendations only, no external action.
        tasks=[]
        if row["reasoning"]["missing_experts"]:tasks.append({"priority":1,"action":"inspect_missing_expert_inputs","experts":row["reasoning"]["missing_experts"]})
        if row["reasoning"]["expert_spread"]>.2:tasks.append({"priority":2,"action":"compare_matched_expert_errors"})
        if row["reasoning"]["experience_policy"]!="shadow_validation_passed":tasks.append({"priority":3,"action":"collect_and_settle_more_prospective_cohorts"})
        if any(s.get("status")!="adjusted_association_only" or s.get("negative_control",{}).get("warning") for s in studies.get("studies",{}).values()):
            tasks.append({"priority":4,"action":"inspect_scenario_overlap_and_controls"})
        row["reasoning"]["research_priorities"]=tasks
    return report
