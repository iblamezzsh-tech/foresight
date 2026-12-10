"""Bounded evidence synthesis across financial domains, not AGI.

No free-form claims, causal inference or external language model. The
report is a deterministic reasoning graph over available forecast facts.
"""
import math

def analyze(row):
    p=float(row["p_up"])
    if not math.isfinite(p) or not 0<=p<=1:raise ValueError("Invalid primary probability")
    facts=[{"domain":"market","source":"primary","value":p}]
    domains={"factor":"cross_asset","event":"events","earnings":"financial",
             "filing":"financial","transfer":"market","headline":"news","deep":"deep_learning"}
    missing=[]; values=[]
    for name,domain in domains.items():
        entry=row.get("research_experts",{}).get(name,{})
        value=entry.get("p_up")
        if entry.get("status")!="shadow_prediction" or value is None:
            missing.append(name);continue
        value=float(value)
        if not math.isfinite(value) or not 0<=value<=1:raise ValueError("Invalid shadow probability")
        facts.append({"domain":domain,"source":name,"value":value})
        values.append(value)
    if "bandit_shadow" in row:
        value=float(row["bandit_shadow"]["p_up"])
        if not math.isfinite(value) or not 0<=value<=1:raise ValueError("Invalid bandit probability")
        facts.append({"domain":"experience","source":"bandit","value":value})
    # Compare opinions, not independent observations; correlated experts
    # cannot be treated as independent evidence or votes of confidence.
    interval=row.get("return_interval90")
    spread=max([p]+values)-min([p]+values)
    flags=list(row.get("abstention_reasons",[]))
    if spread>.2:flags.append("cross_domain_disagreement")
    if missing:flags.append("missing_research_domains")
    return {"type":"domain_reasoning_not_agi","facts":facts,"missing_experts":missing,
        "scenarios":[{"name":"positive_return","probability":p},
                     {"name":"nonpositive_return","probability":1-p}],
        "empirical_return_interval90":interval,"expert_spread":spread,
        "limitations":sorted(set(flags+["no_causal_or_independent_evidence_claim","research_only"])),
        "conclusion":"research_only"}

def attach(report):
    for row in report["forecasts"]:row["reasoning"]=analyze(row)
    return report
