"""Single contract for research experts and recorded policy arms."""
import math

DOMAINS={"factor":"cross_asset","event":"events","earnings":"financial",
         "filing":"financial","transfer":"market","headline":"news",
         "deep":"deep_learning","information_v2":"information","neural_world":"world_model"}
NAMES=tuple(DOMAINS)
CORE_RESEARCH=tuple(n for n in NAMES if n!="information_v2")

def shadow_value(row,name):
    entry=row.get("research_experts",{}).get(name,{})
    if entry.get("status")!="shadow_prediction":
        return None
    p=entry.get("p_up")
    if p is None or not math.isfinite(float(p)) or not 0<=float(p)<=1 or entry.get("weight",0.)!=0:
        raise ValueError("Invalid shadow expert probability")
    return float(p)

def arm_value(row,name):
    if name in NAMES:
        return shadow_value(row,name)
    return row.get("expert_probabilities",{}).get(name)
