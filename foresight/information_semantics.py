"""Conservative financial claim parsing and evidence-level impact hypotheses.

Rules are auditable and intentionally abstain on ambiguity. They are not
a pretrained language model, verified causal inference, or price forecasts.
"""
from __future__ import annotations
from collections import defaultdict
import re
import unicodedata

METRIC_PATTERNS={
    "eps":r"eps|earnings per share",
    "revenue":r"revenues?|sales|top line",
    "net_income":r"net income|net profit|net loss",
    "guidance":r"guidance|outlook|forecast",
    "operating_margin":r"operating margins?|gross margins?",
    "free_cash_flow":r"free cash flow|fcf",
    "costs":r"costs?|expenses?",
    "debt":r"debt|borrowings?",
    "policy_rate":r"interest rates?|policy rates?|benchmark rates?",
    "inflation":r"inflation|cpi",
    "payrolls":r"payrolls?|employment",
}
UP=r"\b(?:rose|rise[sd]?|risen|increas(?:e[sd]?|ing)|grew|grown|growth|up|jump(?:ed|s)?|surge[sd]?|rais(?:e[sd]?|ing)|hike[sd]?)\b"
DOWN=r"\b(?:fell|fall[sn]?|falling|declin(?:e[sd]?|ing)|decreas(?:e[sd]?|ing)|down|drop(?:ped|s)?|cut[st]?|lower(?:ed|s)?|shrank|shrink(?:s|ing)?)\b"
BEAT=r"\b(?:beat[sn]?|exceed(?:ed|s)?|above|ahead of|surpass(?:ed|es)?)\b"
MISS=r"\b(?:miss(?:ed|es)?|below|short of|trail(?:ed|s)?)\b"
NEGATED=r"\b(?:no|not|never|neither|without|cannot|den(?:y|ies|ied)|fail(?:s|ed)? to)\b|n['’]t\b"
UNCERTAIN=r"\b(?:may|might|could|would|rumou?r(?:ed|s)?|reportedly|allegedly|unconfirmed|possible|potential|consider(?:s|ed|ing)?|if)\b"
FORECAST=r"\b(?:expect(?:s|ed|ing)?|project(?:s|ed|ing)?|forecast(?:s|ed)?|guidance|outlook|anticipat(?:e[sd]?|ing))\b"
REFERENCE=r"\b(?:estimates?|consensus|expectations?|forecast(?:s)?)\b"
NUM=re.compile(r"(?<![\w.])([+-]?\d+(?:,\d{3})*(?:\.\d+)?)\s*(%|percent(?:age)?(?: points?)?|basis points?|bps)\b|(?<![\w.])([+-]?\d+(?:,\d{3})*(?:\.\d+)?)\s*(%)",re.I)
SPLIT=re.compile(r"(?<!\d)[.!?](?!\d)|[;\n]|[.!?]\s+(?=[A-Z])|\b(?:but|whereas|however|although)\b",re.I)
CLAIM_COLUMNS=("claim_count","claim_reported_share","claim_forecast_share","claim_uncertain_share",
               "claim_negated_share","claim_ambiguous_share","claim_conflict_count",
               "claim_surprise_positive_share","claim_surprise_negative_share",
               "impact_cashflow_positive","impact_cashflow_negative","impact_cost_positive",
               "impact_cost_negative","impact_discount_positive","impact_discount_negative",
               "impact_hypothesis_count","semantic_copy_count")
def canon(text):
    return " ".join(re.findall(r"\w+(?:[.,]\d+)?|[%+-]",unicodedata.normalize("NFKC",text).casefold()))

def direction(clause):
    up=bool(re.search(UP,clause));down=bool(re.search(DOWN,clause))
    return "up" if up and not down else "down" if down and not up else "ambiguous" if up or down else None

def extract(text):
    """Return metric-specific claims, never assign numeric values to ambiguous clauses."""
    claims=[]
    for raw in SPLIT.split(text[:20000]):
        clause=raw.strip()
        if not clause:continue
        lower=clause.casefold().replace("’","'")
        matches=[k for k,p in METRIC_PATTERNS.items() if re.search(r"\b(?:"+p+r")\b",lower)]
        if not matches:continue
        negated=bool(re.search(NEGATED,lower))
        uncertain=bool(re.search(UNCERTAIN,lower))
        forecast=bool(re.search(FORECAST,lower))
        # "beats expectations" is an observed surprise, not a forward forecast.
        ref=bool(re.search(REFERENCE,lower))
        beat=bool(re.search(BEAT,lower)) and ref
        miss=bool(re.search(MISS,lower)) and ref
        move=direction(lower)
        surprise="positive" if beat and not miss else "negative" if miss and not beat else "ambiguous" if beat or miss else None
        if surprise is not None and "guidance" not in matches and not re.search(r"\b(?:expects?|projects?|anticipates?)\b",lower):
            forecast=False
        status="negated" if negated else "uncertain" if uncertain else "forecast" if forecast else "reported"
        nums=list(NUM.finditer(lower))
        value=unit=None
        if len(matches)==1 and len(nums)==1 and not re.search(r"\b(?:from|to|between|versus|vs\.?)\b",lower):
            m=nums[0]
            value=float((m.group(1) or m.group(3)).replace(",",""))
            u=m.group(2) or m.group(4)
            unit="bps" if u.startswith(("basis","bps")) else "percentage_points" if "point" in u else "percent"
        ambiguous=len(matches)>1 or move=="ambiguous" or surprise=="ambiguous"
        for metric in matches:
            claims.append({"metric":metric,"status":status,"direction":None if ambiguous or negated or uncertain else move,
                           "surprise":None if ambiguous or negated or uncertain else surprise,
                           "value":value if not ambiguous and not negated and not uncertain else None,
                           "unit":unit if not ambiguous and not negated and not uncertain else None,
                           "ambiguous":ambiguous,"text":clause})
    return claims

def impact(claim):
    """Mechanism/sign hypothesis for economic inputs, not stock-price direction."""
    if claim["status"] not in ("reported","forecast") or claim["ambiguous"]:
        return None
    metric=claim["metric"]
    move=claim["direction"]
    surprise=claim["surprise"]
    if move is None and surprise in ("positive","negative"):
        move="up" if surprise=="positive" else "down"
    if move not in ("up","down"):return None
    if metric in ("revenue","eps","net_income","guidance","operating_margin","free_cash_flow"):
        channel="cashflow"; sign="positive" if move=="up" else "negative"
    elif metric in ("costs","debt"):
        channel="cost"; sign="negative" if move=="up" else "positive"
    elif metric=="policy_rate":
        channel="discount"; sign="negative" if move=="up" else "positive"
    else:return None
    return {"channel":channel,"sign":sign,"status":"unvalidated_hypothesis",
            "assumption":"all_else_equal","metric":metric}

def summarize(rows):
    """Per-event claims, exact copy suppression across events, explicit ambiguity."""
    by_event=defaultdict(list)
    seen=set();copies=0
    for r in sorted(rows,key=lambda r:(r["observed"],r["source"],r["id"])):
        key=(r["symbol"],canon(r["text"]))
        if key in seen:
            copies+=1
            continue
        seen.add(key)
        by_event[r["event_id"]].append(r)
    claims=[];hypotheses=[];conflicts=0
    for event,docs in sorted(by_event.items()):
        event_claims=[]
        for r in docs:
            for claim in extract(r["text"]):
                event_claims.append({**claim,"event_id":event,"document_id":r["id"],"source":r["source"]})
        signs=defaultdict(set)
        for claim in event_claims:
            if claim["status"] in ("reported","forecast") and not claim["ambiguous"]:
                if claim["direction"]:signs[(claim["metric"],claim["status"],"direction")].add(claim["direction"])
                if claim["surprise"]:signs[(claim["metric"],claim["status"],"surprise")].add(claim["surprise"])
        conflicting={k[:2] for k,v in signs.items() if len(v)>1}
        conflicts+=len(conflicting)
        for claim in event_claims:
            claim["conflicting"]=(claim["metric"],claim["status"]) in conflicting
            claims.append(claim)
            h=impact(claim) if not claim["conflicting"] else None
            if h:
                hypotheses.append({**h,"event_id":event,"document_id":claim["document_id"]})
    n=max(1,len(claims))
    f={k:0. for k in CLAIM_COLUMNS}
    f.update(claim_count=len(claims),claim_conflict_count=conflicts,semantic_copy_count=copies)
    for s in ("reported","forecast","uncertain","negated"):
        f["claim_"+s+"_share"]=sum(c["status"]==s for c in claims)/n
    f["claim_ambiguous_share"]=sum(c["ambiguous"] for c in claims)/n
    for s in ("positive","negative"):
        f["claim_surprise_"+s+"_share"]=sum(c["surprise"]==s and not c["conflicting"] for c in claims)/n
    # Count each event/channel/sign once, not syndicated reports.
    unique={(h["event_id"],h["channel"],h["sign"]) for h in hypotheses}
    for _,channel,sign in unique:f["impact_"+channel+"_"+sign]+=1
    f["impact_hypothesis_count"]=len(unique)
    return {"features":f,"claims":claims,"impact_hypotheses":hypotheses}
