"""Evidence audit with explicit provenance, claim agreement and source limits."""
from __future__ import annotations
from collections import defaultdict
import hashlib
import json
import math
import re
from urllib.parse import urlsplit
from .information_semantics import canon

EVIDENCE_COLUMNS=("primary_filing_count","unverified_source_share","verified_fact_count",
                  "numeric_dispute_count","numeric_unit_mismatch_count","distinct_claim_groups",
                  "copy_cluster_count","text_novelty_ratio")

def source_kind(r):
    # Only a structural check of the official EDGAR URL and capture source;
    # do not infer that an arbitrary submitted record is authentic.
    host=urlsplit(r["url"]).hostname
    if r["source"]=="sec" and host in {"www.sec.gov","sec.gov"} and "/Archives/edgar/data/" in r["url"]:
        return "declared_primary_filing"
    return "unverified"

def summarize(rows):
    evidence=[];claims=defaultdict(list);units=defaultdict(set)
    groups=defaultdict(set)
    for r in sorted(rows,key=lambda r:(r["observed"],r["source"],r["id"])):
        text_hash=hashlib.sha256(canon(r["text"]).encode()).hexdigest()
        groups[(r["symbol"],text_hash)].add((r["source"],r["id"]))
        source=source_kind(r)
        evidence.append({"id":r["id"],"event_id":r["event_id"],"url":r["url"],
                         "publisher":r["publisher"],"source":r["source"],
                         "source_group":r["source_group"],"source_status":source,
                         "published_at":r["published"].isoformat(),
                         "observed_at":r["observed"].isoformat(),"text_sha256":text_hash})
        for (metric,period,unit),actual,estimate,_ in r["facts"]:
            key=(r["symbol"],r["event_id"],metric,period,unit)
            claims[key].append((actual,estimate,r["source_group"],text_hash,r["id"]))
            units[key[:-1]].add(unit)
    facts=[]
    for key,values in sorted(claims.items()):
        actuals={a for a,_,_,_,_ in values}
        estimates={e for _,e,_,_,_ in values if e is not None}
        independent=len({g for _,_,g,_,_ in values})>=2 and len({h for _,_,_,h,_ in values})>=2
        mismatch=len(units[key[:-1]])>1
        status="conflicting" if len(actuals)>1 or len(estimates)>1 else "unit_ambiguous" if mismatch else "corroborated_unverified" if independent else "single_lineage"
        facts.append({"symbol":key[0],"event_id":key[1],"metric":key[2],"period":key[3],"unit":key[4],
                      "status":status,"actual":next(iter(actuals)) if status not in ("conflicting","unit_ambiguous") else None,
                      "estimate":next(iter(estimates)) if len(estimates)==1 and status not in ("conflicting","unit_ambiguous") else None,
                      "evidence_ids":sorted({v[-1] for v in values})})
    n=max(1,len(rows))
    f=dict(primary_filing_count=sum(e["source_status"]=="declared_primary_filing" for e in evidence),
           unverified_source_share=sum(e["source_status"]=="unverified" for e in evidence)/n,
           verified_fact_count=0, # independent truth verification is not established
           numeric_dispute_count=sum(x["status"]=="conflicting" for x in facts),
           numeric_unit_mismatch_count=sum(len(v)>1 for v in units.values()),
           distinct_claim_groups=len(facts),copy_cluster_count=sum(len(v)>1 for v in groups.values()),
           text_novelty_ratio=len(groups)/n)
    return {"features":f,"evidence":evidence,"facts":facts,
            "certification":"not_independently_verified"}
