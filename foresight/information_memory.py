"""Observed-time event memory, fiscal trends, and guarded deduplication.

These are evidence features, not assertions of independent source truth.
No labels, future revisions, or price observations enter this module.
"""
from __future__ import annotations
from collections import defaultdict
from datetime import date
import re
import numpy as np
import pandas as pd
from .information_graph import latest_versions
from .information_semantics import canon,extract

MEMORY_DAYS=180
FLOW=("revenue","net_income","eps","operating_income","free_cash_flow")
SURPRISE_METRICS=("eps","revenue","net_income","operating_margin","free_cash_flow","guidance_eps","guidance_revenue","cash","debt","assets","liabilities","equity","operating_income","capex","cpi","policy_rate","payrolls","gdp")
COLUMNS=("memory_documents_30d","memory_events_30d","memory_active_days_30d",
         "memory_age_hours","memory_known","unique_story_count","near_copy_count",
         "cluster_truncated","late_consensus_count","early_consensus_count",
         "early_surprise_mean","early_surprise_known")+tuple(
             k for m in FLOW for k in ("memory_growth_"+m,"memory_growth_known_"+m))+tuple(
             k for m in SURPRISE_METRICS for k in ("early_surprise_"+m,"early_known_"+m))

def visible(rows,cutoff,days=MEMORY_DAYS):
    earliest=cutoff-pd.Timedelta(days=days)
    selected=[r for r in rows if earliest<r["observed"]<=cutoff and earliest<r["published"]<=cutoff]
    return latest_versions(selected)[0]

def signature(r):
    """Keep numbers and signed claim semantics; do not merge opposite claims."""
    text=canon(r["text"])
    nums=tuple(re.findall(r"[+-]?\d+(?:[.,]\d+)*",text))
    claims=tuple(sorted((c["metric"],c["status"],c["direction"] or "",c["surprise"] or "")
                         for c in extract(r["text"])))
    return text,set(text.split()),nums,claims

def stories(rows,max_documents=128):
    """Greedy representative matching, no transitive merge or causal inference."""
    clusters=[]
    ordered=sorted(rows,key=lambda r:(r["observed"],r["source"],r["id"]))
    # Prioritize the earliest observation; never let later evidence rewrite a
    # representative. Unprocessed documents remain distinct, not silently lost.
    for row in ordered[:max_documents]:
        sig=signature(row); chosen=None
        for cluster in clusters:
            first=cluster[0];a,b,c,d=cluster[1]
            if (first["symbol"]!=row["symbol"] or first["kind"]!=row["kind"] or
                    abs((row["published"]-first["published"]).total_seconds())>36*3600):
                continue
            if sig[0]==a or (len(sig[1])>=6 and len(b)>=6 and sig[2:]==(c,d)
                            and len(sig[1]&b)/len(sig[1]|b)>=.85):
                chosen=cluster;break
        if chosen is None:clusters.append([row,sig,[row]])
        else:chosen[2].append(row)
    groups=[c[2] for c in clusters]+[[r] for r in ordered[max_documents:]]
    return groups,int(len(ordered)>max_documents)

def fiscal_interval(period):
    try:
        a,b=period.split("/")
        start,end=date.fromisoformat(a),date.fromisoformat(b)
        duration=(end-start).days
        if 75<=duration<=105:return start,end,duration
    except (TypeError,ValueError):pass
    return None

def financial_growth(rows):
    """Sequential quarter growth from distinct, unambiguous as-filed intervals.

    Only exact SEC-style dates and compatible units. No arbitrary merging of
    fiscal labels, annual or cumulative reports. Use the latest known filing
    vintage for each interval, abstain on simultaneous conflicting values.
    """
    values=defaultdict(list)
    for r in rows:
        if r["kind"] not in ("filing","earnings","release"):continue
        for (metric,period,unit),actual,_,_ in r["facts"]:
            interval=fiscal_interval(period)
            if metric not in FLOW or interval is None or interval[1]>r["published"].date():continue
            if unit!=("USD/shares" if metric=="eps" else "USD"):continue
            values[(metric,unit,interval)].append((r["observed"],actual))
    result={}
    for metric in FLOW:
        periods=[]
        for (m,unit,interval),items in values.items():
            if m!=metric:continue
            latest=max(t for t,_ in items)
            facts={v for t,v in items if t==latest}
            periods.append((interval,next(iter(facts)) if len(facts)==1 else None))
        periods.sort(key=lambda x:x[0][1],reverse=True)
        result["memory_growth_"+metric]=0.
        result["memory_growth_known_"+metric]=0
        if len(periods)<2:continue
        (current,a),(prior,b)=periods[:2]
        if a is None or b is None or abs((current[0]-prior[1]).days-1)>7:continue
        result["memory_growth_"+metric]=float((a-b)/max(abs(a),abs(b),1e-12))
        result["memory_growth_known_"+metric]=1
    return result

def consensus(rows,groups,first_seen=None):
    """Estimate must predate the earliest observed publication of a story.

    Avoid claiming surprise from a consensus attached after the initial
    release. Numeric conflicts are suppressed rather than averaged.
    """
    early=late=0;surprises=[];by_metric=defaultdict(list)
    first_seen=first_seen or {}
    # Merge only supplied event identities and conservative near-copy groups.
    # Never infer independent editorial lineage from clustering.
    parent=list(range(len(rows)))
    indexes={id(r):i for i,r in enumerate(rows)}
    def root(i):
        while parent[i]!=i:
            parent[i]=parent[parent[i]];i=parent[i]
        return i
    def merge(a,b):parent[root(a)]=root(b)
    events={}
    for i,r in enumerate(rows):
        key=(r["symbol"],r["event_id"])
        if key in events:merge(i,events[key])
        else:events[key]=i
    for group in groups:
        for r in group[1:]:merge(indexes[id(group[0])],indexes[id(r)])
    merged=defaultdict(list)
    for i,r in enumerate(rows):merged[root(i)].append(r)
    for documents in merged.values():
        first=min(min(r["published"],first_seen.get((r["symbol"],r["event_id"]),r["published"])) for r in documents)
        facts=defaultdict(list);units=defaultdict(set)
        for r in documents:
            for key,a,e,t in r["facts"]:
                facts[key].append((a,e,t))
                units[key[:2]].add(key[2])
        for key,items in facts.items():
            late+=sum(e is not None and t>=first for _,e,t in items)
            estimates={e for _,e,t in items if e is not None and t<first}
            actuals={a for a,_,_ in items}
            if len(estimates)!=1 or len(actuals)!=1 or len(units[key[:2]])!=1:continue
            a,e=next(iter(actuals)),next(iter(estimates))
            early+=1;v=(a-e)/max(abs(a),abs(e),1e-12)
            surprises.append(v);by_metric[key[0]].append(v)
    result=dict(late_consensus_count=late,early_consensus_count=early,
                early_surprise_mean=float(np.mean(surprises)) if surprises else 0.,
                early_surprise_known=int(bool(surprises)))
    for m in SURPRISE_METRICS:
        result["early_surprise_"+m]=float(np.mean(by_metric[m])) if by_metric[m] else 0.
        result["early_known_"+m]=int(bool(by_metric[m]))
    return result

def summarize(active,history,cutoff):
    old=visible(history,cutoff)
    recent=[r for r in old if r["published"]>cutoff-pd.Timedelta(days=30)]
    groups,truncated=stories(active)
    features=dict(memory_documents_30d=len(recent),
                  memory_events_30d=len({(r["symbol"],r["event_id"]) for r in recent}),
                  memory_active_days_30d=len({r["published"].date() for r in recent}),
                  memory_age_hours=float((cutoff-min(r["observed"] for r in old)).total_seconds()/3600) if old else 0.,
                  memory_known=int(bool(old)),unique_story_count=len(groups),
                  near_copy_count=len(active)-len(groups),cluster_truncated=truncated)
    # Old revisions retain the first observed publication of a supplied event.
    # Future observations never enter the event identity map.
    first_seen={}
    for r in history:
        if r["observed"]<=cutoff and r["published"]<=cutoff:
            key=(r["symbol"],r["event_id"])
            first_seen[key]=min(first_seen.get(key,r["published"]),r["published"])
    features.update(consensus(active,groups,first_seen))
    features.update(financial_growth(old))
    return features
