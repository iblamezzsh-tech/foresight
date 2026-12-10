"""Bounded evidence graph: relationships, not inferred causal claims."""
from collections import defaultdict
from itertools import combinations
import re

GRAPH_COLUMNS=("unique_publishers","cross_event_exact_copies","related_event_pairs",
               "related_entity_count","revision_count","graph_truncated")

def latest_versions(rows):
    """At caller's cutoff, choose last observed version of each source record."""
    groups=defaultdict(list)
    for row in rows:
        groups[(row["symbol"],row["source"],row.get("document_key",row["id"]))].append(row)
    result=[]
    for group in groups.values():
        latest=max(r["observed"] for r in group)
        current=[r for r in group if r["observed"]==latest]
        # Do not choose an arbitrary winner if conflicting revisions have the
        # same timestamp. Keep both so downstream conflict detection can act.
        result.extend(current)
    return result,len(rows)-len(result)

def tokens(text):
    return set(re.findall(r"\w+",text.casefold()))

def build(rows, *, max_documents=128):
    """Event/document/source/entity graph and lexical relatedness candidates.

    Event IDs and entity links are input assertions. Related-event edges are
    token-overlap hypotheses, never statements of cause or price impact.
    """
    ordered=sorted(rows,key=lambda r:(r["observed"],r["source"],r["id"]),reverse=True)
    limited=ordered[:max_documents]
    nodes=set()
    edges=set()
    event_tokens=defaultdict(set)
    exact=defaultdict(set)
    publishers=set()
    related_entities=set()
    for row in limited:
        event=("event",row["event_id"])
        doc=("document",row["source"]+":"+row["id"])
        source=("source",row["source_group"])
        issuer=("entity",row["symbol"])
        nodes.update((event,doc,source,issuer))
        edges.update(((doc,"describes",event),(doc,"attributed_to",source),
                      (event,"about",issuer)))
        publisher=row.get("publisher") or row["source"]
        publishers.add(publisher)
        for sym in row.get("related_symbols",()):
            if sym==row["symbol"]:
                continue
            entity=("entity",sym)
            related_entities.add(sym)
            nodes.add(entity)
            edges.add((doc,"mentions",entity))
        words=tokens(row["text"])
        event_tokens[event].update(words)
        exact[" ".join(re.findall(r"\w+",row["text"].casefold()))].add(event)
        for key,_,_,_ in row["facts"]:
            claim=("metric",":".join(key))
            nodes.add(claim)
            edges.add((doc,"reports",claim))
    near=0
    for a,b in combinations(sorted(event_tokens),2):
        x,y=event_tokens[a],event_tokens[b]
        if min(len(x),len(y))>=5 and len(x&y)/len(x|y)>=.75:
            edges.add((a,"lexically_related",b))
            near+=1
    return {"nodes":[{"type":k,"id":v} for k,v in sorted(nodes)],
            "edges":[{"from":list(a),"relation":r,"to":list(b)} for a,r,b in sorted(edges)],
            "features":{"unique_publishers":len(publishers),
                        "cross_event_exact_copies":sum(len(e)-1 for e in exact.values()),
                        "related_event_pairs":near,"related_entity_count":len(related_entities),
                        "graph_truncated":int(len(ordered)>max_documents)}}
