"""Point-in-time structured information challenger, independent of legacy models.

No network calls, pretrained model downloads, or automatic promotion.
Caller-provided identity and source lineage are hypotheses, not verified facts.
"""
from __future__ import annotations

import json
import math
import re
import unicodedata
from collections import defaultdict
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np
import pandas as pd
import pandas_market_calendars as mcal
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from .stacking import date_weights
from .information_graph import GRAPH_COLUMNS, build as build_graph, latest_versions
from . import information_semantics as semantics, information_evidence as evidence, information_memory as memory
from . import information_sentiment as sentiment

VERSION = "information-v2.7"
MEMORY_VERSION = "information-v2.6"
LEGACY_VERSION = "information-v2.5"
NAME = "information_v2"
MAX_BYTES = 32 * 1024 * 1024
MAX_RECORDS = 50_000
LOOKBACK_HOURS = 72
MIN_DATES = 100
MIN_ROWS = 200

# Explicit categories, not a learned event classifier.
EVENTS = {
    "earnings": r"\b(earnings|eps|revenue|profit|quarterly results)\b",
    "guidance": r"\b(guidance|outlook|forecast)\b",
    "rates": r"\b(fed|fomc|central bank|interest rates?|rate cuts?|rate hikes?)\b",
    "macro": r"\b(inflation|cpi|gdp|payrolls|unemployment|recession)\b",
    "corporate": r"\b(merger|acquisition|partnership|spin.off)\b",
    "capital": r"\b(dividend|buyback|repurchase|offering|stock split)\b",
    "legal": r"\b(lawsuit|investigation|regulatory|recall|antitrust|fda)\b",
    "supply": r"\b(supply chain|shortage|production halt|export controls?)\b",
    "geopolitics": r"\b(tariffs?|sanctions?|trade war|geopolitical)\b",
    "analyst": r"\b(upgrades?|downgrades?|price target|analyst)\b",
    "credit": r"\b(default|bankruptcy|credit rating|debt refinancing)\b",
    "insider": r"\b(insider|form 4|13d|13g)\b",
}
POS = re.compile(r"\b(beats?|exceeds?|above estimates|raises? guidance|upgrades?|approval)\b")
NEG = re.compile(r"\b(misses?|below estimates|cuts? guidance|downgrades?|warning|default)\b")
NEGATION = re.compile(r"\b(no|not|never|neither|without|cannot|fails? to|didn.t|doesn.t|won.t)\b")
UNCERTAIN = re.compile(r"\b(may|might|could|rumou?r|reportedly|alleged|unconfirmed|denies?)\b")
METRICS = ("eps", "revenue", "net_income", "operating_margin", "free_cash_flow",
           "guidance_eps", "guidance_revenue", "cash", "debt", "assets",
           "liabilities", "equity", "operating_income", "capex", "cpi",
           "policy_rate", "payrolls", "gdp")
RATIOS = {"profit_margin": ("net_income", "revenue"),
          "operating_margin_derived": ("operating_income", "revenue"),
          "fcf_margin": ("free_cash_flow", "revenue"),
          "debt_assets": ("debt", "assets"), "cash_assets": ("cash", "assets"),
          "liabilities_assets": ("liabilities", "assets"), "equity_assets": ("equity", "assets"),
          "capex_revenue": ("capex", "revenue")}
COLUMNS = ["event_count", "document_count", "source_groups", "independent_agreement",
           "fact_conflicts", "fact_single_source", "uncertain_share", "positive_share",
           "negative_share", "negation_share", "fresh_share", "filing_share",
           "mean_age_hours"] + ["tag_" + k for k in EVENTS] + [
               x for k in METRICS for x in ("surprise_" + k, "known_" + k)] + [
               x for k in RATIOS for x in ("ratio_" + k, "ratio_known_" + k)] + list(GRAPH_COLUMNS) + list(semantics.CLAIM_COLUMNS) + list(evidence.EVIDENCE_COLUMNS)

LEGACY_COLUMNS = tuple(COLUMNS)
COLUMNS += list(memory.COLUMNS)
# Old surprise features may use an estimate published after the first story.
# New fitted models use only the strict first-release features instead.
MEMORY_MODEL_COLUMNS=tuple(c for c in COLUMNS if not c.startswith(("surprise_","known_")))
COLUMNS += list(sentiment.COLUMNS)
MODEL_COLUMNS=[c for c in COLUMNS if not c.startswith(("surprise_","known_"))]

def stamp(value):
    if not isinstance(value, (str, pd.Timestamp)) and not hasattr(value, "tzinfo"):
        raise ValueError("Explicit timezone-aware timestamp required")
    t = pd.Timestamp(value)
    if pd.isna(t) or t.tzinfo is None:
        raise ValueError("Explicit timezone-aware timestamp required")
    return t.tz_convert("UTC")

def field(record, key, limit=256):
    value = record.get(key)
    if not isinstance(value, str) or not value.strip() or len(value) > limit:
        raise ValueError("Invalid information field: " + key)
    return value.strip()

def normalized(text):
    return " ".join(re.findall(r"\w+(?:['’]\w+)?", unicodedata.normalize("NFKC", text).casefold()))

def directional(text):
    """Conservative clause-level lexical cues; no inference of price direction."""
    pos = neg = uncertain = negated = 0
    for clause in re.split(r"[.!?;:]|\b(?:but|however|although)\b", text.casefold().replace("’", "'")):
        if not clause.strip():
            continue
        # Abstain rather than flip polarity for complex negation/speculation.
        n = bool(NEGATION.search(clause))
        u = bool(UNCERTAIN.search(clause))
        negated += int(n)
        uncertain += int(u)
        if not n and not u:
            pos += int(bool(POS.search(clause)))
            neg += int(bool(NEG.search(clause)))
    return bool(pos), bool(neg), bool(uncertain), bool(negated)

def number(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("Numeric fact must be a JSON number")
    v = float(value)
    if not math.isfinite(v) or abs(v) > 1e18:
        raise ValueError("Nonfinite/out-of-range fact")
    return v

def parse(record):
    if not isinstance(record, dict) or type(record.get("schema")) is not int or record["schema"] != 1:
        raise ValueError("Unsupported information record schema")
    symbol = field(record, "symbol", 32).upper()
    if not re.fullmatch(r"[A-Z0-9][A-Z0-9._-]{0,31}", symbol):
        raise ValueError("Invalid symbol")
    source = field(record, "source")
    group = field(record, "source_group")
    event = field(record, "event_id")
    ident = field(record, "id")
    url = field(record, "url", 2048)
    parsed = urlsplit(url)
    if parsed.scheme != "https" or not parsed.hostname or parsed.username or parsed.password:
        raise ValueError("Expected HTTPS evidence URL")
    published = stamp(record.get("published_at"))
    observed = stamp(record.get("observed_at"))
    if observed < published:
        raise ValueError("Observation precedes publication")
    text = field(record, "text", 20_000)
    kind = record.get("kind")
    if kind not in ("news", "filing", "earnings", "macro", "release"):
        raise ValueError("Unsupported information kind")
    facts = []
    raw_facts = record.get("facts", [])
    if not isinstance(raw_facts, list) or len(raw_facts) > 64:
        raise ValueError("Invalid facts")
    keys = set()
    for fact in raw_facts:
        if not isinstance(fact, dict):
            raise ValueError("Invalid fact object")
        metric = fact.get("metric")
        if metric not in METRICS:
            raise ValueError("Unsupported financial metric")
        period, unit = field(fact, "period"), field(fact, "unit", 32)
        key = (metric, period, unit)
        if key in keys:
            raise ValueError("Duplicate fact within record")
        keys.add(key)
        actual = number(fact.get("actual"))
        estimate = None
        estimate_at = None
        if fact.get("estimate") is not None:
            estimate = number(fact["estimate"])
            estimate_at = stamp(fact.get("estimate_observed_at"))
            if estimate_at >= published:
                raise ValueError("Estimate must precede release")
        facts.append((key, actual, estimate, estimate_at))
    publisher = field(record, "publisher") if "publisher" in record else source
    document_key = field(record, "document_key") if "document_key" in record else ident
    related = record.get("related_symbols", [])
    if not isinstance(related,list) or len(related)>32 or any(not isinstance(s,str) or not re.fullmatch(r"[A-Z0-9][A-Z0-9._-]{0,31}",s) for s in related):
        raise ValueError("Invalid related symbols")
    annotation=sentiment.parse_annotation(record["sentiment"]) if "sentiment" in record else None
    return dict(symbol=symbol, source=source, source_group=group, event_id=event,
                sentiment=annotation,
                publisher=publisher, document_key=document_key, related_symbols=tuple(sorted(set(related))),
                id=ident, url=url, published=published, observed=observed,
                text=text, kind=kind, facts=tuple(sorted(facts)))

def load_bytes(raw):
    if len(raw) > MAX_BYTES:
        raise ValueError("Information input exceeds size limit")
    out = []
    seen = {}
    for line_no, line in enumerate(raw.decode("utf-8").splitlines(), 1):
        if not line.strip():
            continue
        if len(out) >= MAX_RECORDS:
            raise ValueError("Information input exceeds record limit")
        try:
            row = parse(json.loads(line))
        except (ValueError, TypeError, OverflowError) as exc:
            raise ValueError(f"Invalid information record at line {line_no}") from exc
        key = (row["symbol"], row["source"], row["id"])
        if key in seen:
            if seen[key] != row:
                raise ValueError("Conflicting immutable document identity")
            continue
        seen[key] = row
        out.append(row)
    return out

def evidence_summary(rows, cutoff, history=None):
    """Only accepts observed records at/before cutoff; suppress conflicting facts."""
    cutoff = stamp(cutoff)
    earliest = cutoff - pd.Timedelta(hours=LOOKBACK_HOURS)
    active = [r for r in rows if earliest < r["observed"] <= cutoff
              and earliest < r["published"] <= cutoff]
    if not active:
        return None
    active,revisions = latest_versions(active)
    graph=build_graph(active)["features"]
    semantic=semantics.summarize(active)["features"]
    audited=evidence.summarize(active)["features"]
    active.sort(key=lambda r: (r["observed"], r["source"], r["id"]))
    events = defaultdict(list)
    for r in active:
        events[r["event_id"]].append(r)
    tags = defaultdict(int)
    polarity = np.zeros(4)
    independent_agreement = conflicts = single = 0
    texts = []
    seen_text=set()
    numeric = defaultdict(list)
    ratios = defaultdict(list)
    groups = set()
    for event, docs in sorted(events.items()):
        groups.update(r["source_group"] for r in docs)
        # One text copy per normalized document; event grouping prevents raw
        # syndicated article count from multiplying directional cues.
        unique = {}
        facts = defaultdict(list)
        for r in docs:
            norm = normalized(r["text"])
            unique.setdefault(norm, r["text"])
            for key, actual, estimate, estimate_at in r["facts"]:
                facts[key].append((r["source_group"], norm, actual, estimate))
        distinct = list(unique.values())
        for t in distinct:
            key=semantics.canon(t)
            if key not in seen_text:
                texts.append(t);seen_text.add(key)
        combined = " ".join(distinct)
        for name, pattern in EVENTS.items():
            tags[name] += int(bool(re.search(pattern, combined, flags=re.I)))
        # Contradictory directional language in a single event remains mixed.
        polarity += np.any(np.array([directional(t) for t in distinct]), axis=0)
        confirmed = {}
        units=defaultdict(set)
        for metric,period,unit in facts:units[(metric,period)].add(unit)
        for (metric, period, unit), values in facts.items():
            if len(units[(metric,period)])>1:
                conflicts+=1
                continue
            actuals = {a for _, _, a, _ in values}
            estimates = {e for _, _, _, e in values if e is not None}
            if len(actuals) != 1 or len(estimates) > 1:
                conflicts += 1
                continue
            lineages = {g for g, _, _, _ in values}
            # Identical copied text is not independent corroboration even if
            # the caller supplied different publisher groups.
            distinct_claim_texts = {t for _, t, _, _ in values}
            if len(lineages) >= 2 and len(distinct_claim_texts) >= 2:
                independent_agreement += 1
            else:
                single += 1
            actual = next(iter(actuals))
            confirmed[(metric, period, unit)] = actual
            if estimates:
                estimate = next(iter(estimates))
                # Symmetric scale, stable near zero; dimensionless and bounded.
                surprise = (actual - estimate) / max(abs(actual), abs(estimate), 1e-12)
                numeric[metric].append(surprise)
        # Financial ratios may combine only facts in this same event, period
        # and currency/unit. Do not mix incompatible reporting periods.
        for name, (numerator, denominator) in RATIOS.items():
            for (metric, period, unit), value in confirmed.items():
                if metric != numerator:
                    continue
                den = confirmed.get((denominator, period, unit))
                if den is not None and den > 0:
                    ratios[name].append(float(np.clip(value / den, -100., 100.)))
    n = len(events)
    ages = [(cutoff - r["published"]).total_seconds() / 3600 for r in active]
    f = dict(event_count=n, document_count=len(active), source_groups=len(groups),
             independent_agreement=independent_agreement, fact_conflicts=conflicts,
             fact_single_source=single, uncertain_share=polarity[2]/n,
             positive_share=polarity[0]/n, negative_share=polarity[1]/n,
             negation_share=polarity[3]/n,
             fresh_share=sum(a <= 24 for a in ages)/len(ages),
             filing_share=sum(r["kind"] == "filing" for r in active)/len(active),
             mean_age_hours=float(np.mean(ages)))
    f.update({"tag_"+k: tags[k]/n for k in EVENTS})
    for k in METRICS:
        f["known_"+k] = int(bool(numeric[k]))
        f["surprise_"+k] = float(np.mean(numeric[k])) if numeric[k] else 0.
    for k in RATIOS:
        f["ratio_known_"+k] = int(bool(ratios[k]))
        f["ratio_"+k] = float(np.mean(ratios[k])) if ratios[k] else 0.
    historical=memory.summarize(active,rows if history is None else history,cutoff)
    return {**f, **graph, **semantic, **audited, **historical, **sentiment.summarize(active,cutoff), "revision_count":revisions, "text": "\n".join(texts), "evidence_count": len(active)}

def panel(records, keys, delay_minutes=0, observed_before=None):
    """Frozen post-close delay; never use partial or future receipt windows."""
    if type(delay_minutes) is not int or not 0<=delay_minutes<=180:
        raise ValueError("Invalid information delay")
    cap=stamp(observed_before) if observed_before is not None else None
    cols = ["symbol", "date", "text", "evidence_count"] + COLUMNS
    if keys.empty or not records:
        return pd.DataFrame(columns=cols).astype({"date":"datetime64[ns]"})
    days = pd.to_datetime(keys.date)
    schedule = mcal.get_calendar("NASDAQ").schedule(start_date=days.min(), end_date=days.max())
    closes = dict(zip(schedule.index, schedule.market_close))
    by_symbol = defaultdict(list)
    for r in records:
        by_symbol[r["symbol"]].append(r)
    indexed = {}
    for symbol, group in by_symbol.items():
        group.sort(key=lambda r: r["observed"])
        indexed[symbol] = ([r["observed"].value for r in group], group)
    from bisect import bisect_right
    result = []
    for symbol, day in keys[["symbol", "date"]].itertuples(index=False, name=None):
        if day not in closes or symbol not in indexed:
            continue
        cutoff = closes[day]+pd.Timedelta(minutes=delay_minutes)
        if cap is not None and cutoff>cap:continue
        times, group = indexed[symbol]
        lo = bisect_right(times, (cutoff-pd.Timedelta(hours=LOOKBACK_HOURS)).value)
        hi = bisect_right(times, cutoff.value)
        memory_lo=bisect_right(times,(cutoff-pd.Timedelta(days=memory.MEMORY_DAYS)).value)
        f = evidence_summary(group[lo:hi], cutoff, history=group[memory_lo:hi])
        if f is not None:
            result.append({"symbol": symbol, "date": day, **f})
    return pd.DataFrame(result, columns=cols).astype({"date":"datetime64[ns]"})

def fit_base(frame):
    """Train on caller's purged keys. Vocabulary and scaler are fitted here only."""
    if len(frame) < MIN_ROWS or frame.date.nunique() < MIN_DATES or frame.target.nunique() != 2:
        return None
    if frame.duplicated(["symbol","date"]).any() or not frame.target.isin([0,1]).all():
        raise ValueError("Invalid information training keys or labels")
    if "label_end" in frame and not (frame.label_end>frame.date).all():
        raise ValueError("Invalid information label maturity")
    word = TfidfVectorizer(ngram_range=(1, 2), max_features=8192,
                           sublinear_tf=True, token_pattern=r"(?u)\b\w+\b")
    char = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5),
                           max_features=8192, sublinear_tf=True)
    scaler = StandardScaler()
    texts = frame.text.map(lambda x: x if normalized(x) else "emptytext")
    numeric=csr_matrix(scaler.fit_transform(frame[MODEL_COLUMNS]))
    text=hstack([word.fit_transform(texts),char.fit_transform(texts)],format="csr")
    x=hstack([numeric,text],format="csr")
    from sklearn.decomposition import TruncatedSVD
    n=min(32,text.shape[1]-1,text.shape[0]-1)
    latent=TruncatedSVD(n_components=n,random_state=42) if n>=2 else None
    matrices={"joint":x,"structured":numeric,"text":text}
    if latent is not None:
        matrices["latent_joint"]=hstack([numeric,csr_matrix(latent.fit_transform(text))],format="csr")
    models={}
    for name,matrix in matrices.items():
        model=LogisticRegression(C=.03,max_iter=1000,random_state=42)
        model.fit(matrix,frame.target.astype(int),sample_weight=date_weights(frame)*len(frame))
        models[name]=model
    # A genuinely nonlinear candidate, trained only on sufficiently large
    # development data. Never select it by inspecting the final holdout.
    nonlinear=None
    if len(frame)>=500 and frame.date.nunique()>=180:
        from sklearn.ensemble import HistGradientBoostingClassifier
        from threadpoolctl import threadpool_limits
        nonlinear=HistGradientBoostingClassifier(max_iter=64,max_leaf_nodes=15,
            min_samples_leaf=30,l2_regularization=5.,learning_rate=.06,early_stopping=False,random_state=42)
        with threadpool_limits(limits=1):
            nonlinear.fit(numeric.toarray(),frame.target.astype(int),sample_weight=date_weights(frame)*len(frame))
    return {"version":VERSION,"word":word,"char":char,"scaler":scaler,"models":models,
            "latent":latent,"variant":"joint","nonlinear":nonlinear}

def predict_variants(state, frame):
    if state["version"] not in (VERSION,MEMORY_VERSION,LEGACY_VERSION):
        raise ValueError("Unsupported information model version")
    columns=list(LEGACY_COLUMNS) if state["version"]==LEGACY_VERSION else list(MEMORY_MODEL_COLUMNS) if state["version"]==MEMORY_VERSION else MODEL_COLUMNS
    texts = frame.text.map(lambda x: x if normalized(x) else "emptytext")
    numeric=csr_matrix(state["scaler"].transform(frame[columns]))
    text=hstack([state["word"].transform(texts),state["char"].transform(texts)],format="csr")
    matrices={"joint":hstack([numeric,text],format="csr"),"structured":numeric,"text":text}
    if state["latent"] is not None:
        matrices["latent_joint"]=hstack([numeric,csr_matrix(state["latent"].transform(text))],format="csr")
    out={name:model.predict_proba(matrices[name])[:,1] for name,model in state["models"].items()}
    if state.get("nonlinear") is not None:
        from threadpoolctl import threadpool_limits
        with threadpool_limits(limits=1):
            out["nonlinear_structured"]=state["nonlinear"].predict_proba(numeric.toarray())[:,1]
    return out

def predict_base(state,frame):
    return predict_variants(state,frame)[state["variant"]]

def fit(frame):
    from .information_validation import fit_policy
    state = fit_policy(frame, fit_base, predict_variants)
    if state is not None:
        return state
    state = fit_base(frame)
    if state is not None:
        state["calibration_status"] = "insufficient_independent_blocks"
    return state

def predict(state, frame):
    from .information_validation import apply
    return apply(state, predict_base(state, frame))

def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--symbol", required=True)
    parser.add_argument("--cutoff", required=True)
    parser.add_argument("--graph",action="store_true")
    parser.add_argument("--evidence",action="store_true",help="Include evidence and claim-level explanation")
    args = parser.parse_args()
    rows = load_bytes(args.input.read_bytes())
    selected=[r for r in rows if r["symbol"] == args.symbol.upper()]
    result = evidence_summary(selected,args.cutoff)
    graph=None
    explanation=None
    if args.graph or args.evidence:
        cut=stamp(args.cutoff); start=cut-pd.Timedelta(hours=LOOKBACK_HOURS)
        active=latest_versions([r for r in selected if start<r["published"]<=r["observed"]<=cut])[0]
        if args.graph:graph=build_graph(active)
        if args.evidence:explanation={"evidence":evidence.summarize(active),"semantics":semantics.summarize(active)}
    if result:
        result.pop("text")
    print(json.dumps({"version": VERSION, "status": "research_only",
                      "summary": result,"graph":graph,"explanation":explanation}, indent=2, allow_nan=False))

if __name__ == "__main__":
    main()
