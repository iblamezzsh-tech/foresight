"""Explicit, local information capture. No scheduled collection or backfill.

SEC metadata/XBRL and Yahoo titles are collected only when invoked. No article
fetching, invented consensus, or claim that provider timestamps prove coverage.
"""
from __future__ import annotations
import argparse
from contextlib import closing
import hashlib
import json
import os
from pathlib import Path
import re
import sqlite3
import tempfile
import time

import pandas as pd
import requests
from . import information_v2 as info

FORMS = {"8-K", "10-K", "10-Q", "10-K/A", "10-Q/A", "4", "SC 13D", "SC 13G",
         "13D", "13G", "20-F", "6-K"}
TAGS = {
    "revenue": ("RevenueFromContractWithCustomerExcludingAssessedTax", "Revenues", "SalesRevenueNet"),
    "net_income": ("NetIncomeLoss", "ProfitLoss"),
    "eps": ("EarningsPerShareDiluted",),
    "cash": ("CashAndCashEquivalentsAtCarryingValue",),
    "assets": ("Assets",), "liabilities": ("Liabilities",),
    "equity": ("StockholdersEquity",),
    "operating_income": ("OperatingIncomeLoss",),
    "capex": ("PaymentsToAcquirePropertyPlantAndEquipment",),
}
FLOW = {"revenue", "net_income", "eps", "operating_income", "capex"}

def canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":"))

def digest(value):
    return hashlib.sha256(canonical(value).encode("utf-8")).hexdigest()

def connect(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path, timeout=30)
    db.execute("PRAGMA journal_mode=WAL")
    db.execute("PRAGMA synchronous=FULL")
    db.executescript("""
      CREATE TABLE IF NOT EXISTS documents (
        symbol TEXT NOT NULL, source TEXT NOT NULL, provider_id TEXT NOT NULL,
        revision TEXT NOT NULL, observed_at TEXT NOT NULL, payload TEXT NOT NULL,
        PRIMARY KEY(symbol,source,provider_id,revision));
      CREATE TABLE IF NOT EXISTS coverage (
        id INTEGER PRIMARY KEY, symbol TEXT NOT NULL, source TEXT NOT NULL,
        observed_at TEXT NOT NULL, status TEXT NOT NULL, records INTEGER NOT NULL);
    """)
    return db

def append(path, symbol, source, observed_at, records, status):
    """All rows and coverage commit together. Earliest observed revision wins."""
    observed = info.stamp(observed_at).isoformat()
    if status not in {"ok","empty","partial","error","unavailable"}:
        raise ValueError("Invalid coverage status")
    if status in {"empty","error","unavailable"} and records:
        raise ValueError("Coverage status contradicts records")
    inserted = 0
    with closing(connect(path)) as db, db:
        db.execute("BEGIN IMMEDIATE")
        last=db.execute("SELECT MAX(observed_at) FROM coverage WHERE symbol=? AND source=?",(symbol,source)).fetchone()[0]
        if last is not None and info.stamp(last)>info.stamp(observed):
            raise ValueError("Capture clock moved backwards")
        batch={}
        for raw in records:
            row = dict(raw)
            if row["symbol"] != symbol or row["source"] != source:
                raise ValueError("Capture identity mismatch")
            row["observed_at"] = observed
            provider_id = row["id"]
            row["document_key"] = provider_id
            # Changes in original source content become explicit new revisions.
            stable = {k:v for k,v in row.items() if k not in ("observed_at","id")}
            content_hash=digest(stable)
            if provider_id in batch:
                if batch[provider_id]!=content_hash:
                    raise ValueError("Conflicting provider versions in one capture")
                continue
            batch[provider_id]=content_hash
            previous=db.execute("SELECT observed_at,payload FROM documents WHERE symbol=? AND source=? AND provider_id=? ORDER BY observed_at DESC,revision DESC LIMIT 1",
                                (symbol,source,provider_id)).fetchone()
            if previous is not None:
                old=json.loads(previous[1])
                old.setdefault("document_key",provider_id)
                old_hash=digest({k:v for k,v in old.items() if k not in ("observed_at","id")})
                if old_hash==content_hash:
                    continue
                if info.stamp(previous[0])>=info.stamp(observed):
                    raise ValueError("Revision requires later observation time")
            # A return to an earlier payload is a new observed revision, not
            # suppressed forever by content-only deduplication.
            revision=digest([content_hash,observed])
            row["id"]=revision
            info.parse(row)
            result=db.execute("INSERT INTO documents VALUES(?,?,?,?,?,?)",
                              (symbol,source,provider_id,revision,observed,canonical(row)))
            inserted+=result.rowcount
        db.execute("INSERT INTO coverage(symbol,source,observed_at,status,records) VALUES(?,?,?,?,?)",
                   (symbol,source,observed,status,len(records)))
    return inserted

def verify(path):
    """Read-only archive integrity check; not external source certification."""
    uri=Path(path).resolve().as_uri()+"?mode=ro"
    counts={"verified_revisions":0,"legacy_revisions":0,"coverage_rows":0}
    with closing(sqlite3.connect(uri,uri=True)) as db:
        if db.execute("PRAGMA integrity_check").fetchone()[0]!="ok":
            raise ValueError("SQLite archive integrity failure")
        for symbol,source,provider_id,revision,observed,payload in db.execute(
                "SELECT symbol,source,provider_id,revision,observed_at,payload FROM documents"):
            raw=json.loads(payload)
            info.parse(raw)
            if (raw["symbol"],raw["source"],raw["id"],raw["observed_at"])!=(symbol,source,revision,observed):
                raise ValueError("Document archive identity mismatch")
            stable={k:v for k,v in raw.items() if k not in ("observed_at","id")}
            expected=digest([digest(stable),observed])
            if raw.get("document_key")==provider_id and expected==revision:
                counts["verified_revisions"]+=1
            else:
                # Older V2.3/V2.4 archives used content-only IDs. Validate
                # their original scheme; never silently upgrade their claim.
                old=dict(raw,id=provider_id)
                old.pop("observed_at",None)
                if digest(old)!=revision or raw.get("document_key",provider_id)!=provider_id:
                    raise ValueError("Document revision checksum mismatch")
                counts["legacy_revisions"]+=1
            if db.execute("SELECT 1 FROM coverage WHERE symbol=? AND source=? AND observed_at=?",
                          (symbol,source,observed)).fetchone() is None:
                raise ValueError("Missing capture coverage lineage")
        for symbol,source,observed,status,n in db.execute(
                "SELECT symbol,source,observed_at,status,records FROM coverage"):
            info.stamp(observed)
            if status not in {"ok","empty","partial","error","unavailable"} or n<0:
                raise ValueError("Invalid coverage lineage")
            if status in {"empty","error","unavailable"} and n:
                raise ValueError("Coverage status mismatch")
            counts["coverage_rows"]+=1
    return {**counts,"status":"archive_integrity_checked","source_certification":"not_independently_verified"}

def export(path, destination, start, end, sentiment_model=None):
    start, end = info.stamp(start).isoformat(), info.stamp(end).isoformat()
    if start >= end:
        raise ValueError("Invalid export interval")
    verify(path)
    model=None
    if sentiment_model is not None:
        from .information_sentiment import load
        model=load(sentiment_model)
    dest = Path(destination)
    if dest.resolve() == Path(path).resolve():
        raise ValueError("Export must not overwrite archive")
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = None
    try:
        with closing(connect(path)) as db, tempfile.NamedTemporaryFile(
                mode="wb",dir=dest.parent,delete=False) as out:
            tmp = Path(out.name)
            count = size = 0
            for (payload,) in db.execute(
                "SELECT payload FROM documents WHERE observed_at>=? AND observed_at<=? "
                "ORDER BY observed_at,symbol,source,provider_id,revision",(start,end)):
                if model is not None:
                    from .information_sentiment import annotate
                    row=json.loads(payload)
                    row["sentiment"]=annotate(model,row["text"])
                    info.parse(row)
                    payload=canonical(row)
                line = (payload+"\n").encode()
                count += 1
                size += len(line)
                if count > info.MAX_RECORDS or size > info.MAX_BYTES:
                    raise ValueError("Export exceeds model limits; use shorter interval")
                out.write(line)
            out.flush()
            os.fsync(out.fileno())
        os.replace(tmp,dest)
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)
    return count

def resolve(text, aliases):
    """Explicit, boundary-aware aliases. Ambiguous aliases are never guessed."""
    matches = set()
    for symbol, names in aliases.items():
        for name in names:
            if not isinstance(name,str) or len(name.strip()) < 3:
                continue
            if re.search(r"(?<!\w)"+re.escape(name.strip())+r"(?!\w)",text,re.I):
                matches.add(symbol)
    return matches

def yahoo_records(symbol, articles, aliases, now):
    rows = []
    for article in articles:
        try:
            c = article["content"]
            title = c["title"]
            if not isinstance(title,str) or symbol not in resolve(title,aliases):
                continue
            # A title mentioning multiple companies is not a single-company assertion.
            if resolve(title,aliases) != {symbol}:
                continue
            pub = info.stamp(c["pubDate"])
            if not now-pd.Timedelta(hours=info.LOOKBACK_HOURS) < pub <= now:
                continue
            url = (c.get("canonicalUrl") or c.get("clickThroughUrl") or {})["url"]
            publisher = c["provider"]["displayName"]
            ident = str(article.get("id") or digest(url))
            if len(ident)>256:ident=digest(ident)
            # Unknown publisher independence is not assumed.
            row = dict(schema=1,id=ident,symbol=symbol,event_id="news:"+digest(info.normalized(title)),
                       source="yahoo",source_group="unverified-news",url=url,
                       published_at=pub.isoformat(),observed_at=now.isoformat(),
                       kind="news",text=title,facts=[],publisher=publisher)
            info.parse(row)
            rows.append(row)
        except (KeyError,TypeError,ValueError,AttributeError):
            continue
    return rows

def sec_facts(payload, accession):
    """Unambiguous original accession facts, exact periods, no fake consensus."""
    facts = payload.get("facts",{}).get("us-gaap",{})
    result = []
    for metric, tags in TAGS.items():
        unit = "USD/shares" if metric == "eps" else "USD"
        candidates = {}
        for rank,tag in enumerate(tags):
            for x in facts.get(tag,{}).get("units",{}).get(unit,[]):
                if x.get("accn") != accession:
                    continue
                try:
                    end = pd.Timestamp(x["end"]).date().isoformat()
                    start = pd.Timestamp(x["start"]).date().isoformat() if x.get("start") else None
                    if (metric in FLOW) != bool(start) or (start and start > end):
                        continue
                    period = start+"/"+end if start else end
                    val = info.number(x["val"])
                except (KeyError,TypeError,ValueError,OverflowError):
                    continue
                previous = candidates.get(period)
                if previous is None or rank < previous[0]:
                    candidates[period] = (rank,{val})
                elif rank == previous[0]:
                    previous[1].add(val)
        # Retain only latest end date; distinguish quarter and cumulative periods.
        if candidates:
            latest = max(p.rsplit("/",1)[-1] for p in candidates)
            for p,(_,values) in sorted(candidates.items()):
                if p.rsplit("/",1)[-1] == latest and len(values)==1:
                    result.append(dict(metric=metric,period=p,unit=unit,actual=next(iter(values))))
    return result[:64]

def sec_records(symbol,cik,submissions,facts,now):
    if int(submissions["cik"]) != int(cik) or symbol not in submissions.get("tickers",[]) or ("cik" in facts and int(facts["cik"])!=int(cik)):
        raise ValueError("SEC company mapping mismatch")
    table = submissions["filings"]["recent"]
    required = ("form","accessionNumber","acceptanceDateTime")
    if len({len(table[k]) for k in required}) != 1:
        raise ValueError("Invalid SEC submission arrays")
    rows = []
    for form,acc,accepted in zip(*(table[k] for k in required)):
        if form not in FORMS or not re.fullmatch(r"\d{10}-\d{2}-\d{6}",acc):
            continue
        try:
            pub = info.stamp(accepted)
        except (ValueError,TypeError):
            continue
        if not now-pd.Timedelta(hours=info.LOOKBACK_HOURS) < pub <= now:
            continue
        # Acceptance is only a proxy for public dissemination; observation is
        # the time after both HTTP responses completed, never acceptance time.
        row = dict(schema=1,id=acc,symbol=symbol,event_id="sec:"+acc,
                   source="sec",source_group="issuer:"+str(int(cik)),
                   url=f"https://www.sec.gov/Archives/edgar/data/{int(cik)}/{acc.replace('-','')}/{acc}-index.htm",
                   published_at=pub.isoformat(),observed_at=now.isoformat(),
                   kind="filing",text="SEC filing "+form+" "+str(submissions.get("name",symbol)),
                   facts=sec_facts(facts,acc))
        info.parse(row)
        rows.append(row)
    return rows

def collect(path, universe, *, yahoo=False, sec=False):
    if not isinstance(universe,dict) or not 1<=len(universe)<=30:
        raise ValueError("Universe must contain 1–30 symbols")
    aliases = {s:v["aliases"] for s,v in universe.items()}
    agent = os.environ.get("SEC_USER_AGENT","")
    if sec and "@" not in agent:
        raise ValueError("SEC_USER_AGENT must include genuine contact email")
    report = []
    for symbol, cfg in sorted(universe.items()):
        if not re.fullmatch(r"[A-Z0-9][A-Z0-9._-]{0,31}",symbol):
            raise ValueError("Invalid universe symbol")
        for source,enabled in (("yahoo",yahoo),("sec",sec)):
            if not enabled:
                continue
            rows = []
            status = "error"
            try:
                if source == "yahoo":
                    import yfinance as yf
                    articles = yf.Ticker(symbol).get_news(count=30)
                    now = pd.Timestamp.now(tz="UTC")
                    rows = yahoo_records(symbol,articles,aliases,now)
                    status = "partial" if len(articles)>=30 or len(rows)<len(articles) else ("ok" if rows else "empty")
                else:
                    cik = int(cfg["cik"])
                    with requests.Session() as session:
                        session.headers.update({"User-Agent":agent,"Accept":"application/json"})
                        sub = session.get(f"https://data.sec.gov/submissions/CIK{cik:010d}.json",timeout=30)
                        sub.raise_for_status()
                        time.sleep(.25)
                        facts = session.get(f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik:010d}.json",timeout=30)
                        facts.raise_for_status()
                        now = pd.Timestamp.now(tz="UTC")
                        rows = sec_records(symbol,cik,sub.json(),facts.json(),now)
                        status = "ok" if rows else "empty"
                        time.sleep(.25)
            except (requests.RequestException,ValueError,KeyError,TypeError,RuntimeError,AttributeError):
                rows = []
                now = pd.Timestamp.now(tz="UTC")
                status = "error"
            inserted = append(path,symbol,source,now,rows,status)
            report.append(dict(symbol=symbol,source=source,status=status,records=len(rows),new=inserted))
    return report

def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="command",required=True)
    c=sub.add_parser("collect")
    c.add_argument("--db",required=True);c.add_argument("--universe",required=True,type=Path)
    c.add_argument("--sec",action="store_true");c.add_argument("--yahoo",action="store_true")
    v=sub.add_parser("verify");v.add_argument("--db",required=True)
    e=sub.add_parser("export")
    e.add_argument("--db",required=True);e.add_argument("--out",required=True)
    e.add_argument("--start",required=True);e.add_argument("--end",required=True)
    e.add_argument("--sentiment-model",type=Path)
    args=p.parse_args()
    if args.command=="collect":
        if not (args.sec or args.yahoo):
            p.error("Select at least one source")
        result=collect(args.db,json.loads(args.universe.read_text()),yahoo=args.yahoo,sec=args.sec)
    elif args.command=="verify":
        result=verify(args.db)
    else:
        result={"records":export(args.db,args.out,args.start,args.end,args.sentiment_model)}
    print(json.dumps(result,indent=2,allow_nan=False))

if __name__=="__main__":
    main()
