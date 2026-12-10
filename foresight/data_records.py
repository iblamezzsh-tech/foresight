"""Record-level bitemporal ledger for incremental, reproducible research.

Provider availability claims and actual receipt are different clocks.
No external source certification is inferred from a user-supplied CSV.
"""
from __future__ import annotations

from contextlib import closing
from datetime import date
import io
import math
import re

import pandas as pd

from .data_intelligence import Warehouse, utc, canonical, digest

COLUMNS = ("instrument_id","kind","metric","effective_on","published_at",
           "available_at","revision","value","unit","source_id")
KINDS = {"price","membership","action","macro","financial","coverage"}
PRICE_METRICS = {"close","open","high","low","volume","adjustment_factor"}
ACTION_METRICS = {"split_ratio","cash_dividend"}
IDENT = re.compile(r"^[A-Za-z0-9_.:/-]{1,160}$")
MAX_ROWS = 500_000


def clock(value):
    if not isinstance(value,str) or not value.strip():
        raise ValueError("Timestamp must be ISO text with explicit timezone")
    return utc(value)


def identifier(value):
    if not isinstance(value,str) or not IDENT.fullmatch(value):
        raise ValueError("Invalid identifier")
    return value


def normalize(data, received):
    f = pd.read_csv(io.BytesIO(data), dtype=str, keep_default_na=False)
    if set(f.columns)!=set(COLUMNS) or f.empty or len(f)>MAX_ROWS:
        raise ValueError("Invalid record contract or batch size")
    records = []
    keys = {}
    for raw in f[list(COLUMNS)].to_dict("records"):
        r = {k:identifier(raw[k]) for k in ("instrument_id","kind","metric","unit","source_id")}
        r["effective_on"] = date.fromisoformat(raw["effective_on"]).isoformat()
        r["published_at"] = clock(raw["published_at"])
        r["available_at"] = clock(raw["available_at"])
        if not r["published_at"]<=r["available_at"]<=received:
            raise ValueError("Publication/availability/receipt ordering violated")
        if r["kind"] not in KINDS:
            raise ValueError("Unsupported record kind")
        if r["kind"] in {"price","macro","financial","coverage"} and r["effective_on"] > pd.Timestamp(r["published_at"]).date().isoformat():
            raise ValueError("Observation cannot precede effective date")
        if not re.fullmatch(r"[0-9]{1,9}",raw["revision"]):
            raise ValueError("Invalid revision")
        r["revision"]=int(raw["revision"])
        # Blank is an explicit missing observation, not zero and not deleted.
        r["value"]=float(raw["value"]) if raw["value"] else None
        v=r["value"]
        if v is not None and not math.isfinite(v):
            raise ValueError("Non-finite record")
        if r["kind"]=="price":
            if r["metric"] not in PRICE_METRICS or (v is not None and
                   (v<0 if r["metric"]=="volume" else v<=0)):
                raise ValueError("Invalid price metric")
            expected="shares" if r["metric"]=="volume" else "ratio" if r["metric"]=="adjustment_factor" else "USD"
            if r["unit"]!=expected:
                raise ValueError("Invalid price unit; V2 contract is USD equities")
        if r["kind"]=="membership" and (r["metric"]!="active" or r["unit"]!="boolean" or v not in (0.,1.)):
            raise ValueError("Membership requires explicit active/inactive value")
        if r["kind"]=="coverage" and (r["metric"] not in {"raw_close","corporate_actions"} or r["unit"]!="boolean" or v not in (0.,1.)):
            raise ValueError("Coverage requires explicit boolean and supported metric")
        if r["kind"]=="action":
            if r["metric"] not in ACTION_METRICS or v is None or (v<=0 if r["metric"]=="split_ratio" else v<0):
                raise ValueError("Invalid corporate action")
            if r["unit"]!=("ratio" if r["metric"]=="split_ratio" else "USD"):
                raise ValueError("Invalid action unit")
        key=tuple(r[k] for k in ("instrument_id","kind","metric","effective_on","revision"))
        text=canonical(r)
        if key in keys and keys[key]!=text:
            raise ValueError("Conflicting record revision in batch")
        if key not in keys:
            records.append(r)
            keys[key]=text
    # Daily bars cannot be known before the actual exchange close, including
    # half days and holidays. Reject a whole batch instead of guessing.
    price_rows=[r for r in records if r["kind"] in {"price","coverage"}]
    if price_rows:
        import pandas_market_calendars as mcal
        cal=mcal.get_calendar("NASDAQ")
        days=sorted({r["effective_on"] for r in price_rows})
        if (date.fromisoformat(days[-1])-date.fromisoformat(days[0])).days>36525:
            raise ValueError("Price batch date range exceeds 100 years")
        schedule=cal.schedule(days[0],days[-1])
        closes={d.date().isoformat():utc(t.isoformat()) for d,t in zip(schedule.index,schedule.market_close)}
        for r in price_rows:
            close=closes.get(r["effective_on"])
            if close is None or r["published_at"]<close:
                raise ValueError("Price is not a completed NASDAQ session")
    return records


class RecordStore:
    def __init__(self, warehouse):
        self.w = warehouse
        with closing(self.w.connect()) as db, db:
            db.executescript("""
            CREATE TABLE IF NOT EXISTS record_batches(
                id TEXT PRIMARY KEY, provider TEXT NOT NULL, receipt TEXT NOT NULL,
                raw_sha TEXT NOT NULL REFERENCES payloads(sha), rows INTEGER NOT NULL);
            CREATE TABLE IF NOT EXISTS data_records(
                provider TEXT NOT NULL, instrument_id TEXT NOT NULL, kind TEXT NOT NULL,
                metric TEXT NOT NULL, effective_on TEXT NOT NULL,
                revision INTEGER NOT NULL, published_at TEXT NOT NULL, available_at TEXT NOT NULL,
                received_at TEXT NOT NULL, value REAL, unit TEXT NOT NULL, source_id TEXT NOT NULL,
                batch_id TEXT NOT NULL REFERENCES record_batches(id), row_sha TEXT NOT NULL,
                PRIMARY KEY(provider,instrument_id,kind,metric,effective_on,revision));
            CREATE INDEX IF NOT EXISTS record_query ON data_records(provider,kind,instrument_id,effective_on,available_at,received_at);
            CREATE INDEX IF NOT EXISTS record_batch_lookup ON data_records(batch_id);
            CREATE INDEX IF NOT EXISTS record_effective_lookup ON data_records(provider,kind,effective_on,instrument_id);
            """)

    def ingest(self,provider,data):
        provider=identifier(provider)
        received=utc()
        try:
            rows=normalize(data,received)
            raw_sha=digest(data)
            bid=digest(canonical({"provider":provider,"raw_sha":raw_sha,"schema":2}).encode())
            added=0
            with closing(self.w.connect()) as db, db:
                db.execute("BEGIN IMMEDIATE")
                previous=db.execute("SELECT * FROM record_batches WHERE id=?",(bid,)).fetchone()
                if previous:
                    stored=db.execute("SELECT body FROM payloads WHERE sha=?",(raw_sha,)).fetchone()
                    if stored is None or digest(stored[0])!=raw_sha:
                        raise ValueError("Existing batch payload checksum mismatch")
                    return {"batch":bid,"added":0,"duplicates":len(rows),"received_at":previous["receipt"]}
                self.w._put(db,data)
                db.execute("INSERT INTO record_batches VALUES(?,?,?,?,?)",(bid,provider,received,raw_sha,len(rows)))
                # One set-based lookup for the batch, rather than one SQL
                # round trip per row. The transaction fences concurrent writers.
                db.execute("""CREATE TEMP TABLE incoming_keys(
                    instrument_id TEXT,kind TEXT,metric TEXT,effective_on TEXT,
                    PRIMARY KEY(instrument_id,kind,metric,effective_on)) WITHOUT ROWID""")
                keys={(r["instrument_id"],r["kind"],r["metric"],r["effective_on"]) for r in rows}
                db.executemany("INSERT INTO incoming_keys VALUES(?,?,?,?)",sorted(keys))
                from collections import defaultdict
                previous_by_key=defaultdict(list)
                for p in db.execute("""SELECT r.instrument_id,r.kind,r.metric,r.effective_on,
                    r.revision,r.available_at,r.row_sha,r.unit FROM incoming_keys k
                    JOIN data_records r ON r.provider=? AND r.instrument_id=k.instrument_id
                    AND r.kind=k.kind AND r.metric=k.metric AND r.effective_on=k.effective_on""",(provider,)):
                    previous_by_key[tuple(p[k] for k in ("instrument_id","kind","metric","effective_on"))].append(dict(p))
                inserts=[]
                for r in sorted(rows,key=lambda x:(x["instrument_id"],x["kind"],x["metric"],x["effective_on"],x["revision"])):
                    h=digest(canonical(r).encode())
                    key=tuple(r[k] for k in ("instrument_id","kind","metric","effective_on"))
                    prior=previous_by_key[key]
                    duplicate=next((p for p in prior if p["revision"]==r["revision"]),None)
                    if duplicate:
                        if duplicate["row_sha"]!=h:
                            raise ValueError("Immutable revision conflict")
                        continue
                    for p in prior:
                        if p["unit"]!=r["unit"] or (p["revision"]<r["revision"] and p["available_at"]>r["available_at"]) or (p["revision"]>r["revision"] and p["available_at"]<r["available_at"]):
                            raise ValueError("Revision order or unit conflict")
                    inserts.append((provider,*key,r["revision"],r["published_at"],r["available_at"],received,
                                    r["value"],r["unit"],r["source_id"],bid,h))
                    prior.append({"revision":r["revision"],"available_at":r["available_at"],
                                  "row_sha":h,"unit":r["unit"]})
                db.executemany("INSERT INTO data_records VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?)",inserts)
                added=len(inserts)
            return {"batch":bid,"added":added,"duplicates":len(rows)-added,"received_at":received}
        except (ValueError,TypeError,OverflowError) as exc:
            self.w.failure("records:"+provider,provider,type(exc).__name__,data)
            raise

    def asof(self,provider,cutoff,*,mode="observed",archive_cutoff=None,kind=None,
             start=None,end=None,instruments=None,_connection=None):
        """Latest available revision for each logical observation.

        Observed mode enforces actual receipt <= cutoff. Reconstruction mode
        allows later receipt but requires a separately bounded archive cutoff.
        """
        provider=identifier(provider)
        cutoff=utc(cutoff)
        if mode not in {"observed","reconstructed"}:
            raise ValueError("Invalid evidence mode")
        if mode=="reconstructed" and archive_cutoff is None:
            raise ValueError("Explicit archive cutoff required")
        receipt=cutoff if mode=="observed" else utc(archive_cutoff)
        if cutoff>utc() or receipt>utc() or receipt<cutoff:
            raise ValueError("Invalid or future cutoff")
        max_day=pd.Timestamp(cutoff).tz_convert("America/New_York").date().isoformat()
        where=["provider=?","available_at<=?","received_at<=?","effective_on<=?"]
        args=[provider,cutoff,receipt,max_day]
        if kind is not None:
            if kind not in KINDS: raise ValueError("Invalid kind")
            where.append("kind=?");args.append(kind)
        for op,v in ((">=",start),("<=",end)):
            if v is not None:
                where.append("effective_on"+op+"?");args.append(date.fromisoformat(v).isoformat())
        if instruments is not None:
            ids=sorted(set(identifier(x) for x in instruments))
            if not ids or len(ids)>500: raise ValueError("Invalid instrument scope")
            where.append("instrument_id IN ("+",".join("?" for _ in ids)+")");args.extend(ids)
        sql="""WITH ranked AS (
            SELECT *,ROW_NUMBER() OVER(PARTITION BY instrument_id,kind,metric,effective_on
                ORDER BY revision DESC) AS rank FROM data_records WHERE """+" AND ".join(where)+"""
            ) SELECT ranked.*,b.provider AS batch_provider,b.receipt AS batch_receipt
            FROM ranked LEFT JOIN record_batches b ON ranked.batch_id=b.id
            WHERE rank=1 ORDER BY instrument_id,kind,metric,effective_on"""
        if _connection is None:
            with closing(self.w.connect()) as db:
                f=pd.read_sql_query(sql,db,params=args)
        else:
            f=pd.read_sql_query(sql,_connection,params=args)
        # Verify selected records before they reach downstream features. The
        # batch-level audit independently checks the original bytes and receipt.
        for r in f.to_dict("records"):
            if r["provider"]!=r["batch_provider"] or r["received_at"]!=r["batch_receipt"] or not r["published_at"]<=r["available_at"]<=r["received_at"]:
                raise ValueError("Selected record receipt lineage mismatch")
            row={k:r[k] for k in COLUMNS}
            if pd.isna(row["value"]):
                row["value"]=None
            if digest(canonical(row).encode())!=r["row_sha"]:
                raise ValueError("Selected record checksum mismatch")
        return f.drop(columns=["rank","batch_provider","batch_receipt"])

    def verify(self):
        n=0
        with closing(self.w.connect()) as db:
            if db.execute("PRAGMA foreign_key_check").fetchone() is not None:
                raise ValueError("Record foreign key violation")
            for r in db.execute("""SELECT r.*,b.provider AS batch_provider,b.receipt AS batch_receipt
                                   FROM data_records r JOIN record_batches b ON b.id=r.batch_id"""):
                if r["provider"]!=r["batch_provider"] or r["received_at"]!=r["batch_receipt"] or not r["published_at"]<=r["available_at"]<=r["received_at"]:
                    raise ValueError("Record receipt lineage mismatch")
                row={k:r[k] for k in COLUMNS}
                if digest(canonical(row).encode())!=r["row_sha"]:
                    raise ValueError("Record checksum mismatch")
                n+=1
            for b in db.execute("SELECT * FROM record_batches"):
                body=db.execute("SELECT body FROM payloads WHERE sha=?",(b["raw_sha"],)).fetchone()
                if body is None or digest(body[0])!=b["raw_sha"]:
                    raise ValueError("Record batch checksum mismatch")
                if digest(canonical({"provider":b["provider"],"raw_sha":b["raw_sha"],"schema":2}).encode())!=b["id"]:
                    raise ValueError("Record batch manifest mismatch")
                rows=normalize(body[0],b["receipt"])
                if len(rows)!=b["rows"]:
                    raise ValueError("Record batch row count mismatch")
                for row in rows:
                    key=tuple(row[k] for k in ("instrument_id","kind","metric","effective_on","revision"))
                    actual=db.execute("""SELECT row_sha,received_at FROM data_records WHERE provider=?
                        AND instrument_id=? AND kind=? AND metric=? AND effective_on=? AND revision=?""",
                        (b["provider"],*key)).fetchone()
                    if actual is None or actual["row_sha"]!=digest(canonical(row).encode()) or actual["received_at"]>b["receipt"]:
                        raise ValueError("Record batch lineage mismatch")
        return {"records":n,"integrity":"ok"}
