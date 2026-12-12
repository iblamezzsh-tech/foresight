"""Local Data Intelligence maintenance, durable per-instrument checkpoints.

Runs only when explicitly invoked, no implicit cloud jobs or trading actions.
A SQLite lease prevents overlapping maintenance workers from advancing state.
"""
from __future__ import annotations

from contextlib import closing
from datetime import date,timedelta
import math
import time
import uuid

import pandas as pd

from .data_intelligence import utc,canonical,digest
from .data_records import RecordStore,identifier
from .data_capture import capture_market,PROVIDER
from .sessions import latest_completed,sessions

MAX_CATCHUP=90
LEASE_SECONDS=1800


def _setup(w):
    with closing(w.connect()) as db, db:
        db.executescript("""
        CREATE TABLE IF NOT EXISTS data_maintenance(
            job TEXT PRIMARY KEY, config_sha TEXT NOT NULL,
            checkpoint TEXT, last_success TEXT, last_attempt TEXT,
            failures INTEGER NOT NULL DEFAULT 0, retry_after TEXT,
            error TEXT, owner TEXT, lease_until TEXT);
        CREATE TABLE IF NOT EXISTS data_maintenance_log(
            id INTEGER PRIMARY KEY, job TEXT NOT NULL,
            at TEXT NOT NULL, status TEXT NOT NULL, detail TEXT NOT NULL);
        CREATE INDEX IF NOT EXISTS maintenance_log_job ON data_maintenance_log(job,id);
        """)


def _config(plan):
    if not isinstance(plan,dict) or set(plan)-{"mapping","start","end","start_by_ticker","lookback_sessions","max_catchup_sessions","refresh_hours"}:
        raise ValueError("Invalid maintenance plan")
    mapping=plan.get("mapping")
    if not isinstance(mapping,dict) or not mapping or len(mapping)>100 or len(set(mapping.values()))!=len(mapping):
        raise ValueError("Provide one-to-one instrument mapping")
    mapping={identifier(t):identifier(i) for t,i in mapping.items()}
    if any(t!=t.upper() or t.startswith("CTX:") for t in mapping):
        raise ValueError("Invalid ticker mapping")
    start=date.fromisoformat(plan["start"]).isoformat()
    look=plan.get("lookback_sessions",5)
    limit=plan.get("max_catchup_sessions",30)
    if type(look) is not int or type(limit) is not int or not 1<=look<=20 or not 1<=limit<=MAX_CATCHUP:
        raise ValueError("Invalid catchup/lookback limits")
    refresh=plan.get("refresh_hours",24)
    if type(refresh) not in (int,float) or not math.isfinite(refresh) or not 0<refresh<=168:
        raise ValueError("Invalid refresh_hours")
    starts=plan.get("start_by_ticker",{})
    if not isinstance(starts,dict) or set(starts)-set(mapping):
        raise ValueError("Invalid per-ticker start declarations")
    for value in starts.values():
        if not isinstance(value,str) or date.fromisoformat(value).isoformat()!=value or value<start:
            raise ValueError("Per-ticker start must be on or after plan start")
    if "end" in plan:
        end=date.fromisoformat(plan["end"]).isoformat()
        if end<max([start,*starts.values()]):
            raise ValueError("Plan end precedes an instrument start")
    return mapping,start,look,limit


def _target(plan,latest):
    end=plan.get("end",latest)
    if end>latest:
        raise ValueError("Plan end exceeds latest completed session")
    days=sessions(plan["start"],end)
    if not len(days):
        raise ValueError("No completed sessions in plan")
    return days[-1].date().isoformat()


def _claim(w,job,config_sha,owner,force):
    now=utc()
    expires=utc(pd.Timestamp(now)+pd.Timedelta(seconds=LEASE_SECONDS))
    with closing(w.connect()) as db, db:
        db.execute("BEGIN IMMEDIATE")
        db.execute("INSERT OR IGNORE INTO data_maintenance(job,config_sha) VALUES(?,?)",(job,config_sha))
        row=dict(db.execute("SELECT * FROM data_maintenance WHERE job=?",(job,)).fetchone())
        if row["config_sha"]!=config_sha:
            raise ValueError("Maintenance identity changed; use a new stable instrument ID or deliberate migration")
        if row["lease_until"] and row["lease_until"]>now:
            return None,"busy"
        if not force and row["retry_after"] and row["retry_after"]>now:
            return None,"backoff"
        db.execute("UPDATE data_maintenance SET owner=?,lease_until=?,last_attempt=? WHERE job=?",
                   (owner,expires,now,job))
        return row,None


def _finish(w,job,owner,status,checkpoint=None,error=None,detail=None):
    now=utc()
    with closing(w.connect()) as db, db:
        db.execute("BEGIN IMMEDIATE")
        row=db.execute("SELECT * FROM data_maintenance WHERE job=?",(job,)).fetchone()
        if row is None or row["owner"]!=owner or row["lease_until"]<now:
            raise RuntimeError("Maintenance lease lost; checkpoint not advanced")
        if status=="success":
            db.execute("""UPDATE data_maintenance SET checkpoint=?,last_success=?,failures=0,
                retry_after=NULL,error=NULL,owner=NULL,lease_until=NULL WHERE job=?""",(checkpoint,now,job))
        elif status=="up_to_date":
            db.execute("UPDATE data_maintenance SET owner=NULL,lease_until=NULL WHERE job=?",(job,))
        else:
            failures=row["failures"]+1
            retry=utc(pd.Timestamp(now)+pd.Timedelta(seconds=min(3600,30*2**min(failures-1,7))))
            db.execute("""UPDATE data_maintenance SET failures=?,retry_after=?,error=?,
                owner=NULL,lease_until=NULL WHERE job=?""",(failures,retry,error,job))
        db.execute("INSERT INTO data_maintenance_log(job,at,status,detail) VALUES(?,?,?,?)",
                   (job,now,status,canonical(detail or {})))


def maintain(w,plan,*,force=False):
    mapping,start,look,limit=_config(plan)
    _setup(w)
    latest=latest_completed().date().isoformat()
    end=_target(plan,latest)
    all_sessions=[d.date().isoformat() for d in sessions(start,end)]
    results=[]
    import bisect
    for ticker,instrument in sorted(mapping.items()):
        job="market:"+instrument
        instrument_start=plan.get("start_by_ticker",{}).get(ticker,start)
        available=all_sessions[bisect.bisect_left(all_sessions,instrument_start):]
        if not available:
            results.append({"job":job,"status":"failed","reason":"no_applicable_sessions"});continue
        config_sha=digest(canonical({"provider":PROVIDER,"ticker":ticker,"instrument":instrument,"start":instrument_start}).encode())
        owner=uuid.uuid4().hex
        claimed=False
        try:
            state,skip=_claim(w,job,config_sha,owner,force)
            if skip:
                results.append({"job":job,"status":skip});continue
            claimed=True
            checkpoint=state["checkpoint"]
            next_idx=bisect.bisect_right(available,checkpoint) if checkpoint else 0
            stale=(end==latest and (not state["last_success"] or
                (pd.Timestamp(utc())-pd.Timestamp(state["last_success"])).total_seconds()>plan.get("refresh_hours",24)*3600))
            if next_idx>=len(available) and not force and not state["failures"] and not stale:
                _finish(w,job,owner,"up_to_date")
                results.append({"job":job,"status":"up_to_date","checkpoint":checkpoint});continue
            hi=min(len(available)-1,next_idx+limit-1)
            lo=max(0,min(next_idx,len(available)-1)-look)
            request_start,request_end=available[lo],available[hi]
            result=capture_market(w,{ticker:instrument},start=request_start,end=request_end)
            advanced=max(request_end,checkpoint or request_end)
            _finish(w,job,owner,"success",checkpoint=advanced,detail={
                "start":request_start,"end":request_end,"snapshot":result["snapshot"],"added":result["added"]})
            results.append({"job":job,"status":"success","checkpoint":advanced,"remaining_sessions":len(available)-hi-1,
                            "added":result["added"],"snapshot":result["snapshot"]})
        except Exception as exc:
            if claimed:
                try:
                    _finish(w,job,owner,"failed",error=type(exc).__name__)
                except RuntimeError:
                    pass
            results.append({"job":job,"status":"failed","reason":type(exc).__name__})
    return {"latest_completed":latest,"target_session":end,"scope":"live" if end==latest else "historical","complete":all(x["status"] in {"success","up_to_date"} and not x.get("remaining_sessions",0) for x in results),
            "jobs":results}


def monitor(w,plan=None):
    _setup(w)
    now=utc()
    latest=latest_completed().date().isoformat()
    day=latest
    if plan is not None:
        mapping,*_=_config(plan)
        day=_target(plan,latest)
    RecordStore(w)
    with closing(w.connect()) as db:
        db.execute("BEGIN")
        states=[dict(x) for x in db.execute("SELECT * FROM data_maintenance ORDER BY job")]
        recent=[dict(x) for x in db.execute("SELECT job,at,status,detail FROM data_maintenance_log ORDER BY id DESC LIMIT 100")]
        for x in recent:x["detail"]=__import__("json").loads(x["detail"])
        counts=[dict(x) for x in db.execute("""SELECT provider,kind,COUNT(*) AS records,
            COUNT(value) AS present_values,MAX(effective_on) AS latest_effective,MAX(received_at) AS last_receipt
            FROM data_records GROUP BY provider,kind ORDER BY provider,kind""")]
        alerts=[]
        for s in states:
            if plan is not None and s["job"] not in {"market:"+i for i in mapping.values()}:
                s.pop("owner",None)
                continue
            if not s["checkpoint"] or s["checkpoint"]<day:alerts.append({"job":s["job"],"reason":"checkpoint_lag"})
            if s["failures"]:alerts.append({"job":s["job"],"reason":"collection_failures","count":s["failures"]})
            if day==latest and (not s["last_success"] or (pd.Timestamp(now)-pd.Timestamp(s["last_success"])).total_seconds()>(plan or {}).get("refresh_hours",24)*3600):
                alerts.append({"job":s["job"],"reason":"stale_capture"})
            if s["owner"] and s["lease_until"]<=now:alerts.append({"job":s["job"],"reason":"expired_lease"})
            s.pop("owner",None)
        coverage={}
        if plan is not None:
            mapping,start,*_=_config(plan)
            known={s["job"]:s for s in states}
            for ticker,instrument in mapping.items():
                job="market:"+instrument
                if job not in known:alerts.append({"job":job,"reason":"job_not_started"})
                # A null revision supersedes its earlier non-null value.
                latest=db.execute("""SELECT effective_on,value FROM data_records WHERE provider=?
                    AND instrument_id=? AND kind='price' AND metric='close' AND effective_on<=?
                    ORDER BY effective_on DESC,revision DESC LIMIT 1""",(PROVIDER,instrument,day)).fetchone()
                actual=latest["effective_on"] if latest is not None and latest["value"] is not None else None
                if actual!=day:alerts.append({"job":job,"reason":"missing_latest_close","latest":actual})
                first=plan.get("start_by_ticker",{}).get(ticker,start)
                wanted={d.date().isoformat() for d in sessions(first,day)}
                actual_days={r["effective_on"] for r in db.execute("""WITH ranked AS (
                    SELECT effective_on,value,ROW_NUMBER() OVER(PARTITION BY effective_on ORDER BY revision DESC) AS n
                    FROM data_records WHERE provider=? AND instrument_id=? AND kind='price' AND metric='close'
                    AND effective_on>=? AND effective_on<=?) SELECT effective_on FROM ranked WHERE n=1 AND value IS NOT NULL""",
                    (PROVIDER,instrument,first,day))}
                missing=len(wanted-actual_days)
                coverage[ticker]={"expected":len(wanted),"present":len(wanted&actual_days),"missing":missing,
                                  "fraction":len(wanted&actual_days)/len(wanted) if wanted else None}
                if not wanted or missing or actual_days-wanted:
                    alerts.append({"job":job,"reason":"session_coverage_incomplete","missing":missing})
                failure=db.execute("SELECT MAX(observed_at) FROM failures WHERE dataset=? AND provider='yfinance'",
                                   ("capture-market:"+ticker,)).fetchone()[0]
                success=known.get(job,{}).get("last_success")
                if failure and (not success or failure>=success):
                    alerts.append({"job":job,"reason":"provider_failure_since_success"})
        else:
            alerts.append({"reason":"no_expected_universe_supplied"})
        return {"at":now,"latest_completed":latest,"target_session":day,"scope":"live" if day==latest else "historical",
                "healthy":not alerts,"source_certification":"not_independently_verified","alerts":alerts,"jobs":states,
                "records":counts,"coverage":coverage,"recent_runs":recent}


def run_cycles(w,plan,*,cycles=1,interval_seconds=300,force=False):
    if type(cycles) is not int or not 1<=cycles<=10000 or not math.isfinite(interval_seconds) or not 30<=interval_seconds<=86400:
        raise ValueError("Invalid maintenance cycle settings")
    for n in range(cycles):
        result=maintain(w,plan,force=force)
        yield result
        if n+1<cycles:time.sleep(interval_seconds)
