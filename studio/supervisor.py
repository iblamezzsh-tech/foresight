"""Single workspace supervisor. UI never imports numerical libraries.

Private inherited stdio protocol; no listening TCP socket or shell execution.
One mutating worker at a time. Disconnect stops admission and drains current job.
"""
from __future__ import annotations
import argparse
import json
import math
import os
from pathlib import Path
from queue import Queue,Empty
import subprocess
import sys
from threading import Thread
import time

from .contracts import command,decode,wire,MAX_MESSAGE,interpreter,RESEARCH_KINDS
from .persistence import Jobs,WorkspaceLock,atomic_json
from .resources import admission,measure,worker_env


def project_forecast(row, model_id):
    """Bounded, provenance-preserving projection; never recompute weights."""
    result={k:row.get(k) for k in ("symbol","target_session","p_up","expected_return","status")}
    reasons=row.get("abstention_reasons")
    result["abstention_reasons"]=[r[:80] for r in reasons[:8] if isinstance(r,str)] if isinstance(reasons,list) else []
    result["abstention_reasons_truncated"]=isinstance(reasons,list) and len(reasons)>8
    roles=row.get("contribution_roles")
    eligible=("neural_world","factor","deep","transfer","information_v2")
    known=("reference",*eligible,"event","earnings","filing","headline")
    result["contributions"]=[]
    if isinstance(roles,dict) and roles.get("model_id")==model_id and isinstance(roles.get("arms"),dict):
        arms=roles["arms"]
        valid="reference" in arms and not (set(arms)-set(known))
        for name in known:
            if name not in arms:
                continue
            arm=arms[name]
            if not isinstance(arm,dict):
                valid=False
                break
            weight,role=arm.get("effective_weight"),arm.get("role")
            expected=("reference",) if name=="reference" else (
                ("cognitive_input","diagnostic_shadow") if name in eligible else ("diagnostic_shadow",))
            if (type(weight) not in (float,int) or not math.isfinite(weight) or not 0<=weight<=1
                or role not in expected or (role=="diagnostic_shadow" and weight!=0)):
                valid=False
                break
            result["contributions"].append({"expert":name,"role":role,"weight":weight})
        if not valid or not math.isclose(sum(a["weight"] for a in result["contributions"]),1.,abs_tol=1e-9):
            result["contributions"]=[]
    cognitive=row.get("cognitive_core")
    policy=cognitive.get("policy") if isinstance(cognitive,dict) else None
    result["cognitive_policy"]=policy[:80] if isinstance(policy,str) else None
    return result

def project(state):
    f=state.get("forecast") or {}
    sources=state["sources"]
    ledger=sources["ledger"].get("counts",{})
    registry=sources["registry"]
    return {"generated_at":state["generated_at"],"model":state["selected_model"],
            "origin":f.get("as_of"),"target_status":f.get("target_status"),
            "forecast_count":f.get("total"),"abstentions":f.get("abstentions"),
            "sources":[{"name":k,"status":v["status"]} for k,v in sources.items()],
            "modules":[{"name":k,"status":v["status"]} for k,v in state["modules"].items()],
            "forecasts":[project_forecast(x,state["selected_model"]) for x in f.get("rows",[])[:100]],
            "models":[{k:x.get(k) for k in ("model_id","version","horizon","historical_evidence")}
                      for x in registry.get("models",[])[:100]],
            "ledger":{"status":sources["ledger"]["status"],"settled":ledger.get("settled"),"total":ledger.get("total"),
                      "cohort":{k:(sources["ledger"].get("cohort") or {}).get(k) for k in ("recorded","expected","missing","unexpected","mismatched")},
                      "brier":ledger.get("brier"),"matured_unsettled":ledger.get("matured_unsettled")},
            "alerts":state["alerts"][:20],"checks":[{"id":k,"outcome":v["outcome"],"action":v["action"]}
              for k,v in state.get("operations",{}).get("checks",{}).items()],
            "incidents":[{"key":x["key"],"occurrences":x["occurrences"],"opened_at":x["opened_at"]}
                         for x in state.get("operations",{}).get("incidents",[])[:30]],
            "research_only":True}


def snapshot_loop(root,output,stop,refresh):
    # The existing Command Center is the authoritative read model. The
    # desktop never calculates its own forecast probabilities.
    report=root/"reports/latest.json"
    ledger=root/"ledger.sqlite"
    registry=root/"models"
    try:
        from foresight.command_center import snapshot
        from foresight.command_center_ops import Store
        store=Store(root/"monitor.sqlite",{"studio_workspace":str(root)})
    except Exception as exc:
        output.put({"type":"monitor_error","message":type(exc).__name__})
        return
    while not stop.is_set():
        try:
            state=snapshot(report,registry,ledger)
            state["operations"]=store.record(state)
            output.put({"type":"snapshot","data":project(state)})
        except Exception as exc:
            output.put({"type":"monitor_error","message":type(exc).__name__})
        refresh.wait(20)
        refresh.clear()


def receive(queue):
    while True:
        raw=sys.stdin.buffer.readline(MAX_MESSAGE+2)
        if not raw:
            queue.put(None)
            return
        if len(raw)>MAX_MESSAGE or not raw.endswith(b"\n"):
            queue.put(None)
            return
        try:
            queue.put(decode(raw),timeout=2)
        except Exception:
            queue.put(None)
            return


def publish(root,kind,directory):
    if kind in RESEARCH_KINDS:
        from foresight.command_center import _decode,_read,_report,MAX_REPORT
        result=_decode(_read(directory/"stdout.log",MAX_REPORT))
        if not isinstance(result,dict):
            raise ValueError("Invalid native research receipt")
        atomic_json(directory/"result.json",result)
        if kind=="autonomous":
            status=result.get("status")
            if status not in ("recorded","already_recorded","outside_origin_window"):
                raise ValueError("Autonomous cycle did not complete: "+str(status)[:80])
            if status=="recorded":
                report=_report(result["forecast"])
                report["studio_provenance"]={"job_id":directory.name,"operation":kind,"source":"native_engine"}
                atomic_json(root/"reports/latest.json",report)
            return "Native autonomous status: "+status
        if kind=="warehouse_forecast":
            report=_report(result)
            report["studio_provenance"]={"job_id":directory.name,"operation":kind,"source":"native_engine"}
            atomic_json(root/"reports/latest.json",report)
        if kind=="warehouse_export":
            if not (directory/"snapshot.csv").is_file() or not (directory/"snapshot.csv.manifest.json").is_file():
                raise ValueError("Native snapshot export or manifest missing")
            if result.get("kind") not in ("prices","events","vintages"):
                raise ValueError("Native snapshot kind missing")
            return "Warehouse "+result["kind"]+" snapshot; "+str(result.get("dataset",""))[:64]
        if kind=="warehouse_verify":
            if result.get("integrity")!="ok":
                raise ValueError("Native warehouse verification failed; see result.json")
            return "Warehouse verified: "+str(result.get("snapshots","unknown"))+" snapshots; "+str(result.get("payloads","unknown"))+" payloads"
        if kind=="warehouse_health":
            return "Warehouse: "+str(result.get("snapshot_count","unknown"))+" snapshots; integrity "+str(result.get("integrity","unknown"))[:80]
        if kind=="compare":
            detail="Native comparison: passed="+str(result.get("passed"))+"; rows="+str(result.get("rows","unknown"))
            for key,label in (("champion_metrics","Reference"),("challenger_metrics","Candidate")):
                metrics=result.get(key)
                if isinstance(metrics,dict) and type(metrics.get("brier")) in (float,int):
                    detail+="; "+label+" Brier="+format(metrics["brier"],".6f")
            return detail+"; "+str(result.get("reason","see result.json"))[:100]
        return "Native result.json available"
    if kind not in ("train","forecast","record"):
        if kind in ("demo","market") and not (directory/"prices.csv").is_file():
            raise ValueError("Native command did not produce a dataset")
        return
    from foresight.command_center import read_report
    path=directory/("report.jsonl" if kind=="train" else "stdout.log")
    report=read_report(path)
    if kind=="record" and not isinstance(report.get("ledger"),dict):
        raise ValueError("Native recording receipt is missing; inspect job output and ledger before retrying")
    report["studio_provenance"]={"job_id":directory.name,"operation":kind,
                                 "source":"native_engine"}
    atomic_json(root/"reports/latest.json",report)


def run(root):
    from threading import Event
    root=Path(root).resolve()
    root.mkdir(parents=True,exist_ok=True)
    with WorkspaceLock(root/".supervisor.lock"):
        # Refuse startup while an orphaned native writer still holds its lease.
        with WorkspaceLock(root/".native-writer.lock"):
            jobs=Jobs(root)
        (root/"models").mkdir(exist_ok=True)
        (root/"jobs").mkdir(exist_ok=True)
        incoming=Queue(maxsize=64)
        outgoing=Queue(maxsize=8)
        stop=Event()
        refresh=Event()
        # Monitor queue bounded: the UI cannot induce unbounded memory growth.
        reader=Thread(target=receive,args=(incoming,),daemon=True)
        reader.start()
        monitor=Thread(target=snapshot_loop,args=(root,outgoing,stop,refresh),daemon=True)
        monitor.start()
        closing=False
        active=None
        connected=True
        last=0
        def emit(message):
            nonlocal connected,closing
            if not connected:
                return
            try:
                sys.stdout.buffer.write(wire(message))
                sys.stdout.buffer.flush()
            except (BrokenPipeError,OSError):
                connected=False
                closing=True
        emit({"type":"ready"})
        try:
            while True:
                for _ in range(8):
                    try:
                        msg=incoming.get_nowait()
                    except Empty:
                        break
                    if msg is None:
                        closing=True
                        break
                    req=msg.get("id")
                    try:
                        action=msg.get("action")
                        if action=="prepare_update":
                            if closing or active or jobs.next():
                                emit({"type":"update_busy","id":req})
                            else:
                                closing=True
                                emit({"type":"update_ready","id":req})
                                break
                        elif action=="shutdown":
                            if active:
                                raise ValueError("Running job must finish before normal shutdown")
                            closing=True
                        elif closing:
                            raise ValueError("Supervisor is closing")
                        elif action=="submit":
                            kind,args=msg.get("kind"),msg.get("args")
                            command(root,kind,args,root/"jobs"/"validation")
                            job=jobs.submit(req,kind,args)
                            emit({"type":"ack","id":req,"job":job})
                        elif action=="cancel":
                            if not jobs.cancel(msg.get("job")):
                                raise ValueError("Only queued jobs can be cancelled safely")
                        else:
                            raise ValueError("Unknown action")
                    except (ValueError,TypeError,OSError,RuntimeError) as exc:
                        emit({"type":"error","id":req,"message":str(exc)[:300]})
                if active and active["proc"].poll() is not None:
                    a=active
                    active=None
                    for stream in a["streams"]:
                        stream.close()
                    try:
                        if a["proc"].returncode!=0:
                            raise ValueError("Native process failed; inspect job stderr")
                        detail=publish(root,a["kind"],a["directory"])
                        jobs.finish(a["id"],"completed",detail or str(a["directory"].relative_to(root)))
                        refresh.set()
                    except Exception as exc:
                        jobs.finish(a["id"],"failed",str(exc)[:300])
                if closing and not active:
                    break
                if not closing and not active:
                    row=jobs.next()
                    if row and not admission(row["kind"],measure(root)):
                        directory=root/"jobs"/row["id"]
                        jobs.start(row["id"])
                        streams=[]
                        try:
                            directory.mkdir(exist_ok=False)
                            cmd=command(root,row["kind"],json.loads(row["args"]),directory,materialize=True)
                            streams=[(directory/"stdout.log").open("xb"),(directory/"stderr.log").open("xb")]
                            # Run the native CLI under its independent writer lease.
                            cmd=[interpreter(),"-u","-m","studio.native_worker","--workspace",str(root),"--job",row["id"],"--",*cmd[4:]]
                            proc=subprocess.Popen(cmd,stdin=subprocess.DEVNULL,stdout=streams[0],stderr=streams[1],
                                  cwd=root,env=worker_env(root),shell=False,
                                  creationflags=subprocess.CREATE_NO_WINDOW if os.name=="nt" else 0)
                            active={"proc":proc,"id":row["id"],"kind":row["kind"],"directory":directory,"streams":streams}
                        except Exception as exc:
                            for stream in streams:
                                stream.close()
                            jobs.finish(row["id"],"failed",type(exc).__name__)
                while True:
                    try:
                        emit(outgoing.get_nowait())
                    except Empty:
                        break
                if time.monotonic()-last>=1:
                    metrics=measure(root)
                    pending=jobs.next()
                    emit({"type":"status","jobs":jobs.rows(),"active":active["id"] if active else None,
                          "resources":metrics,"waiting":admission(pending["kind"],metrics) if pending else None})
                    last=time.monotonic()
                time.sleep(.10)
        finally:
            stop.set()
            refresh.set()
            # Unexpected supervisor errors do not mark running writes as done.
            # If possible drain the child before releasing the workspace lock.
            if active:
                active["proc"].wait()
                for stream in active["streams"]:
                    stream.close()
            monitor.join(timeout=3)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--workspace",required=True)
    run(p.parse_args().workspace)


if __name__=="__main__":
    main()
