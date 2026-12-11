"""Version-independent launcher anchored in the first installed runtime.

Updates install into a fresh slot; the original bootstrap and workspace are
never replaced. Only a signed staged installer can be executed. No automatic
rollback of research data or scientific writes; candidates must retain schema
compatibility. A probe runs against a disposable workspace.
"""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time
import uuid

from . import VERSION
from .persistence import atomic_json,WorkspaceLock
from .updater import staged,version_tuple

UPDATE_EXIT=42
SLOT=re.compile(r"\d+\.\d+\.\d+(?:--\d+--[a-f0-9]{12})?")


def runtime(root,slot):
    if not isinstance(slot,str) or not SLOT.fullmatch(slot):
        raise ValueError("Invalid runtime slot")
    versions=(root/"versions").resolve()
    path=(versions/slot).resolve()
    if path.parent!=versions:
        raise ValueError("Runtime outside version directory")
    exe=path/"python.exe"
    if not exe.is_file():
        raise ValueError("Installed runtime missing")
    return exe


def read_state(root,initial):
    path=root/"active-runtime.json"
    if not path.exists():
        runtime(root,initial)
        state={"active":initial,"previous":None,"pending":None,"blocked_sequence":0}
        atomic_json(path,state)
        return state
    state=json.loads(path.read_text(encoding="utf-8"))
    if set(state)!={"active","previous","pending","blocked_sequence"}:
        raise ValueError("Invalid launcher state")
    try:
        runtime(root,state["active"])
    except ValueError:
        if state["previous"] is None:
            raise
        runtime(root,state["previous"])
        state["active"]=state["previous"]
        state["previous"]=None
        save(root,state)
    if state["pending"] is not None:
        pending=state["pending"]
        if set(pending)!={"slot","sequence"} or not SLOT.fullmatch(pending["slot"]) or type(pending["sequence"]) is not int:
            raise ValueError("Invalid pending runtime")
        # Interrupted activation never becomes active implicitly.
        state["blocked_sequence"]=max(state["blocked_sequence"],pending["sequence"])
        state["pending"]=None
        atomic_json(path,state)
    return state


def save(root,state):
    atomic_json(root/"active-runtime.json",state)


def clean_env():
    env=os.environ.copy()
    for key in ("PYTHONPATH","PYTHONHOME","FORESIGHT_RELEASE_TOKEN","FORESIGHT_MANAGED_LAUNCH"):
        env.pop(key,None)
    env["PYTHONUTF8"]="1"
    return env


def spawn(exe,args,env=None,**kwargs):
    return subprocess.Popen([str(exe),*args],cwd=exe.parent,env=env or clean_env(),
                            shell=False,creationflags=subprocess.CREATE_NO_WINDOW if os.name=="nt" else 0,**kwargs)


def probe(exe):
    with tempfile.TemporaryDirectory(prefix="foresight-probe-") as temp:
        env=clean_env()
        env["QT_QPA_PLATFORM"]="offscreen"
        env["FORESIGHT_DISABLE_UPDATES"]="1"
        with open(Path(temp)/"probe.log","wb") as log:
            proc=spawn(exe,["-I","-m","studio","--smoke","--workspace",str(Path(temp)/"workspace")],
                       env=env,stdout=log,stderr=log)
            try:
                if proc.wait(timeout=100)!=0:
                    raise RuntimeError("Candidate desktop probe failed")
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
                raise RuntimeError("Candidate desktop probe timed out")


def installed_version(slot):
    return slot.split("--",1)[0]


def prepare(root,state):
    # The launcher is deliberately older than the current UI. Compare staged
    # release against the active slot, not the bootstrap's own version.
    update=staged(root/"updates",installed=installed_version(state["active"]))
    sequence=update["sequence"]
    if sequence<=state["blocked_sequence"]:
        raise ValueError("This failed release is blocked; a newer signed release is required")
    version=update["version"]
    if version_tuple(version)<=version_tuple(installed_version(state["active"])):
        raise ValueError("Release is not newer than active runtime")
    slot=version+"--"+str(sequence)+"--"+uuid.uuid4().hex[:12]
    dest=root/"versions"/slot
    state["pending"]={"slot":slot,"sequence":sequence}
    save(root,state)
    # Reverify immediately before execution while holding the staging lock.
    try:
        with WorkspaceLock(root/"updates"/".update.lock"):
            current=staged(root/"updates",installed=installed_version(state["active"]))
            if current!=update:
                raise ValueError("Staged release changed")
            installer=Path(current["path"])
            proc=spawn(installer,["/VERYSILENT","/SUPPRESSMSGBOXES","/NORESTART","/NOCANCEL",
                                  "/STUDIOUPDATE=1","/DIR="+str(dest)],
                       stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
            # Do not kill a partially executing installer on timeout.
            if proc.wait()!=0:
                raise RuntimeError("Installer failed")
        exe=runtime(root,slot)
        probe(exe)
        return slot
    except Exception:
        state["blocked_sequence"]=max(state["blocked_sequence"],sequence)
        state["pending"]=None
        save(root,state)
        raise


def launch(root,slot,workspace,health=None):
    exe=runtime(root,slot)
    env=clean_env()
    env["FORESIGHT_MANAGED_LAUNCH"]="1"
    # Environment-only credential is explicitly retained for updater, not native worker.
    if "FORESIGHT_RELEASE_TOKEN" in os.environ:
        env["FORESIGHT_RELEASE_TOKEN"]=os.environ["FORESIGHT_RELEASE_TOKEN"]
    args=["-I","-m","studio","--workspace",str(workspace)]
    if health:
        args+=["--launch-health",str(health)]
    return spawn(exe,args,env=env,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)


def notify(root,message):
    atomic_json(root/"launch-status.json",{"message":message})


def run(root,initial,workspace):
    root=Path(root).resolve()
    workspace=Path(workspace).resolve()
    root.mkdir(parents=True,exist_ok=True)
    with WorkspaceLock(root/".launcher.lock"):
        # No second launch while an older/unmanaged UI or orphaned native worker
        # still owns the workspace. Never hold these leases during launch.
        with WorkspaceLock(workspace/".supervisor.lock"), WorkspaceLock(workspace/".native-writer.lock"):
            state=read_state(root,initial)
        while True:
            proc=launch(root,state["active"],workspace)
            code=proc.wait()
            if code!=UPDATE_EXIT:
                return code
            # UI has exited only after supervisor drained. No updates while a
            # foreign supervisor or native worker owns the same workspace.
            trial=None
            try:
                with WorkspaceLock(workspace/".supervisor.lock"),WorkspaceLock(workspace/".native-writer.lock"):
                    slot=prepare(root,state)
                health=root/("health-"+uuid.uuid4().hex+".json")
                trial=launch(root,slot,workspace,health)
                deadline=time.monotonic()+90
                healthy=False
                while time.monotonic()<deadline and trial.poll() is None:
                    if health.is_file():
                        try:
                            data=json.loads(health.read_text())
                            healthy=data=={"version":installed_version(slot),"ready":True}
                        except (OSError,ValueError):
                            pass
                        if healthy:
                            break
                    time.sleep(.2)
                if not healthy:
                    # Trial cannot submit work before receiving activation ack.
                    if trial.poll() is None:
                        trial.terminate()
                        trial.wait(timeout=30)
                    raise RuntimeError("New runtime did not pass startup health check")
                state["previous"]=state["active"]
                state["active"]=slot
                state["pending"]=None
                save(root,state)
                atomic_json(health.with_suffix(".ack"),{"active":True})
                notify(root,"Updated to "+installed_version(slot))
                code=trial.wait()
                health.unlink(missing_ok=True)
                health.with_suffix(".ack").unlink(missing_ok=True)
                if code!=UPDATE_EXIT:
                    return code
                # Re-enter current version; it will discover the next update.
            except Exception as exc:
                if trial is not None and trial.poll() is None and state.get("pending"):
                    trial.terminate()
                    trial.wait(timeout=30)
                pending=state.get("pending")
                if pending:
                    state["blocked_sequence"]=max(state["blocked_sequence"],pending["sequence"])
                    state["pending"]=None
                    save(root,state)
                notify(root,"Update failed; previous runtime retained ("+type(exc).__name__+")")
                # Refuse to overlap a surviving candidate/native process.
                try:
                    with WorkspaceLock(workspace/".supervisor.lock"),WorkspaceLock(workspace/".native-writer.lock"):
                        pass
                except RuntimeError:
                    return 1


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--root",type=Path,default=Path(sys.prefix).resolve().parent.parent)
    p.add_argument("--initial",default=VERSION)
    p.add_argument("--workspace",type=Path)
    a=p.parse_args()
    try:
        return run(a.root,a.initial,a.workspace or a.root/"workspace")
    except Exception as exc:
        notify(a.root,"Launcher error: "+type(exc).__name__)
        if os.name=="nt":
            import ctypes
            ctypes.windll.user32.MessageBoxW(None,"Studio could not start. Close any previous Studio window and inspect launch-status.json.","Foresight Studio",0x10)
        return 1


if __name__=="__main__":
    raise SystemExit(main())
