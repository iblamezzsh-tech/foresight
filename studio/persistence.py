"""Durable job intents; never replay an interrupted scientific write automatically."""
from contextlib import contextmanager
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sqlite3
import tempfile
import uuid


def now():
    return datetime.now(timezone.utc).isoformat()


def atomic_json(path,data):
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    fd,tmp=tempfile.mkstemp(dir=path.parent,prefix=".staging-")
    try:
        with os.fdopen(fd,"w",encoding="utf-8") as stream:
            json.dump(data,stream,allow_nan=False,ensure_ascii=True)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp,path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


class WorkspaceLock:
    """OS-released advisory lock; one supervisor per managed workspace."""
    def __init__(self,path):
        self.path=Path(path)
    def __enter__(self):
        self.path.parent.mkdir(parents=True,exist_ok=True)
        self.file=self.path.open("a+b")
        try:
            self.file.seek(0,2)
            if self.file.tell()==0:
                self.file.write(b"0")
                self.file.flush()
            self.file.seek(0)
            if os.name=="nt":
                import msvcrt
                msvcrt.locking(self.file.fileno(),msvcrt.LK_NBLCK,1)
            else:
                import fcntl
                fcntl.flock(self.file,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except OSError:
            self.file.close()
            raise RuntimeError("Workspace is already in use")
        return self
    def __exit__(self,*exc):
        self.file.close()


class Jobs:
    def __init__(self,root):
        self.root=Path(root).resolve()
        self.root.mkdir(parents=True,exist_ok=True)
        self.path=self.root/"studio-jobs.sqlite"
        with self.db() as db:
            db.execute("""CREATE TABLE IF NOT EXISTS jobs(
                id TEXT PRIMARY KEY, request_id TEXT UNIQUE NOT NULL, kind TEXT NOT NULL,
                args TEXT NOT NULL, state TEXT NOT NULL, created TEXT NOT NULL,
                started TEXT, ended TEXT, detail TEXT)""")
            db.execute("PRAGMA user_version=1")
            # A previous supervisor may have died during a write. Require
            # operator reconciliation, never infer success from a stale PID.
            db.execute("UPDATE jobs SET state='interrupted',ended=?,detail=? WHERE state='running'",
                       (now(),"Supervisor ended during execution; inspect artifacts before retrying"))
            db.execute("UPDATE jobs SET state='cancelled',ended=?,detail=? WHERE state='queued'",
                       (now(),"Previous session closed before execution; resubmit explicitly"))
    @contextmanager
    def db(self):
        db=sqlite3.connect(self.path,timeout=5)
        db.row_factory=sqlite3.Row
        try:
            with db:
                yield db
        finally:
            db.close()
    def submit(self,request_id,kind,args):
        if not isinstance(request_id,str) or len(request_id)>80 or not request_id:
            raise ValueError("Invalid request identity")
        encoded=json.dumps(args,sort_keys=True,allow_nan=False)
        with self.db() as db:
            db.execute("BEGIN IMMEDIATE")
            old=db.execute("SELECT * FROM jobs WHERE request_id=?",(request_id,)).fetchone()
            if old:
                if old["kind"]!=kind or old["args"]!=encoded:
                    raise ValueError("Request identity reused with different intent")
                return old["id"]
            if db.execute("SELECT COUNT(*) FROM jobs WHERE state='queued'").fetchone()[0]>=20:
                raise ValueError("Queue capacity reached")
            job=uuid.uuid4().hex
            db.execute("INSERT INTO jobs VALUES (?,?,?,?,?,?,NULL,NULL,NULL)",
                       (job,request_id,kind,encoded,"queued",now()))
            return job
    def next(self):
        with self.db() as db:
            row=db.execute("SELECT * FROM jobs WHERE state='queued' ORDER BY rowid LIMIT 1").fetchone()
            return dict(row) if row else None
    def start(self,job):
        with self.db() as db:
            changed=db.execute("UPDATE jobs SET state='running',started=? WHERE id=? AND state='queued'",
                               (now(),job)).rowcount
            if changed!=1:
                raise RuntimeError("Invalid job transition")
    def finish(self,job,state,detail):
        if state not in ("completed","failed","interrupted"):
            raise ValueError("Invalid terminal state")
        with self.db() as db:
            changed=db.execute("UPDATE jobs SET state=?,ended=?,detail=? WHERE id=? AND state='running'",
                               (state,now(),detail[:2000],job)).rowcount
            if changed!=1:
                raise RuntimeError("Invalid job transition")
    def cancel(self,job):
        with self.db() as db:
            return db.execute("UPDATE jobs SET state='cancelled',ended=? WHERE id=? AND state='queued'",
                              (now(),job)).rowcount==1
    def rows(self):
        with self.db() as db:
            return [dict(row) for row in db.execute(
                "SELECT id,kind,state,created,started,ended,detail FROM jobs ORDER BY rowid DESC LIMIT 60")]
