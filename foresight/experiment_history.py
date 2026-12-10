"""Shared local holdout-consumption ledger (one DB per project)."""
import sqlite3
import os
from datetime import datetime,timezone
import uuid
from pathlib import Path
from contextlib import closing

def reserve(path,bundle):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with closing(sqlite3.connect(path,timeout=30)) as db, db:
        db.execute("CREATE TABLE IF NOT EXISTS experiments(model_id TEXT PRIMARY KEY,horizon INTEGER NOT NULL,start TEXT NOT NULL,end TEXT NOT NULL)")
        db.execute("CREATE TRIGGER IF NOT EXISTS immutable_exp_update BEFORE UPDATE ON experiments BEGIN SELECT RAISE(ABORT,'immutable'); END")
        db.execute("CREATE TRIGGER IF NOT EXISTS immutable_exp_delete BEFORE DELETE ON experiments BEGIN SELECT RAISE(ABORT,'immutable'); END")
        db.execute("BEGIN IMMEDIATE")
        overlap=(bundle["holdout_start"]<="2026-11-30" and bundle["holdout_end"]>="2019-01-01")
        _attempt_schema(db)
        overlap=overlap or db.execute("SELECT 1 FROM benchmark_attempts WHERE start<=? AND end>=? LIMIT 1",(bundle["holdout_end"],bundle["holdout_start"])).fetchone() is not None
        overlap=overlap or db.execute("SELECT 1 FROM experiments WHERE start<=? AND end>=? LIMIT 1",
                         (bundle["holdout_end"],bundle["holdout_start"])).fetchone() is not None
        prev=db.execute("SELECT horizon,start,end FROM experiments WHERE model_id=?",(bundle["model_id"],)).fetchone()
        scope=(bundle["horizon"],bundle["holdout_start"],bundle["holdout_end"])
        if prev is not None:
            if prev!=scope:raise ValueError("Experiment identity conflict")
            return False
        db.execute("INSERT INTO experiments VALUES(?,?,?,?)",(bundle["model_id"],*scope))
        return not overlap

def _attempt_schema(db):
    db.execute("CREATE TABLE IF NOT EXISTS benchmark_attempts(id TEXT PRIMARY KEY, recipe TEXT NOT NULL, start TEXT NOT NULL,end TEXT NOT NULL,created_at TEXT NOT NULL,scope TEXT NOT NULL)")
    db.execute("CREATE TRIGGER IF NOT EXISTS immutable_attempt_update BEFORE UPDATE ON benchmark_attempts BEGIN SELECT RAISE(ABORT,'immutable'); END")
    db.execute("CREATE TRIGGER IF NOT EXISTS immutable_attempt_delete BEFORE DELETE ON benchmark_attempts BEGIN SELECT RAISE(ABORT,'immutable'); END")

def audit_attempt(recipe,start,end,path=None):
    """Register evaluation exposure before scoring, including failed runs."""
    import pandas as pd
    start=pd.Timestamp(start).date().isoformat();end=pd.Timestamp(end).date().isoformat()
    if end<start:raise ValueError("Invalid experiment span")
    path=Path(path or os.environ.get("FORESIGHT_EXPERIMENT_DB","artifacts/experiments.sqlite"))
    path.parent.mkdir(parents=True,exist_ok=True)
    ident=uuid.uuid4().hex
    with closing(sqlite3.connect(path,timeout=30)) as db, db:
        _attempt_schema(db);db.execute("BEGIN IMMEDIATE")
        prior=db.execute("SELECT COUNT(*) FROM benchmark_attempts WHERE start<=? AND end>=?",(end,start)).fetchone()[0]
        db.execute("INSERT INTO benchmark_attempts VALUES(?,?,?,?,?,?)",(ident,recipe,start,end,datetime.now(timezone.utc).isoformat(),"retrospective_exploratory"))
    return {"attempt":ident,"prior_overlapping_attempts":prior,"scope":"retrospective_exploratory","shared":bool(os.environ.get("FORESIGHT_EXPERIMENT_DB"))}
