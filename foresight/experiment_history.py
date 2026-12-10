"""Shared local holdout-consumption ledger (one DB per project)."""
import sqlite3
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
        overlap=overlap or db.execute("SELECT 1 FROM experiments WHERE start<=? AND end>=? LIMIT 1",
                         (bundle["holdout_end"],bundle["holdout_start"])).fetchone() is not None
        prev=db.execute("SELECT horizon,start,end FROM experiments WHERE model_id=?",(bundle["model_id"],)).fetchone()
        scope=(bundle["horizon"],bundle["holdout_start"],bundle["holdout_end"])
        if prev is not None:
            if prev!=scope:raise ValueError("Experiment identity conflict")
            return False
        db.execute("INSERT INTO experiments VALUES(?,?,?,?)",(bundle["model_id"],*scope))
        return not overlap
