"""Native process with an independent workspace writer lease.

A dead supervisor cannot make a new worker overlap an orphaned scientific
write. A late child checks durable intent after taking the lock.
"""
import argparse
from pathlib import Path
import re
import runpy
import sqlite3
import sys

from .persistence import WorkspaceLock


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--workspace",required=True)
    p.add_argument("--job",required=True)
    p.add_argument("native",nargs=argparse.REMAINDER)
    args=p.parse_args()
    if not re.fullmatch(r"[a-f0-9]{32}",args.job) or not args.native or args.native[0]!="--":
        raise ValueError("Invalid native worker invocation")
    root=Path(args.workspace).resolve()
    with WorkspaceLock(root/".native-writer.lock"):
        db=sqlite3.connect((root/"studio-jobs.sqlite").as_uri()+"?mode=ro",uri=True)
        try:
            row=db.execute("SELECT state FROM jobs WHERE id=?",(args.job,)).fetchone()
        finally:
            db.close()
        if row!=("running",):
            raise RuntimeError("Job intent is no longer active")
        sys.argv=["foresight",*args.native[1:]]
        runpy.run_module("foresight",run_name="__main__")


if __name__=="__main__":
    main()
