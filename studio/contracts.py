"""Versioned local contracts. No arbitrary executable, shell or CLI arguments."""
from __future__ import annotations
from datetime import date
import json
from pathlib import Path
import re
import sys

from . import PROTOCOL

MAX_MESSAGE = 256 * 1024
KINDS = {"demo", "market", "train", "forecast", "record", "settle", "autonomous"}
MODEL = re.compile(r"[a-f0-9]{24}")
SYMBOL = re.compile(r"[A-Z][A-Z0-9.=-]{0,15}")


def wire(message):
    raw = json.dumps({"protocol": PROTOCOL, **message}, allow_nan=False,
                     ensure_ascii=True, separators=(",", ":")).encode("ascii")
    if len(raw) > MAX_MESSAGE:
        raise ValueError("Protocol frame too large")
    return raw + b"\n"


def decode(raw):
    if len(raw) > MAX_MESSAGE:
        raise ValueError("Protocol frame too large")
    obj = json.loads(raw)
    if not isinstance(obj, dict) or obj.get("protocol") != PROTOCOL:
        raise ValueError("Incompatible protocol")
    return obj


def interpreter():
    path = Path(sys.executable)
    return str(path.with_name("python.exe")) if path.name.lower() == "pythonw.exe" else str(path)


def input_file(root, name):
    # Only managed workspace inputs; no traversal, device names or external
    # symlink targets. Import trusted data into the workspace before running.
    if not isinstance(name, str) or not name or len(name) > 180:
        raise ValueError("Choose a workspace-relative input file")
    path = Path(name)
    if path.is_absolute() or path.drive or any(p in ("..", ".") for p in path.parts):
        raise ValueError("Input must stay inside workspace")
    target = (root / path).resolve()
    if not target.is_relative_to(root.resolve()) or not target.is_file():
        raise ValueError("Workspace input missing or outside workspace")
    return str(target)


def iso_day(value):
    if not isinstance(value, str) or date.fromisoformat(value).isoformat() != value:
        raise ValueError("Use ISO date YYYY-MM-DD")
    return value


def command(root, kind, args, directory):
    """Compile a typed intent into the existing Foresight CLI."""
    if kind not in KINDS or not isinstance(args, dict):
        raise ValueError("Unknown job")
    allowed = {"demo":set(), "market":{"symbols","start","end"},
               "train":{"prices","holdout_start"}, "forecast":{"prices","model"},
               "record":{"prices","model","confirm"}, "settle":{"prices"}, "autonomous":{"config"}}[kind]
    if set(args)-allowed:
        raise ValueError("Unexpected job argument")
    root = root.resolve()
    # Managed output targets must not resolve outside the workspace.
    for target in (root/"models", root/"ledger.sqlite", root/"reports", directory):
        if not target.resolve().is_relative_to(root):
            raise ValueError("Managed output must stay inside workspace")
    registry = str(root/"models")
    ledger = str(root/"ledger.sqlite")
    prefix = [interpreter(), "-u", "-m", "foresight"]
    if kind == "demo":
        return prefix+["demo","--out",str(directory/"prices.csv")]
    if kind == "market":
        symbols = args.get("symbols",[])
        if not isinstance(symbols,list) or not 1<=len(symbols)<=30 or any(
            not isinstance(s,str) or not SYMBOL.fullmatch(s) for s in symbols):
            raise ValueError("Choose 1–30 valid ticker symbols")
        start,end=iso_day(args.get("start")),iso_day(args.get("end"))
        if start>=end:
            raise ValueError("Start must precede end")
        return prefix+["market","--symbols",*symbols,"--start",start,"--end",end,"--out",str(directory/"prices.csv")]
    if kind == "autonomous":
        # The native config can contain paths/credentials and write contracts.
        # Keep it out of this first managed desktop release; do not bypass its
        # prospective ledger policy by interpreting arbitrary config here.
        raise ValueError("Autonomous configuration is not enabled in managed Studio yet")
    prices=input_file(root,args.get("prices"))
    if kind == "train":
        cmd=prefix+["run","--prices",prices,"--registry",registry,"--horizon","3",
                    "--journal",str(directory/"report.jsonl")]
        if args.get("holdout_start"):
            cmd+=["--holdout-start",iso_day(args["holdout_start"])]
        return cmd
    if kind in ("forecast","record"):
        model=args.get("model")
        if not isinstance(model,str) or not MODEL.fullmatch(model):
            raise ValueError("Invalid model ID")
        cmd=prefix+["forecast","--prices",prices,"--model-id",model,"--registry",registry]
        if kind == "record":
            if args.get("confirm") is not True:
                raise ValueError("Explicit confirmation required to record prospective forecasts")
            cmd+=["--ledger",ledger]
        return cmd
    if not (root/"ledger.sqlite").is_file():
        raise ValueError("Existing prospective ledger required for settlement")
    return prefix+["settle","--prices",prices,"--ledger",ledger]
