"""Versioned local contracts. No arbitrary executable, shell or CLI arguments."""
from __future__ import annotations
from datetime import date, datetime
import json
from pathlib import Path
import re
from .persistence import atomic_json
import sys

from . import PROTOCOL

MAX_MESSAGE = 256 * 1024
RESEARCH_KINDS = {"warehouse_import","warehouse_market","warehouse_export","warehouse_health","warehouse_verify","warehouse_forecast","autonomous","compare","review_baselines","review_experts"}
KINDS = {"demo", "market", "train", "forecast", "record", "settle"} | RESEARCH_KINDS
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


def dataset_name(value):
    if not isinstance(value,str) or not re.fullmatch(r"[A-Za-z][A-Za-z0-9_.-]{0,63}",value):
        raise ValueError("Invalid dataset identifier")
    return value


def model_id(value):
    if not isinstance(value,str) or not MODEL.fullmatch(value):
        raise ValueError("Invalid model ID")
    return value


def symbols_arg(value):
    if not isinstance(value,list) or not 1<=len(value)<=30 or len(set(map(str,value)))!=len(value) or any(
        not isinstance(s,str) or not SYMBOL.fullmatch(s) for s in value):
        raise ValueError("Choose 1–30 distinct valid ticker symbols")
    return value


def cutoff_arg(value):
    if not isinstance(value,str) or len(value)>40:
        raise ValueError("Explicit ISO timestamp with timezone required")
    stamp=datetime.fromisoformat(value.replace("Z","+00:00"))
    if stamp.tzinfo is None:
        raise ValueError("Explicit timezone required")
    return value


def managed_research(root,kind,args,directory,materialize=False):
    """Only typed intents; no arbitrary user config, provider arguments or paths."""
    fields={
        "warehouse_import":{"dataset","kind","file"}, "warehouse_market":{"dataset","symbols","start","end"},
        "warehouse_export":{"dataset","cutoff"}, "warehouse_health":set(), "warehouse_verify":set(),
        "warehouse_forecast":{"dataset","events","model","cutoff"},
        "autonomous":{"dataset","model","symbols","start","confirm","continual_research"},
        "compare":{"champion","challenger","start","end"},
        "review_baselines":{"model","start","end"}, "review_experts":{"model","start","end"}}
    if set(args)-fields[kind]:
        raise ValueError("Unexpected research job argument")
    warehouse=root/"warehouse.sqlite"
    registry=root/"models"
    ledger=root/"ledger.sqlite"
    # Database sidecars and report targets are managed paths as well.
    for target in (warehouse,Path(str(warehouse)+"-wal"),Path(str(warehouse)+"-shm"),
                   ledger,Path(str(ledger)+"-wal"),Path(str(ledger)+"-shm"),registry,directory):
        if not target.resolve().is_relative_to(root):
            raise ValueError("Managed research path outside workspace")
    prefix=[interpreter(),"-u","-m","foresight"]
    base=prefix+["data","--db",str(warehouse)]
    if kind=="warehouse_import":
        name=dataset_name(args.get("dataset"))
        typ=args.get("kind")
        if typ not in ("prices","events","vintages"):
            raise ValueError("Invalid dataset kind")
        return base+["import",name,"--kind",typ,"--provider","studio_user_csv","--file",input_file(root,args.get("file"))]
    if kind=="warehouse_market":
        name=dataset_name(args.get("dataset"))
        start,end=iso_day(args.get("start")),iso_day(args.get("end"))
        if start>=end:
            raise ValueError("Start must precede end")
        return base+["market",name,"--symbols",*symbols_arg(args.get("symbols")),"--start",start,"--end",end]
    if kind in ("warehouse_health","warehouse_verify"):
        return base+[kind.split("_")[1]]
    if kind=="warehouse_export":
        return base+["export",dataset_name(args.get("dataset")),"--cutoff",cutoff_arg(args.get("cutoff")),"--out",str(directory/"snapshot.csv")]
    if kind=="warehouse_forecast":
        events=args.get("events",[])
        if not isinstance(events,list) or len(events)>10:
            raise ValueError("Choose at most ten event datasets")
        return base+["forecast","--registry",str(registry),"--model-id",model_id(args.get("model")),
                     "--prices",dataset_name(args.get("dataset")),"--events",*map(dataset_name,events),
                     "--cutoff",cutoff_arg(args.get("cutoff"))]
    if kind=="autonomous":
        if args.get("confirm") is not True:
            raise ValueError("Explicit confirmation required for one autonomous research cycle")
        name=dataset_name(args.get("dataset"))
        cfg={"registry":str(registry),"ledger":str(ledger),"warehouse":str(warehouse),
             "model_id":model_id(args.get("model")),"price_dataset":name,
             "jobs":[{"dataset":name,"adapter":"market","args":{"symbols":symbols_arg(args.get("symbols")),
                       "start":iso_day(args.get("start")),"end":"latest_completed"},"refresh_hours":0}],
             "event_datasets":[],"max_age_hours":24,"continual_research":False}
        if "continual_research" in args and type(args["continual_research"]) is not bool:
            raise ValueError("Continual research must be a boolean")
        if args.get("continual_research"):
            cfg["continual_research"]={"output_dir":str(directory/"continual-research")}
        config=directory/"autonomous.json"
        if materialize:
            atomic_json(config,cfg)
        return prefix+["autonomous","--config",str(config),"--cycles","1"]
    if not ledger.is_file():
        raise ValueError("Existing prospective ledger required")
    start,end=iso_day(args.get("start")),iso_day(args.get("end"))
    if start<"2026-01-01" or start>end:
        raise ValueError("Use an ordered prospective review window after the consumed 2025 benchmark")
    if kind=="compare":
        a,b=model_id(args.get("champion")),model_id(args.get("challenger"))
        if a==b:
            raise ValueError("Select two distinct models")
        return prefix+["compare","--ledger",str(ledger),"--champion",a,"--challenger",b,"--start",start,"--end",end]
    return prefix+[kind.replace("_","-"),"--registry",str(registry),"--ledger",str(ledger),
                   "--model-id",model_id(args.get("model")),"--start",start,"--end",end]


def command(root, kind, args, directory, *, materialize=False):
    """Compile a typed intent into the existing Foresight CLI."""
    if kind not in KINDS or not isinstance(args, dict):
        raise ValueError("Unknown job")
    root = root.resolve()
    if kind in RESEARCH_KINDS:
        return managed_research(root,kind,args,directory,materialize)
    allowed = {"demo":set(), "market":{"symbols","start","end"},
               "train":{"prices","holdout_start"}, "forecast":{"prices","model"},
               "record":{"prices","model","confirm"}, "settle":{"prices"}}[kind]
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
