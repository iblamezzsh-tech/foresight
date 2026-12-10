"""Data Intelligence command group; legacy research commands stay intact."""
import argparse
import io
import json
from pathlib import Path

import pandas as pd

from .data_intelligence import Warehouse, atomic_write, csv_bytes, vintage_asof, reconcile_prices
from .data_providers import collect_market, collect_alfred, collect_sec, MACRO_SERIES


def main(argv=None):
    p = argparse.ArgumentParser(prog="foresight data")
    p.add_argument("--db", default="data/warehouse.sqlite")
    sub = p.add_subparsers(dest="command", required=True)
    imp = sub.add_parser("import")
    imp.add_argument("dataset")
    imp.add_argument("--kind", choices=["prices", "events", "vintages"], required=True)
    imp.add_argument("--provider", required=True)
    imp.add_argument("--file", required=True)
    imp.add_argument("--spec", help="JSON coverage and source metadata file")
    m = sub.add_parser("market")
    m.add_argument("dataset")
    m.add_argument("--symbols", nargs="+", required=True)
    m.add_argument("--start", required=True)
    m.add_argument("--end", required=True, help="Inclusive last completed session")
    a = sub.add_parser("alfred")
    a.add_argument("dataset")
    a.add_argument("--series", nargs="+", default=list(MACRO_SERIES))
    for flag in ("start", "end", "vintage-start", "vintage-end"):
        a.add_argument("--"+flag, required=True)
    s = sub.add_parser("sec")
    s.add_argument("dataset")
    s.add_argument("--symbol", required=True)
    s.add_argument("--cik", type=int, required=True)
    e = sub.add_parser("export")
    e.add_argument("dataset")
    e.add_argument("--cutoff", required=True, help="ISO timestamp with timezone")
    e.add_argument("--out", required=True)
    e.add_argument("--max-age-hours", type=float)
    v = sub.add_parser("vintage")
    v.add_argument("dataset")
    v.add_argument("--cutoff", required=True, help="Observed snapshot cutoff, ISO timezone")
    v.add_argument("--day", required=True, help="Historical reconstruction date")
    v.add_argument("--out", required=True)
    sub.add_parser("health")
    r = sub.add_parser("reconcile")
    r.add_argument("--left", required=True)
    r.add_argument("--right", required=True)
    r.add_argument("--tolerance", type=float, default=.005)
    args = p.parse_args(argv)
    try:
        w = Warehouse(args.db)
        if args.command == "import":
            spec = json.loads(Path(args.spec).read_text()) if args.spec else {}
            spec["raw_format"] = "user_supplied_csv"
            result = w.ingest(args.dataset,args.kind,args.provider,Path(args.file).read_bytes(),spec=spec)
        elif args.command in ("market","alfred","sec"):
            kind, provider = {"market":("prices","yfinance"),"alfred":("vintages","ALFRED"),
                              "sec":("events","SEC")}[args.command]
            try:
                if args.command == "market":
                    data, raw, spec = collect_market(args.symbols,args.start,args.end)
                elif args.command == "alfred":
                    data, raw, spec = collect_alfred(args.series,args.start,args.end,args.vintage_start,args.vintage_end)
                else:
                    data, raw, spec = collect_sec(args.symbol,args.cik)
            except Exception as exc:
                w.failure(args.dataset,provider,type(exc).__name__)
                raise RuntimeError("Collection failed; see warehouse health") from None
            result = w.ingest(args.dataset,kind,provider,data,raw=raw,spec=spec)
        elif args.command == "export":
            result = w.export(args.dataset,args.cutoff,args.out,max_age_hours=args.max_age_hours)
        elif args.command == "vintage":
            result, data = w.snapshot(args.dataset,args.cutoff)
            if result["kind"] != "vintages":
                raise ValueError("Expected vintage dataset")
            if args.day > pd.Timestamp(result["cutoff"]).date().isoformat():
                raise ValueError("Reconstruction date after snapshot cutoff")
            f = vintage_asof(pd.read_csv(io.BytesIO(data)),args.day)
            from .data_intelligence import digest, canonical
            data = csv_bytes(f)
            result.update(reconstruction_day=args.day,rows=len(f),export_sha=digest(data),
                          evidence="provider_reported_historical_reconstruction_not_observed_time")
            atomic_write(args.out,data)
            atomic_write(args.out+".manifest.json",(canonical(result)+"\n").encode())
        elif args.command == "health":
            result = w.health()
        else:
            result = reconcile_prices(args.left,args.right,args.tolerance)
        print(json.dumps(result,indent=2,allow_nan=False))
    except (ValueError,RuntimeError,OSError) as exc:
        p.exit(1,"Data Intelligence: "+str(exc)+"\n")
