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
    mp = sub.add_parser("macro-panel")
    mp.add_argument("dataset")
    for flag in ("cutoff","start","end","out"):
        mp.add_argument("--"+flag,required=True)
    ff = sub.add_parser("financial-facts")
    ff.add_argument("dataset")
    ff.add_argument("--cutoff",required=True)
    ff.add_argument("--out",required=True)
    cm=sub.add_parser("capture-market")
    cm.add_argument("--mapping",required=True,help="JSON ticker-to-stable-ID mapping")
    cm.add_argument("--start")
    cm.add_argument("--end")
    ri=sub.add_parser("records-import")
    ri.add_argument("--provider",required=True)
    ri.add_argument("--file",required=True)
    rq=sub.add_parser("records-asof")
    rq.add_argument("--provider",required=True)
    rq.add_argument("--cutoff",required=True)
    rq.add_argument("--mode",choices=["observed","reconstructed"],default="observed")
    rq.add_argument("--archive-cutoff")
    rq.add_argument("--out",required=True)
    fp=sub.add_parser("features",aliases=["build"])
    fp.add_argument("--provider")
    fp.add_argument("--instruments",nargs="+")
    fp.add_argument("--macro-instruments",nargs="*",default=[])
    fp.add_argument("--start")
    fp.add_argument("--end")
    fp.add_argument("--mode",choices=["observed","reconstructed"],default="observed")
    fp.add_argument("--archive-cutoff")
    fp.add_argument("--delay-minutes",type=int,default=60)
    fp.add_argument("--price-policy",choices=["conservative","raw_total_return"],default="conservative")
    fp.add_argument("--providers",help="JSON mapping of feature domains to provider IDs")
    fp.add_argument("--out",required=True)
    fp.add_argument("--plan",help="Native maintenance plan for versioned price dataset")
    fp.add_argument("--cutoff",help="Explicit archive cutoff with timezone")
    fp.add_argument("--dataset-kind",choices=["historical","live","prospective"],default="historical")
    fp.add_argument("--validation-start")
    fp.add_argument("--max-age-hours",type=float,default=24)
    rc=sub.add_parser("records-compare")
    for flag in ("left","right","cutoff","out"):
        rc.add_argument("--"+flag,required=True)
    rc.add_argument("--kind",default="price")
    rc.add_argument("--metric",default="close")
    rc.add_argument("--mode",choices=["observed","reconstructed"],default="observed")
    rc.add_argument("--archive-cutoff")
    rc.add_argument("--start")
    rc.add_argument("--end")
    rc.add_argument("--rtol",type=float,default=.005)
    rc.add_argument("--atol",type=float,default=0)
    rc.add_argument("--expected-keys",help="CSV instrument_id,effective_on for explicit coverage")
    mo=sub.add_parser("data-monitor",aliases=["status"])
    mo.add_argument("--plan")
    ma=sub.add_parser("maintain",aliases=["bootstrap","update"])
    ma.add_argument("--plan",required=True)
    ma.add_argument("--cycles",type=int,default=1)
    ma.add_argument("--interval-seconds",type=float,default=300)
    ma.add_argument("--force",action="store_true")
    n=sub.add_parser("news")
    n.add_argument("--archive",required=True,help="Existing information capture SQLite archive")
    n.add_argument("--universe",required=True,help="JSON universe with explicit aliases")
    vld=sub.add_parser("validate")
    vld.add_argument("--dataset-dir",help="Also verify candidate dataset manifest and files")
    sub.add_parser("doctor")
    sub.add_parser("records-verify")
    sub.add_parser("health")
    sub.add_parser("verify")
    b = sub.add_parser("backup")
    b.add_argument("--out",required=True)
    sy = sub.add_parser("sync")
    sy.add_argument("--plan",required=True)
    sy.add_argument("--force",action="store_true")
    fc = sub.add_parser("forecast")
    fc.add_argument("--registry",default="artifacts/registry")
    fc.add_argument("--model-id",required=True)
    fc.add_argument("--prices",required=True)
    fc.add_argument("--events",nargs="*",default=[])
    fc.add_argument("--cutoff",required=True)
    fc.add_argument("--research-dir")
    fc.add_argument("--pit-config")
    fc.add_argument("--max-age-hours",type=float,default=24)
    r = sub.add_parser("reconcile")
    r.add_argument("--left", required=True)
    r.add_argument("--right", required=True)
    r.add_argument("--tolerance", type=float, default=.005)
    args = p.parse_args(argv)
    requested=args.command
    args.command={"bootstrap":"maintain","update":"maintain","status":"data-monitor","build":"features"}.get(requested,requested)
    try:
        if args.command=="news":
            from .information_capture import collect
            if Path(args.archive).resolve()==Path(args.db).resolve():
                raise ValueError("Use the existing information archive path, not the market warehouse")
            rows=collect(args.archive,json.loads(Path(args.universe).read_text()),yahoo=True)
            complete=bool(rows) and all(r["status"]=="ok" for r in rows)
            print(json.dumps({"complete":complete,"jobs":rows,"coverage":"not_certified",
                              "purpose":"contextual_research_only"},indent=2,allow_nan=False))
            if not complete: p.exit(1,"News coverage incomplete or unverified\n")
            return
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
        elif args.command in ("macro-panel","financial-facts"):
            from .data_intelligence import macro_panel,digest,canonical
            if args.command=="macro-panel":
                from .sessions import sessions
                result,data=w.snapshot(args.dataset,args.cutoff)
                if result["kind"]!="vintages" or args.end>pd.Timestamp(result["cutoff"]).date().isoformat():
                    raise ValueError("Invalid vintage dataset or reconstruction bounds")
                days=[x.date().isoformat() for x in sessions(args.start,args.end)]
                if not days:
                    raise ValueError("No sessions requested")
                f=macro_panel(pd.read_csv(io.BytesIO(data)),days)
                evidence="provider_reported_historical_reconstruction_not_observed_time"
            else:
                from .financial_data import financial_facts
                from .sessions import latest_completed
                result,data=w.raw_snapshot(args.dataset,args.cutoff)
                if result["provider"]!="SEC" or result["spec"].get("raw_format")!="provider_json":
                    raise ValueError("Expected SEC companyfacts snapshot")
                payload=json.loads(data)
                f=financial_facts(result["spec"]["symbol"],payload["companyfacts"])
                day=latest_completed(pd.Timestamp(result["cutoff"])).date().isoformat()
                f=f.loc[f.available_on<=day]
                evidence="as_filed_date_proxy_not_exact_release_time"
            data=csv_bytes(f)
            result.update(rows=len(f),export_sha=digest(data),evidence=evidence)
            atomic_write(args.out,data)
            atomic_write(args.out+".manifest.json",(canonical(result)+"\n").encode())
        elif args.command in ("maintain","data-monitor"):
            from .data_operations import monitor,run_cycles
            plan=json.loads(Path(args.plan).read_text()) if args.plan else None
            if args.command=="data-monitor":
                result=monitor(w,plan)
                if requested=="status" and not result["healthy"]:
                    print(json.dumps(result,indent=2,allow_nan=False))
                    p.exit(1,"Data status unhealthy or incomplete\n")
            else:
                for result in run_cycles(w,plan,cycles=args.cycles,interval_seconds=args.interval_seconds,force=args.force):
                    print(json.dumps(result,indent=2,allow_nan=False),flush=True)
                if not result["complete"]:
                    p.exit(1,"Data maintenance incomplete\n")
                return
        elif requested=="build" and args.plan:
            from .data_dataset import build_dataset
            if not args.cutoff:
                raise ValueError("Explicit --cutoff required with --plan")
            if any(x is not None for x in (args.provider,args.instruments,args.start,args.end,args.archive_cutoff,args.providers)) or args.macro_instruments:
                raise ValueError("Use either native --plan or legacy feature arguments")
            result=build_dataset(w,json.loads(Path(args.plan).read_text()),args.cutoff,args.out,
                kind=args.dataset_kind,validation_start=args.validation_start,max_age_hours=args.max_age_hours)
        elif args.command=="capture-market":
            from .data_capture import capture_market
            result=capture_market(w,json.loads(Path(args.mapping).read_text()),start=args.start,end=args.end)
        elif args.command in ("records-import","records-asof","records-verify","records-compare","features"):
            from .data_records import RecordStore
            from .data_intelligence import canonical,digest
            store=RecordStore(w)
            if args.command=="records-import":
                result=store.ingest(args.provider,Path(args.file).read_bytes())
            elif args.command=="records-verify":
                result=store.verify()
            else:
                if args.command=="records-asof":
                    f=store.asof(args.provider,args.cutoff,mode=args.mode,archive_cutoff=args.archive_cutoff)
                    result={"mode":args.mode,"cutoff":args.cutoff,"archive_cutoff":args.archive_cutoff,
                            "rows":len(f),"source_certification":"not_independently_verified"}
                elif args.command=="records-compare":
                    from .data_quality import compare
                    expected=None
                    if args.expected_keys:
                        expected=pd.read_csv(args.expected_keys,dtype=str,keep_default_na=False)[["instrument_id","effective_on"]].values.tolist()
                    f,result=compare(store,args.left,args.right,args.cutoff,kind=args.kind,metric=args.metric,
                        mode=args.mode,archive_cutoff=args.archive_cutoff,start=args.start,end=args.end,
                        rtol=args.rtol,atol=args.atol,expected_keys=expected)
                else:
                    if not all((args.provider,args.instruments,args.start,args.end)) or args.plan:
                        raise ValueError("Feature export requires --provider, --instruments, --start, --end")
                    from .data_features import feature_panel,quality_gate
                    f,result=feature_panel(store,args.provider,args.instruments,args.start,args.end,
                        mode=args.mode,archive_cutoff=args.archive_cutoff,delay_minutes=args.delay_minutes,
                        macro_instruments=args.macro_instruments,price_policy=args.price_policy,
                        providers=json.loads(Path(args.providers).read_text()) if args.providers else None)
                    result["quality_gate"]=quality_gate(f,result)
                    if requested=="build":
                        # Candidate export only; never implicitly alter a saved-model contract.
                        result["feature_schema"]=list(f.columns)
                        result["missing_values"]={k:int(v) for k,v in f.isna().sum().items()}
                        result["dataset_kind"]="candidate_feature_export"
                        result["labels_included"]=False
                        result["created_at"]=__import__("foresight.data_intelligence",fromlist=["utc"]).utc()
                data=csv_bytes(f)
                result["export_sha"]=digest(data)
                if requested=="build":
                    result["dataset_id"]=digest(canonical({k:v for k,v in result.items() if k!="created_at"}).encode())
                atomic_write(args.out,data)
                atomic_write(args.out+".manifest.json",(canonical(result)+"\n").encode())
                if requested=="build" and not result["quality_gate"]["passed"]:
                    print(json.dumps(result,indent=2,allow_nan=False))
                    p.exit(1,"Candidate feature export did not pass existing quality gates\n")
        elif args.command in ("validate","doctor"):
            from .data_records import RecordStore
            import os
            result={"warehouse":w.verify(),"records":RecordStore(w).verify()}
            if args.command=="validate" and args.dataset_dir:
                from .data_dataset import validate_dataset
                result["dataset"]=validate_dataset(args.dataset_dir)
            if args.command=="doctor":
                result["health"]=w.health()
                result["provider_configuration"]={"FRED_API_KEY":"configured" if os.environ.get("FRED_API_KEY","").strip() else "blocked",
                    "SEC_USER_AGENT":"configured" if "@" in os.environ.get("SEC_USER_AGENT","") else "blocked",
                    "yahoo":"not_smoke_tested"}
        elif args.command == "health":
            result = w.health()
        elif args.command == "verify":
            result = w.verify()
        elif args.command == "backup":
            result = w.backup(args.out)
        elif args.command == "sync":
            from .data_pipeline import sync
            result = sync(w,json.loads(Path(args.plan).read_text()),args.force)
            if not result["complete"]:
                print(json.dumps(result,indent=2,allow_nan=False))
                p.exit(1,"One or more collection jobs failed\n")
        elif args.command == "forecast":
            from .data_pipeline import forecast
            result = forecast(w,args.registry,args.model_id,args.prices,args.events,
                              args.cutoff,args.max_age_hours,args.research_dir,json.loads(Path(args.pit_config).read_text()) if args.pit_config else None)
        else:
            result = reconcile_prices(args.left,args.right,args.tolerance)
        print(json.dumps(result,indent=2,allow_nan=False))
    except (ValueError,RuntimeError,OSError) as exc:
        p.exit(1,"Data Intelligence: "+str(exc)+"\n")
