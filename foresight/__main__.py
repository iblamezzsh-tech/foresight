import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from .core import read_events, read_prices
from .prediction import run_prediction
from .sessions import sessions
from .registry import load
from .engine import predict_saved
from .ledger import record, settle, compare, promote, rollback, monitor
from .sources import market, news, save_csv, sec


def demo():
    rng = np.random.default_rng(42)
    dates = sessions("2019-01-01", "2023-01-01")[:800]
    rows = []
    for symbol in ["DEMO_A", "DEMO_B", "DEMO_C"]:
        returns = rng.normal(0.0003, 0.018, len(dates))
        close = 100 * np.exp(np.cumsum(returns))
        rows.append(pd.DataFrame({"date": dates.strftime("%Y-%m-%d"), "symbol": symbol,
                                  "close": close, "volume": rng.integers(10000, 100000, len(dates))}))
    return pd.concat(rows, ignore_index=True)


def _frozen_forecast(args):
    """Explicitly run the designated unchanged reference in its original runtime."""
    import hashlib
    import os
    import subprocess
    import sys

    root=Path(__file__).resolve().parent.parent
    manifest=json.loads((root/"tests/fixtures/current-reference-manifest.json").read_text())
    mid=manifest["model_id"]
    if args.model_id not in (None,mid):
        raise ValueError("Default reference requires the designated frozen model ID; select an explicit model family for other bundles")
    if args.observed_before or args.pit_config or args.research_dir:
        raise ValueError("Original reference runtime does not support observed-before, PIT or research-dir; refusing to ignore inputs")
    python=args.reference_python or os.environ.get("FORESIGHT_REFERENCE_PYTHON")
    source=args.reference_source or os.environ.get("FORESIGHT_REFERENCE_SOURCE")
    if not python or not source:
        raise ValueError("Frozen reference requires --reference-python and --reference-source (original separate venv and checkout)")
    python=str(Path(python).absolute())  # Do not resolve venv Python symlinks.
    source=Path(source).resolve()
    registry=Path(args.registry).resolve()
    if not Path(python).is_file() or not source.is_dir():
        raise ValueError("Frozen reference interpreter or source checkout is missing")
    artifact=registry/mid/"model.joblib"
    with artifact.open("rb") as fh:
        if hashlib.file_digest(fh,"sha256").hexdigest()!=manifest["artifact_sha256"]:
            raise ValueError("Designated frozen reference checksum differs")

    def checked(command,env=None):
        try:
            return subprocess.run(command,cwd=source,env=env,capture_output=True,
                                  text=True,check=True,timeout=180).stdout
        except (subprocess.CalledProcessError,subprocess.TimeoutExpired) as exc:
            raise RuntimeError("Frozen reference preflight or execution failed; no fallback: "+
                               (str(getattr(exc,"stderr","") or "")[-2500:] or str(exc))) from exc

    if checked(["git","rev-parse","HEAD"]).strip()!=manifest["original_source_commit"]:
        raise ValueError("Frozen reference source commit differs")
    if checked(["git","status","--porcelain","--untracked-files=all"]).strip():
        raise ValueError("Frozen reference source checkout must be clean")

    # Verify all locked package versions in the separate interpreter before
    # deserializing the trusted local artifact. No install, network or refit.
    lock=root/manifest["runtime_lock"]
    verify="""import importlib.metadata as m, pathlib, platform, sys
if platform.python_version()!=sys.argv[2] or sys.prefix==sys.base_prefix or pathlib.Path(sys.prefix).resolve()==pathlib.Path(sys.argv[3]).resolve():
    raise RuntimeError('Original separate Python venv required')
for line in pathlib.Path(sys.argv[1]).read_text().splitlines():
    line=line.strip()
    if line and not line.startswith('#'):
        name,version=line.split('==',1)
        if m.version(name)!=version:raise RuntimeError('Locked dependency mismatch: '+name)
"""
    checked([python,"-I","-c",verify,str(lock),manifest["python"],sys.prefix])
    env=dict(os.environ,FORESIGHT_CHARACTERIZATION_REGISTRY=str(registry))
    golden=root/"tests/reference_characterization.py"
    # Cross-run last-bit reproducibility was not universal. Require the
    # existing strict golden to pass on this very runtime before forecasting.
    check_code="import runpy,sys;sys.path.insert(0,sys.argv[1]);p=sys.argv[2];sys.argv=[p];runpy.run_path(p,run_name='__main__')"
    checked([python,"-I","-c",check_code,str(source),str(golden)],env)
    cli=["forecast","--model-id",mid,"--registry",str(registry),
         "--prices",str(Path(args.prices).resolve())]
    if args.events:cli+=["--events",*[str(Path(p).resolve()) for p in args.events]]
    if args.as_of:cli+=["--as-of",args.as_of]
    if args.ledger:cli+=["--ledger",str(Path(args.ledger).resolve())]
    run_code="import runpy,sys;sys.path.insert(0,sys.argv.pop(1));runpy.run_module('foresight',run_name='__main__')"
    report=json.loads(checked([python,"-I","-c",run_code,str(source),*cli]))
    if report.get("model_id")!=mid:
        raise ValueError("Frozen reference returned a different model ID")
    report["model_family"]="reference"
    report["reference_classification"]=manifest["classification"]
    return report


def main():
    import sys
    if len(sys.argv)>1 and sys.argv[1]=="command-center":
        from .command_center import main as command_center_main
        return command_center_main(sys.argv[2:])
    if len(sys.argv)>1 and sys.argv[1]=="autonomous":
        from .autonomy import main as autonomous_main
        return autonomous_main(sys.argv[2:])
    if len(sys.argv)>1 and sys.argv[1]=="data":
        from .data_cli import main as data_main
        return data_main(sys.argv[2:])
    parser = argparse.ArgumentParser(prog="foresight")
    subs = parser.add_subparsers(dest="command", required=True)
    d = subs.add_parser("demo")
    d.add_argument("--out", required=True)
    m = subs.add_parser("market")
    m.add_argument("--symbols", nargs="+", required=True)
    m.add_argument("--context-symbols", nargs="*", default=[])
    m.add_argument("--bars", action="store_true")
    m.add_argument("--start", required=True)
    m.add_argument("--end")
    m.add_argument("--out", required=True)
    s = subs.add_parser("sec")
    s.add_argument("--symbol", required=True)
    s.add_argument("--cik", required=True, type=int)
    s.add_argument("--out", required=True)
    filings = subs.add_parser("filings")
    filings.add_argument("--symbol",required=True)
    filings.add_argument("--cik",required=True,type=int)
    filings.add_argument("--start",required=True)
    filings.add_argument("--out",required=True)
    macro = subs.add_parser("macro")
    macro.add_argument("--start",required=True)
    macro.add_argument("--end",required=True)
    macro.add_argument("--out",required=True)
    fund = subs.add_parser("fundamentals")
    fund.add_argument("--symbol",required=True)
    fund.add_argument("--cik",required=True,type=int)
    fund.add_argument("--out",required=True)
    n = subs.add_parser("news")
    n.add_argument("--symbol", required=True)
    n.add_argument("--start", required=True)
    n.add_argument("--end", required=True)
    n.add_argument("--out", required=True)
    r = subs.add_parser("run")
    r.add_argument("--prices", required=True)
    r.add_argument("--events", nargs="*", default=[])
    r.add_argument("--horizon", type=int, default=3)
    r.add_argument("--model-family",choices=("2.0-cognitive",),help="Explicit opt-in to the purged A-F candidate")
    r.add_argument("--journal")
    r.add_argument("--registry", default="artifacts/registry")
    r.add_argument("--as-of")
    r.add_argument("--holdout-start")
    r.add_argument("--horizons", nargs="+", type=int)
    r.add_argument("--research-dir",help="Optional local shadow expert inputs")
    r.add_argument("--pit-config",help="Observed-time Data V3 configuration JSON")
    r.add_argument("--observed-before")
    f = subs.add_parser("forecast")
    f.add_argument("--model-id")
    f.add_argument("--model-family",choices=("reference","2.0-cognitive","legacy-replay"),default="reference")
    f.add_argument("--reference-python",help="Original isolated Python interpreter")
    f.add_argument("--reference-source",help="Clean original source checkout")
    f.add_argument("--registry", default="artifacts/registry")
    f.add_argument("--prices", required=True)
    f.add_argument("--events", nargs="*", default=[])
    f.add_argument("--as-of")
    f.add_argument("--observed-before",help="Timezone-aware forecast information cutoff")
    f.add_argument("--ledger")
    f.add_argument("--research-dir",help="Optional current shadow expert inputs")
    f.add_argument("--pit-config",help="Frozen Data V3 configuration JSON")
    e = subs.add_parser("settle")
    e.add_argument("--prices", required=True)
    e.add_argument("--ledger", required=True)
    e.add_argument("--warehouse")
    c = subs.add_parser("compare")
    c.add_argument("--ledger", required=True)
    c.add_argument("--champion", required=True)
    c.add_argument("--challenger", required=True)
    c.add_argument("--start", required=True)
    c.add_argument("--end", required=True)
    a = subs.add_parser("promote")
    a.add_argument("--ledger", required=True)
    a.add_argument("--registry", default="artifacts/registry")
    a.add_argument("--champion", required=True)
    a.add_argument("--challenger", required=True)
    a.add_argument("--start", required=True)
    a.add_argument("--end", required=True)
    b = subs.add_parser("rollback")
    b.add_argument("--registry", default="artifacts/registry")
    b.add_argument("--horizon", required=True, type=int)
    mon = subs.add_parser("monitor")
    mon.add_argument("--ledger", required=True)
    mon.add_argument("--model-id", required=True)
    mon.add_argument("--window", type=int, default=60)
    review = subs.add_parser("review-baselines")
    review.add_argument("--registry",default="artifacts/registry")
    review.add_argument("--model-id",required=True)
    review.add_argument("--ledger",required=True)
    review.add_argument("--start",required=True)
    review.add_argument("--end",required=True)
    ex = subs.add_parser("review-experts")
    ex.add_argument("--registry",default="artifacts/registry")
    ex.add_argument("--model-id",required=True)
    ex.add_argument("--ledger",required=True)
    ex.add_argument("--start",required=True)
    ex.add_argument("--end",required=True)
    args = parser.parse_args()
    try:
        if args.command == "demo":
            save_csv(demo(), args.out)
            print("Synthetic data only:", args.out)
        elif args.command == "market":
            from .context import SUPPORTED, PREFIX
            targets=market(args.symbols,args.start,args.end,bars=args.bars)
            if args.context_symbols:
                if not set(s.upper() for s in args.context_symbols).issubset(SUPPORTED):
                    raise ValueError("Unsupported context symbol")
                context=market(args.context_symbols,args.start,args.end,bars=args.bars)
                context["symbol"]=PREFIX+context.symbol
                targets=pd.concat([targets,context],ignore_index=True)
            save_csv(targets,args.out)
        elif args.command == "sec":
            save_csv(sec(args.symbol, args.cik), args.out)
        elif args.command == "filings":
            from .events import collect_filings
            save_csv(collect_filings(args.symbol,args.cik,args.start),args.out)
        elif args.command == "macro":
            from .economic import collect_yields
            save_csv(collect_yields(args.start,args.end),args.out)
        elif args.command == "fundamentals":
            from .fundamental import collect_fundamentals
            save_csv(collect_fundamentals(args.symbol,args.cik),args.out)
        elif args.command == "news":
            save_csv(news(args.symbol, args.start, args.end), args.out)
        elif args.command == "review-experts":
            from .ledger import review_experts
            print(json.dumps(review_experts(args.ledger,load(args.registry,args.model_id),args.start,args.end),indent=2,allow_nan=False))
        elif args.command == "review-baselines":
            from .ledger import review_baselines
            bundle=load(args.registry,args.model_id)
            print(json.dumps(review_baselines(args.ledger,bundle,args.start,args.end),indent=2,allow_nan=False))
        elif args.command == "monitor":
            print(json.dumps(monitor(args.ledger,args.model_id,args.window),indent=2,allow_nan=False))
        elif args.command == "settle":
            store=None
            if args.warehouse:
                from .data_records import RecordStore
                from .data_intelligence import Warehouse
                store=RecordStore(Warehouse(args.warehouse))
            print(json.dumps(settle(args.ledger, read_prices(args.prices),store=store), indent=2))
        elif args.command in ("compare", "promote"):
            result = (compare(args.ledger, args.champion, args.challenger, args.start, args.end)
                      if args.command == "compare" else
                      promote(args.registry, args.ledger, args.champion, args.challenger, args.start, args.end))
            print(json.dumps(result, indent=2, allow_nan=False))
        elif args.command == "rollback":
            print(json.dumps(rollback(args.registry, args.horizon), indent=2))
        elif args.command == "forecast":
            if args.model_family=="reference":
                print(json.dumps(_frozen_forecast(args),indent=2,allow_nan=False))
                return
            if not args.model_id:
                raise ValueError("Explicit candidate or legacy replay requires --model-id")
            if args.reference_python or args.reference_source:
                raise ValueError("Original-runtime flags belong to the reference family only")
            bundle = load(args.registry, args.model_id)
            if args.model_family=="2.0-cognitive" and (
                    bundle.get("model_family")!="2.0-cognitive" or "cognitive_core" not in bundle):
                raise ValueError("Bundle is not a registered 2.0-cognitive candidate; use explicit legacy-replay for historical bundles")
            report = predict_saved(bundle, read_prices(args.prices), read_events(args.events), args.as_of, args.research_dir, observed_before=args.observed_before,pit_config=json.loads(Path(args.pit_config).read_text()) if args.pit_config else None)
            from .review_state import apply
            report=apply(report,bundle,args.registry)
            if args.pit_config and bundle.get("pit_contract",{}).get("price_policy")=="raw_total_return":
                from .settlement_evidence import capture
                from .data_records import RecordStore
                from .data_intelligence import Warehouse
                config=json.loads(Path(args.pit_config).read_text())
                for row in report["forecasts"]:
                    row["settlement_reference"]=capture(RecordStore(Warehouse(config["warehouse"])),bundle["pit_contract"],
                        row["symbol"],row["as_of"],report["observation_cutoff"])
            report["created_at"] = datetime.now(timezone.utc).isoformat()
            if args.ledger:
                from .lifecycle import attach_feedback
                from .reasoning import attach as attach_reasoning
                attach_feedback(args.ledger,report,bundle,report["observation_cutoff"])
                attach_reasoning(report)
                report["ledger"] = record(args.ledger, report, bundle)
            print(json.dumps(report, indent=2, allow_nan=False))
        else:
            prices, events = read_prices(args.prices), read_events(args.events)
            horizons = list(dict.fromkeys(args.horizons or [args.horizon]))
            for horizon in horizons:
                report = run_prediction(prices, events, horizon, args.registry, args.as_of, args.holdout_start, args.research_dir, args.observed_before, json.loads(Path(args.pit_config).read_text()) if args.pit_config else None,**({"model_family":args.model_family} if args.model_family else {}))
                report["created_at"] = datetime.now(timezone.utc).isoformat()
                print(json.dumps(report, indent=2, allow_nan=False))
                if args.journal:
                    path = Path(args.journal)
                    path.parent.mkdir(parents=True, exist_ok=True)
                    with path.open("a", encoding="utf-8") as f:
                        f.write(json.dumps(report, allow_nan=False) + "\n")
    except (ValueError, RuntimeError, OSError) as exc:
        parser.exit(1, f"Foresight: {exc}\n")


if __name__ == "__main__":
    main()
