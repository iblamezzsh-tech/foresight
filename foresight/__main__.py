import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from .core import read_events, read_prices, run
from .sources import market, news, save_csv, sec


def demo():
    rng = np.random.default_rng(42)
    dates = pd.bdate_range("2019-01-01", periods=800)
    rows = []
    for symbol in ["DEMO_A", "DEMO_B", "DEMO_C"]:
        returns = rng.normal(0.0003, 0.018, len(dates))
        close = 100 * np.exp(np.cumsum(returns))
        rows.append(pd.DataFrame({"date": dates.strftime("%Y-%m-%d"), "symbol": symbol,
                                  "close": close, "volume": rng.integers(10000, 100000, len(dates))}))
    return pd.concat(rows, ignore_index=True)


def main():
    parser = argparse.ArgumentParser(prog="foresight")
    subs = parser.add_subparsers(dest="command", required=True)
    d = subs.add_parser("demo")
    d.add_argument("--out", required=True)
    m = subs.add_parser("market")
    m.add_argument("--symbols", nargs="+", required=True)
    m.add_argument("--start", required=True)
    m.add_argument("--end")
    m.add_argument("--out", required=True)
    s = subs.add_parser("sec")
    s.add_argument("--symbol", required=True)
    s.add_argument("--cik", required=True, type=int)
    s.add_argument("--out", required=True)
    n = subs.add_parser("news")
    n.add_argument("--symbol", required=True)
    n.add_argument("--start", required=True)
    n.add_argument("--end", required=True)
    n.add_argument("--out", required=True)
    r = subs.add_parser("run")
    r.add_argument("--prices", required=True)
    r.add_argument("--events", nargs="*", default=[])
    r.add_argument("--horizon", type=int, default=7)
    r.add_argument("--journal")
    args = parser.parse_args()
    try:
        if args.command == "demo":
            save_csv(demo(), args.out)
            print("Synthetic data only:", args.out)
        elif args.command == "market":
            save_csv(market(args.symbols, args.start, args.end), args.out)
        elif args.command == "sec":
            save_csv(sec(args.symbol, args.cik), args.out)
        elif args.command == "news":
            save_csv(news(args.symbol, args.start, args.end), args.out)
        else:
            report = run(read_prices(args.prices), read_events(args.events), args.horizon)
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
