# Command Center V1

Read-only local research console over the existing Foresight artifacts. No duplicate
prediction pipeline or invented data. No trading, automatic promotion, remote access,
scheduler, credentials, or additional dependencies.

## Start

After generating an existing run journal or saving one forecast JSON report:

    python -m foresight command-center --report data/demo_forecasts.jsonl --registry artifacts/registry
    python -m foresight command-center --report data/forecast.json --registry artifacts/registry --ledger data/experience.db

Open http://127.0.0.1:8765 in your browser. Override the port with --port.
Use --model-id with an existing 24-character registry ID to inspect only that model.
A report for a different model is explicitly hidden. --snapshot prints the same
machine-readable read-only snapshot without starting HTTP.

The report input accepts one engine JSON document or the last record of a .jsonl
journal. A damaged last record is not silently replaced. Use an actual report
produced by run/forecast, not an arbitrary benchmark summary. Registry manifests
are inspected but model.joblib is never loaded. Artifact presence is not integrity
verification. Ledger counts and Brier loss come from an existing prospective DB,
excluding baseline/expert rows through exact model identity; the metric is descriptive,
not a paired validation or evidence of predictive edge. Missing artifacts are not
created. Modules expose present evidence fields, not invented health scores.

The server binds to IPv4 loopback only. This is a trusted single-user local tool,
not an authenticated multi-user service; do not expose through a proxy or tunnel.
No external assets, browser scripts, arbitrary paths, or write endpoints. HTTP
snapshots are uncached; refresh explicitly reads artifacts again. Source errors
are shown without dumping machine paths. JSON reads, registry enumeration, displayed
rows and SQLite query runtime are bounded. Reports, registry and ledger are independent
artifacts, not a globally atomic system snapshot. The ledger alone uses one read
transaction. A matured target is historical output, not a live signal.

## Verification

    python -m unittest discover -s tests -p test_command_center.py -v

Normal repository CI also discovers these tests. Synthetic fixtures demonstrate
interface correctness only, never forecasting ability. Actual data feeds and live
approval remain outside scope. No existing model artifacts are changed; new model
identities may change because the repository hashes installed Python source files.
