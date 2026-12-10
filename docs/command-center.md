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


## V2 operational control plane

Enable a dedicated persistent monitor (the state DB must be separate from registry,
ledger and report):

    python -m foresight command-center --report data/forecast.json --ledger data/experience.db --state artifacts/command-center.db --interval 30

Or consume the existing autonomous command's JSONL output:

    python -m foresight command-center --cycle-journal data/cycles.jsonl --ledger data/experience.db --state artifacts/command-center.db

The native autonomous command is run separately, under its existing policy. The
monitor never starts collection, training, settlement or promotion automatically.
If no report is supplied, the latest successful envelope with a forecast is the
report; a subsequent failure is not masked by reusing an old forecast.

A single polling worker collects independently of HTTP. The HTTP interface
returns its most recent successful sample and a degraded/staleness marker on
collection failure. Restarting preserves operational history. Checks distinguish
pass/fail/unknown; failures open incidents, repeated failures update occurrences,
pass resolves, unknown does not resolve. Incident IDs are model-scoped except
source checks. Previous-model open incidents remain visible as previous scope,
not automatically resolved. State DB is tied to its configured source paths and
model selector. Use a new state DB for a different configuration. Samples (10,000)
and transition history (20,000) are capped; incident records are retained.
Exact cohort reconciliation compares symbol coverage, target sessions and primary
probabilities against the immutable prospective ledger in one read transaction.
A missing recorded cohort is unknown (a report need not have been recorded).
A Brier value is descriptive, never automatic live approval.

No public listener, authentication, external alert delivery, write-back, or
distributed exactly-once scheduling is provided. Local polling is not a live
market feed. Tests cover restart, deduplication, unknown evidence, recovery,
scope isolation, foreign DB protection, native cycle envelope, cohort mismatch,
and degraded sampler behavior.
