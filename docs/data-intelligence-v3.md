# Data Intelligence V3

This change is scoped to Data Intelligence modules and their tests. The
existing model, other feature intelligence modules, ledger and research
workflows are unchanged.

## Corporate actions

The default conservative price policy remains backward compatible. Explicit
raw_total_return policy uses split and cash distribution records only with a
daily coverage declaration for BOTH raw_close and corporate_actions. These
records use kind=coverage, metric=raw_close or corporate_actions, value=0/1,
unit=boolean. Their publication must be no earlier than the exchange close.
Use only genuinely unadjusted USD prices, never vendor split-adjusted closes
with a second split adjustment. Split ratio means new shares per old share;
cash is per share, effective on ex-date. Simultaneous split/cash and non-session
actions are rejected pending review. Gross return = split * (close + cash) /
previous close, with the first session serving as reference only. The
declaration is not independent evidence of source accuracy.

    python -m foresight data features --provider licensed_vendor --instruments ID1 --start 2024-01-02 --end 2024-12-31 --price-policy raw_total_return --out data/features.csv --mode reconstructed --archive-cutoff ISO_TIMESTAMP

## Maintenance

Example data/plan.json:
    {"mapping":{"AAPL":"stable-vendor-id-1","MSFT":"stable-vendor-id-2"},"start":"2024-01-02","lookback_sessions":5,"max_catchup_sessions":30}

    python -m foresight data maintain --plan data/plan.json
    python -m foresight data maintain --plan data/plan.json --cycles 100 --interval-seconds 300
    python -m foresight data data-monitor --plan data/plan.json

Maintenance runs foreground or via the operator's own scheduler. No daemon
or recurring paid cloud workload is installed. Each instrument has a durable
checkpoint and bounded catchup range, overlap to inspect recent revisions,
per-job failure isolation, exponential backoff, and a 30-minute lease.
An expired worker cannot advance a checkpoint; record commits remain immutable.
A failed instrument is retried after backoff, while other instruments proceed.
Use --force for deliberate recheck of the latest overlap, not for overlapping
leases. Identity/start changes fail closed. A job with unfinished backfill is
reported as incomplete. Record presence and freshness, checkpoint lag, errors
and expired leases are visible in data-monitor. A healthy operational report is
not evidence of independent data certification.

## Performance and provenance

Batch ingestion stages unique keys in a temporary SQLite table and fetches
existing revisions set-wise. All inserts are atomic; same-batch conflicting
revisions are rejected. Feature exports use a single read transaction for
consistent snapshots even if concurrent ingestion happens; per-instrument
groups are built once per origin. The selected record receipt must match its
batch. Reconciliation accepts explicit expected keys in the Python interface
and counts keys absent at both providers. Agreement does not prove source
independence.

## Remaining external gates

No real licensed historical dataset or independent data entitlement is supplied
by this repository. Corporate action and universe coverage need verification
from such a dataset, including delisted securities. Exact publication timestamps
must be independently validated. Offline tests are not live provider or
million-row performance certification. V3 feature outputs remain a separate
data interface; no modification or promotion of the frozen Prediction Core.


## Identity and benchmark

Observed Yahoo capture persistently binds the explicit ticker-to-instrument
mapping, including prior V2 capture manifests. Conflicting reassignments
fail closed rather than silently relabeling history. This does not resolve
real ticker reuse/renames; use verified historical identifiers in a separate
provider archive.

The expected-key reconciliation scope can be passed via --expected-keys
with an instrument_id,effective_on CSV. The regression suite includes a
20,000-row synthetic ingestion, idempotent replay and as-of retrieval benchmark
and prints timings to CI logs. It is not a live market performance benchmark.


## Multi-source causal feature interface

The optional --providers JSON maps membership, action, financial, macro and
coverage domains to explicit provider namespaces. Prices still use --provider.
All domains share one database read snapshot and one temporal cutoff per origin;
provider, batch and record identity participate in lineage. Instrument IDs must
be mapped externally to consistent stable identities; no automatic joins by
ambiguous ticker. Raw market capture now checks original OHLCV consistency and
exact session coverage before committing records/advancing maintenance state.
