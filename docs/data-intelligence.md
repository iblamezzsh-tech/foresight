# Data Intelligence V1 — local research warehouse

The new command group is independent of the frozen V0.9 model. The standard
library SQLite warehouse stores original supplied payloads, validated canonical
CSV, content-addressed snapshots, ingestion observations, quality metadata and
quarantined failures in transactional tables. WAL, full synchronization, foreign
keys and SHA-256 verification are enabled. Back up the database with SQLite's
backup API, not by copying only the live main database file.

## Commands

    python -m foresight data --help
    python -m foresight data market prices --symbols AAPL MSFT CTX:QQQ --start 2024-01-02 --end 2024-12-31
    python -m foresight data import external --kind prices --provider licensed_vendor --file data/vendor.csv
    python -m foresight data sec aapl-fund --symbol AAPL --cik 320193
    python -m foresight data alfred macro --series DGS10 CPIAUCSL UNRATE --start 2020-01-01 --end 2024-12-31 --vintage-start 2020-01-01 --vintage-end 2025-01-01
    python -m foresight data health
    python -m foresight data reconcile --left data/vendor.csv --right data/other.csv

Set SEC_USER_AGENT and FRED_API_KEY locally. The ALFRED adapter follows
https://fred.stlouisfed.org/docs/api/fred/series_observations.html (output type 1).
It retains revision intervals and missing values; historical vintage export is
explicitly labeled a provider-reported reconstruction, not observed-time proof.

Export using a real ISO-8601 cutoff with timezone, at or after collection:
    python -m foresight data export prices --cutoff 2026-12-10T23:00:00Z --out data/verified-prices.csv --max-age-hours 24

The example requires a snapshot observed by that time and ending on the latest
completed market session at the cutoff; historical-only datasets should be
retrieved through snapshot() for research instead. Export writes a sidecar
manifest including the content hash, snapshot identity, provider, quality
report and observation time. The CSV retains the V0.9 input contract. A vintage
export can be created with data vintage macro --cutoff ... --day YYYY-MM-DD
--out data/macro-vintage.csv; it is not a legacy event CSV.

## Evidence boundaries

- Snapshot knowledge time is the actual local collection/import time, never a
  fabricated historical timestamp. An observed snapshot does not prove every
  historical row was available at its original prediction date.
- Yahoo data are adjusted research bars, not licensed point-in-time prices.
  The raw provider-returned frame includes corporate actions when supplied;
  vendor HTTP bytes, historical symbol mapping, delistings and complete
  survivorship-free universes are not certified.
- Market collection checks full explicit requested coverage. IPO/delisting
  intervals require a separately verified universe; no automatic fabricated
  repair. Imported prices without a coverage spec are marked unknown.
- SEC verifies current ticker/CIK and archives companyfacts and submissions.
  Ratios use existing as-filed parser; exact acceptance timestamps, Q4
  reconstruction, amendments and historical aliases still need dedicated
  evidence and feature-schema migration.
- Event absence is not a certified zero. Existing V0.9 feature semantics are
  intentionally unchanged to preserve frozen models. New data exports do not
  automatically turn historical model reports into prospective evidence.
- Macro vintage reconstruction is not yet a row-wise legacy feature adapter.
  No live provider availability or entitlement is asserted by offline tests.
- Collection is explicit CLI, not a persistent scheduler. A JSON plan runs independent jobs and resumes fresh matching requests; each job still downloads a full requested snapshot. Automatic incremental range merging and provider failover remain separate work. Imported secondary prices can be reconciled when adjustment conventions match.
- For large multi-asset/intraday workloads, evaluate columnar storage and
  partitioning. This local warehouse intentionally avoids a new paid service.

Use the existing run/forecast CLI with exported prices/events only where the
evidence scope is appropriate. Keep manifests with research artifacts. Do not
silently replace frozen research inputs or promote a predictive model.


## Pipeline, backup, forecast

A plan is a JSON array of objects with dataset, adapter, args and optional
refresh_hours. Supported adapters: market, alfred, sec, news, filings.
Example:
    [{"dataset":"prices","adapter":"market","args":{"symbols":["AAPL","CTX:QQQ"],"start":"2024-01-02","end":"2024-12-31"},"refresh_hours":24}]

    python -m foresight data sync --plan data/plan.json
    python -m foresight data verify
    python -m foresight data backup --out data/backup.sqlite
    python -m foresight data forecast --model-id MODEL_ID --prices prices --events aapl-fund --cutoff ISO_TIMESTAMP

Sync returns nonzero on any failed job, keeps successful snapshots, and records
provider failures without printing credential-bearing errors. Explicit force
refresh ignores the age checkpoint. News requires ALPHA_VANTAGE_API_KEY;
filings use SEC submissions archives. Forecast requires matching frozen model
feature schema and fresh observed inputs at the cutoff; includes snapshot
identity, and abstains because source certification is not established.
No ledger writes or promotion occur through this wrapper.
