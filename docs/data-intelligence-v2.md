# Data Intelligence V2: record-level evidence

V2 is additive to the V1 warehouse and frozen V0.9. SQLite tables store
incremental, immutable logical records and revisions, with a batch payload
hash and separate publication, availability, actual receipt and effective
date. Exact source timestamps are supplied by the provider/importer; the
system validates ordering, not their external truth.

CSV contract:
instrument_id,kind,metric,effective_on,published_at,available_at,revision,value,unit,source_id

- instrument_id: stable vendor instrument ID, not a current ticker alias.
- kind: price, membership, action, macro, financial.
- revision: nonnegative increasing identifier per logical observation;
  same revision with changed content is rejected atomically.
- time fields: timezone-qualified ISO timestamps; effective_on: ISO date.
- price: close/open/high/low USD, volume shares, adjustment_factor ratio.
- membership: active boolean 0 or 1 effective on date; explicit inactive
  records preserve delisting/exit history; unknown is never silently active.
- action: split_ratio ratio or cash_dividend USD; future announced actions
  may be stored but are not effective before their effective date.
- macro/financial: metric and unit identifiers; blank value means missing.
  Financial revenue and net_income margin requires same period and source
  ID (use accession or equivalent) and USD.
- source_id: stable source record/accession identifier. Keep actual licensed
  data and provider evidence separately. No certification from CSV alone.

Commands:
    python -m foresight data records-import --provider vendor --file data/records.csv
    python -m foresight data records-verify
    python -m foresight data records-asof --provider vendor --cutoff ISO_TIMESTAMP --out data/asof.csv
    python -m foresight data features --provider vendor --instruments ID1 ID2 --start 2024-01-02 --end 2024-12-31 --out data/features.csv

Observed mode requires the system to have actually ingested a record by
each session cutoff. Later arrivals are invisible. Reconstruction mode
requires explicit --archive-cutoff and uses provider claimed availability;
it is explicitly not prospective evidence. It is useful for licensed
historical archives and never automatically passes the quality gate.

Features use NASDAQ official schedule including early closes, with configurable
post-close cutoff (0–180 minutes). Unknown membership excludes a row. Each
return uses a complete 61-session close window as known at the cutoff.
Known corporate actions in that window block returns pending adjustment review;
absence of actions is not proof of coverage. Latest macro records are bounded
by age; a newer missing value does not fall back to an older one. No future
labels are included. Feature exports are a new research contract and are not
silently injected into a frozen registered model.

The quality gate reports coverage and explicit blockers. External certification
is deliberately not self-issued. A licensed, delisting-inclusive source,
verified publication/availability metadata and action coverage, comparison
against independent provider, live operation and out-of-sample validation
remain required before production qualification. No automated trading,
promotion or prospective ledger changes. SQLite backup includes both V1/V2.


Daily price publications must be at or after the actual market close; holidays,
incomplete sessions, preclose data and invalid timestamps are rejected.
Feature assembly rejects inconsistent OHLC and flags unusually large moves.
Selected record hashes and original batch payloads can be verified; feature
manifests include the deterministic hash of the contributing record hashes.

    python -m foresight data records-compare --left vendor1 --right vendor2 --cutoff ISO_TIMESTAMP --out data/reconciliation.csv

Comparison distinguishes missing provider, missing value, unit mismatch,
disagreement and declared shared source. Matching provider IDs are not
allowed. Agreement is not a certification of independence or licensing.

## Observed incremental market capture

`python -m foresight data capture-market --mapping data/instruments.json` requests the latest completed session. The mapping JSON must explicitly map each uppercase ticker to a stable instrument ID. Optional inclusive `--start`/`--end` allow backfill and revision review. Original V1 market responses are archived; V2 raw OHLCV and nonzero corporate actions are appended only when changed. Publication/availability use actual receipt as a conservative upper bound (not vendor publication timestamps), so historical backfills cannot appear in earlier forecasts. Membership is never inferred, and disappearing previously recorded corporate actions require reconciliation. Yahoo remains research-only. Run via an external scheduler if desired; the repository does not install a scheduler automatically.

For a quarterly financial margin, both financial facts must share the same source ID ending in `:YYYY-MM-DD` (the explicit fiscal interval start), the same effective end and USD unit; the interval must be 75–105 days. Other intervals or ambiguous source IDs produce no derived margin.
