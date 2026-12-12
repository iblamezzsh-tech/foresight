# Data Foundation audit — 2026-12-12

Baseline: 06e8849fb6e10b9a029967b4651cd3f3c39f4632 (main).

Source inspection of data_intelligence, data_providers, data_capture, data_pipeline,
data_operations, data_records, data_features, data_quality, data_cli, financial_data,
information_capture, pit_bridge, sessions and relevant existing test files. This is
not an exhaustive runtime audit.

| Finding | Evidence in baseline | Treatment |
|---|---|---|
| Unbounded historical target | data_operations.maintain uses latest_completed unconditionally, starting every ticker on same day | Explicit end and declared per-ticker starts; no inferred historical membership |
| Failed refresh hidden by cache | data_pipeline.sync checks snapshot age/request but not later failures | Check subsequent failure records before reuse |
| Missing provider configuration opaque | collect_alfred and collect_sec raise configuration errors, sync exposes generic exception type | Explicit blocked jobs for FRED_API_KEY and SEC_USER_AGENT; independent jobs continue |
| Raw capture failure not recorded consistently | data_capture archives normalized snapshot before raw record validation | Persist failed attempt and raw evidence; health marks failed_since_snapshot; snapshot remains immutable |
| Historical Yahoo receipt cannot populate historical PIT feature cutoffs | data_capture sets published/available to actual observation; data_records.asof enforces both; data_features needs explicit membership | Preserve this rejection. Reconstructed Yahoo research requires separately justified evidence policy; no backdating or inferred membership |
| Fragmented operation surface | data_cli has maintain, sync, features, verify; information_capture is standalone | Add aliases and orchestrate native news archive via data CLI |
| Existing market context and index distinction | data_records validates USD equities; data_capture identifiers reject caret ticker | Do not pass VIX as a USD equity. Dedicated compatible index contract remains open |
| Existing feature exports have dynamic columns and no complete training/label split | data_features constructs columns from available rows; quality_gate requires independent certification | Candidate export manifests describe actual columns/missingness; no training or production eligibility |
| News scope limited | information_capture.collect uses count=30, title alias filters and partial state | Reuse archive, retain source limitations; no production probability changes |

Existing strengths retained: SQLite content-addressed payloads, immutable snapshots,
revision order and receipt checks, calendar validation, conservative ALFRED vintage
alignment, SEC next-day proxy, record-level hashes, maintenance leases/backoff,
prospective news revision history, model contract safeguards.

Open risks: identity evidence, historical corporate-action coverage, Yahoo revision
history, provider quotas, stale current cohorts, independent certification, large
feature assembly costs, incomplete fundamental/macro record ingestion and full
Engine-bound dataset parity. No score or predictive improvement claimed.

## Follow-up on PR #33

The five PR jobs for b0c8890 terminated in 2–4 seconds, with no steps exposed and one annotation each. Annotation endpoint access is denied by the connector; logs return BlobNotFound. One authorized rerun of Foresight CI also failed. This is consistent with a runner provisioning or account-level failure but the exact cause is not established. Do not treat the absence of logs as a test failure diagnosis.

New gaps addressed: completed checkpoints with failed refreshes could incorrectly report up-to-date; live checkpoints lacked automatic refresh based on age; status did not count missing historical close sessions; feature export did not assemble maintenance captures into an Engine-compatible cohort. The new candidate builder accepts only successful capture receipts, verifies immutable storage, rejects contradictory adjusted-price overlaps, and uses the native normalization and V3 panel. VIX is explicitly excluded because the existing Engine context contract lacks an index without equity volume. Macro/fundamental record routing and live news health are still incomplete.
