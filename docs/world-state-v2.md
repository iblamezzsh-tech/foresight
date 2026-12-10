# Section 03 — World-State V2

New training uses a deterministic versioned feature contract. Archived models
without ws_v2_breadth use the exact original panel at saved-model inference.
Only the engine adapter selects the schema; prediction algorithms, archived
models and shadow expert weights are not changed.

World-state adds trailing market pattern, explicit SPY/QQQ reference beta and
residuals, credit and sector proxies, leave-one-out peer measures, temporal
summaries, robust prior-only normalization and a persistent five-state filter.
State weights sum to one but are descriptive research scores, not calibrated
probabilities. Unknown states and missing context stay unavailable. The
observed target universe is not independently certified point-in-time
membership; the fallback needs at least three observed stocks. Optional
context columns in the legacy panel retain their original schema restrictions.

Feature metadata and a deterministic contract hash are exposed via
world_state.contract(). Quantile drift helpers are training-reference only.
No new dependencies or future labels enter the feature builder. The market
reference latches to the first observed SPY or QQQ (SPY on simultaneous
starts), and never changes later. Before that, only the observed-universe proxy
is available. Supply a stable context universe across runs. New bundles persist
a training-only drift reference and expose contract and drift in the report. The daily
legacy interface still does not certify observation timestamps, corporate
action vintages, or source membership; use Data Intelligence's separate
point-in-time gates for that evidence.

Validation: run python -m unittest discover -s tests -v. Dedicated tests
exercise schema compatibility, prefix and label invariance, state mass,
missing reference, unrelated-target independence, scale invariance and drift.
Real-data walk-forward feature ablations, locked prospective outcomes,
calibration of regime probabilities and large-universe runtime measurement
are required before claiming predictive benefit or production readiness.
