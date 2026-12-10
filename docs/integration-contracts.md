# Unified integration contracts (research only)
This integration preserves the original archived V0.9 prospective forecasts and
does not assign unvalidated experts primary weights.

- DI-01: optional observed Data V3 features flow directly into the primary
  feature list and frozen model contract via --pit-config on run and forecast.
  Config JSON contains warehouse, provider, mapping (exact target symbol to
  stable ID), optional providers, price_policy, delay_minutes, macro_instruments,
  macro_features (explicit macro:ID:metric names), age policies. In warehouse
  forecast, the existing warehouse path is authoritative. The fixed delay must
  be reached by the requested cutoff; actual receipts must be present. Minimum
  80% complete price-feature coverage in each train/cal/test partition and 100%
  on latest keys. This adds observed features, not a certified replacement of
  all legacy adjusted bars or target labels. Use observed historical receipts;
  a current download of old data cannot manufacture them.
- DI-02: timezone-aware observation cutoff is propagated from warehouse to
  frozen inference. Direct historical replay defaults to exchange close.
  --observed-before permits a timestamp after close but before next open.
  Archive event CSVs without observed_at cannot generate live shadow predictions.
  With observed_at, the later actual receipt is mapped conservatively to the
  next session. Historical archive benchmarks remain retrospective.
- II-01/ARCH-01: central expert catalog drives hub, reasoning and ledger.
- RL-01: bandit v3 considers all currently complete shadow arms, scores
  matched historical cohorts against neutral and current winner, logs
  comparisons and action. Sparse arms cannot block core selection. Fixed
  ordered pairwise decisions are research only; not a statistically proven
  optimal RL policy and no primary weight is changed.
- AI-01/02: optional maintenance and information_capture configuration in
  autonomous cycle. information_capture contains db, universe, yahoo, sec;
  requires research_dir, writes bounded seven-day export, keeps capture status.
  Data V3 config is passed through as pit_config. Recoverable cycle exceptions
  are logged as failed with bounded exponential backoff. No scheduler or
  permanent daemon enabled. The V0.9 archive workflow remains frozen.
- ML-01: new IDs include SHA-256 of installed Python source files, feature
  contract, data lineage and existing recipe/runtime identity. This is code
  content identity rather than Git metadata, and old bundles are preserved.
- ML-02: manual promotion compares to champion and all five original baselines,
  requires matched references and valid clocks; report distinguishes reviewed
  research champion from unreviewed model. No live approval, including after
  promotion. Missing prospective evidence is not fabricated.
- MEM-01: immutable settlement references/audit. For new raw_total_return PIT
  models only, raw close and coverage captured at original observation cutoff.
  On adjusted price revision, same-vintage adjusted return must agree with
  actual recorded raw/action path within 10 basis points and same direction.
  Old predictions without raw references remain pending and audited. Provider
  coverage is not independently certified; unsupported complex corporate
  actions fail closed.
- Shared experiment history: set FORESIGHT_EXPERIMENT_DB to one persistent
  SQLite path across model registries. New real models without shared history
  cannot claim fresh evidence. Known 2019–Nov 2026 retrospective research
  period is conservatively quarantined. This flags reuse at registration;
  cannot prevent external inspection, independent DBs or unregistered scripts.

Synthetic tests verify mechanics, not actual financial performance. Real
observed membership, raw/action coverage, annotated news, model fitting and
prospective validation are external prerequisites. No new paid service.
