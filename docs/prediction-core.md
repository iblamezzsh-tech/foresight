# Prediction Core 0.5 — frozen, CPU-only research

No third-party generative or pretrained AI. Classical estimators are trained on the user's data. The optional legacy news sentiment adapter is not independent NLP; leave it disabled for an entirely independent model.

## Scope and data contract
NASDAQ daily adjusted closes, consistent volume, one complete exchange session per row. The NASDAQ calendar rejects gaps and non-session dates within each ticker's observed lifetime. It does not establish point-in-time universe membership, delisting coverage, listing dates, source completeness, or correct corporate actions. The free data adapter cannot certify those. The as-of option truncates rows and events, but cannot restore vendor revisions. Synthetic demo symbols are always marked abstain.

## Scientific pipeline
- 32 trailing/cross-sectional market features; optional 5 event features. Market regime proxies are rules, not validated latent regimes.
- Default 7 sessions; 1–30 supported. Each horizon is trained separately. At least max(420,12H+240) labeled dates after 60-session warmup. Sparse folds may require more.
- Last 20% of labeled dates frozen as holdout by default, or an explicit --holdout-start can designate a new forward window; all boundaries purge labels that mature at or beyond the next block.
- Separate model-selection/training and calibration blocks. Nested expanding-window selection compares six fixed recipes within three model families; outer out-of-fold losses determine shrinkage ensemble weights, globally and per regime where data permit. A training-only missingness, constant and high-correlation filter is fitted independently in every fold; feature selection stability is reported.
- Base models are frozen before separate chronological calibration policy selection. Non-positive calibration slope triggers abstention. No refit using holdout outcomes: saved model is the exact evaluated bundle.
- Five baselines: neutral, pooled prior, shrunken ticker prior, simple momentum classifier, and trailing matured return frequency. Evaluate both per-row and per-date proper scores. Require improvement in Brier and log loss against all, plus approximate familywise-adjusted paired date-block bootstrap evidence. The interval key ci95 is a compatibility name; with five baselines each interval uses alpha=.01. Dependence beyond block length can invalidate inference.
- Separate mean and .05/.5/.95 return regressors; chronological empirical residual interval expansion, sorted quantiles, empirical coverage and proper interval score against historical quantiles. This is not a distribution-free 90% guarantee under market dependence.
- Per-symbol/regime metrics, reliability bins, training support/drift diagnostics, and median-replacement local sensitivity. Sensitivity is nonadditive and noncausal.
- Abstain for weak evidence, bad interval validation, stale or synthetic input, out-of-support features, near-neutral probability, model disagreement or missing key financial facts. Thresholds are prespecified heuristics, not optimized decision policy. No automatic trading.
- Frozen local registry uses checksummed joblib artifacts and historical holdout overlap detection. Load only locally generated trusted artifacts; hashes do not protect against a malicious local owner. Registry designed for one writer at a time. External repeated holdout access cannot be prevented.
- SQLite prospective ledger rejects past/synthetic predictions, requires recording after origin close and before next open, stores immutable original forecasts and settles only exact target dates. Revised adjusted origin closes are flagged, not silently settled. Prospective review uses matched outcomes, proper scores, minimum dates, block bootstrap and disjoint windows before manual promotion. Successful and failed promotion reviews consume their windows; rollback preserves consumed review windows. Local owner can modify the database; this is not cryptographically immutable.
- A bounded fixed retrospective price-only benchmark is provided; it cannot establish prospective predictive skill. Synthetic tests do not demonstrate predictive skill. No live trading or brokerage integration.

## Run
```sh
python -m foresight demo --out data/demo.csv
python -m foresight run --prices data/demo.csv --horizon 7
python -m foresight run --prices data/prices.csv --horizons 1 7 30 --registry artifacts/registry
python -m foresight forecast --model-id MODEL_ID --prices data/prices.csv --ledger data/experience.db
python -m foresight settle --prices data/prices.csv --ledger data/experience.db
python -m foresight compare --ledger data/experience.db --champion OLD_ID --challenger NEW_ID --start YYYY-MM-DD --end YYYY-MM-DD
```
Use `--as-of YYYY-MM-DD` for historical replay (no prospective ledger). Use `--events ...` consistently for models trained on event features. The registry is local, not a GitHub artifact or a hosted server. For promotion, use `promote` with the same arguments as compare plus registry; `rollback --horizon 7` restores a prior champion. A new candidate is trained by run. Use monitor for rolling prospective loss/calibration warnings. No scheduled or unattended retraining is enabled; the operator controls runs to stay within a zero-cost budget.

## V0.4 diagnostic additions
Trailing known-return statistics and relative volume replace absolute adjusted-dollar-volume features. Conditional classification and distribution scores by regime and symbol, selective coverage under fixed pointwise gates, and historical probability-bin support are reported. The latter uses the holdout descriptively to gate later forecasts; final combined gate requires prospective validation. Unregistered experiments cannot issue approved research signals. Prospective review requires complete matured dates and symbol coverage. Old model artifacts require their original code/dependencies. The benchmark uses a fixed 2016–2024 universe of AAPL/MSFT/NVDA with 2023–2024 holdout. It is not a licensed point-in-time dataset or proof of a tradable advantage. Do not optimize against this benchmark and claim an independent retest.

## V0.5: low-variance expert stacking and volatility-scaled intervals
- Three model families still use nested chronological recipe search. Outer-fold predictions of historical, ticker, momentum and trailing-frequency experts are available alongside the nonlinear ensemble. Ensemble weights for meta-training are cross-fitted using only strictly matured earlier outer-fold labels. A small prespecified convex mixture library can assign zero weight to nonlinear models. Date-weighted log loss and a fixed complexity penalty drive selection; no holdout results enter the optimizer.
- Early and late calibration blocks are purged. The earlier block fits sigmoid calibration; the later block chooses identity, full or half sigmoid by date-weighted log loss. Identity is a legitimate selected mapping, not proof of perfect calibration. Probability support is estimated from development rather than holdout. Late calibration support is descriptive because the same block selects the mapping.
- Returns are normalized by origin volatility times square root of horizon; a simple empirical normalized-return reference competes with shallow boosting. Blend chosen in early calibration, interval expansion in late calibration; holdout reports comparison against both static and scaled references. Individual interval guarantees under dependent returns are not claimed. Mean estimate is a robust/shrunken point forecast, not a full distribution or guaranteed expected return.
- V0.5 benchmark: fixed six selected NASDAQ survivors, 2016–2025 daily adjusted data, 2025 holdout (after the V0.4 test window). A different time period and universe size mean metrics are not a paired improvement comparison. No tuning/retest on that window. Benchmark workflow is explicit and bounded, not scheduled. No paid API or hosting is required; GitHub Actions quota applies.
