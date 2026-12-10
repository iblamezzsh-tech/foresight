# World-State V3
V3 extends the V2 panel, without modifying the V2 columns or archived
V1/V2 replay path. New bundles pin a feature-contract hash and a training-only
distribution reference. The existing model engine consumes the new schema
through its normal panel interface. No expert weights or prediction algorithms
are changed. The new selector uses training-only chronological coverage and
a vectorized redundancy filter, not holdout-driven feature selection.

## Structural features
Fixed SPY, TLT and HYG-minus-TLT proxies feed a standardized rolling ridge
regression. Fits use 60 complete observations strictly before the origin;
current residuals never enter their own fit. Missing factors disable the
estimate. Factor R2 describes the prior fit, not predictive performance.
A four-instrument correlation matrix uses complete trailing observations,
identity shrinkage and its largest eigenvalue as a concentration proxy.
Other features include expected shortfall, log-return variance ratio,
drawdown duration, prior-only 3-session shock, liquidity proxies, nonoverlapping
historical horizon frequency, peer-relative breadth and state coverage.
V2 state weights are still descriptive, not calibrated probabilities.
The V3 contract hash includes the V2 contract and the fixed factor settings.

## Validation
Tests cover V1/V2 compatibility, future prefix invariance, synthetic factor
recovery, current-outcome exclusion, missing inputs, scale invariance,
distribution shift and coverage selection. PSI is descriptive, uses training
quantile bins and half-count smoothing, and is unavailable for small samples.
A schema mismatch fails closed at saved-model inference. The main pipeline
still uses daily bars; source vintages, membership and corporate actions must
be certified by Data Intelligence independently. No calibrated regime model,
live predictive advantage, or large-universe SLA is claimed.

## Locked ablation runner

Run from the repository root:

    python -m scripts.world_state_benchmark --prices data/prices.csv --holdout-start YYYY-MM-DD

The cutoff must be fixed before examining results. The runner compares fixed
regularized logistic candidates on identical eligible keys, with purged
training labels, date weights, family-addition comparisons and multiplicity-
adjusted date-block bootstrap intervals. It never changes model weights or
promotes a feature. The synthetic unit test is a mechanics check, not market
evidence. Record real-data results separately under an untouched holdout.
