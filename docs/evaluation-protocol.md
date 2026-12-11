# Confirmatory evaluation protocol (preregistration template)

Status: **not activated**. No confirmatory exposure is authorized until the maintainer registers the fields below and verifies the frozen reference golden and records its provenance classification with PR1. This is a documentation contract, not an implementation of a new scorer, clock, or ledger.

## Model, target and registration

- Register exactly one candidate family/version/model ID (`2.0-cognitive`) and one frozen reference model ID, source commit, bundle hash and runtime lock. The comparator is the frozen reference (authentic V0.9, or current-reference characterization as recorded in the manifest). Authentic frozen V0.9 requires original artifact and verified replay evidence; a current-reference characterization must be labeled as such and must not claim authentic V0.9 equivalence. Select and verify the comparator before preregistration; no refit, replacement, or comparator switching after registration.
- Register exact universe (symbols and instrument IDs), price and event snapshot hashes, observation cutoff policy, execution runtime, code/data/contract hashes, evaluator identity, script hash, window ID and registration timestamp before the first origin. Use identical origin, symbol, target and outcome definition for both models.
- Target: strictly positive adjusted close-to-close return over three exchange sessions. No execution/slippage/return claims. Register settlement policy, complete cohort definition and missing data rule in advance.
- Register the exact future start/end exchange-session dates and fixed analysis date after all three-session labels mature. No tuning or model choice using this window.

## One confirmatory hypothesis

For each complete origin date t, calculate the paired date-mean Brier difference:

    d_t = mean_over_registered_symbols((p_candidate - y)^2 - (p_reference - y)^2)
    D = mean_over_dates(d_t)

H0: expected D >= 0 (candidate is not better).
H1: expected D < 0 (candidate has lower Brier loss).

One confirmatory comparison, one loss, one direction: candidate versus frozen reference. Weight each date equally; correlated symbols do not count as additional independent dates.

## Minimum dates and prespecified uncertainty

Minimum 252 complete, distinct consecutive prospective exchange-session origins, with at least 10 non-overlapping 24-session blocks. This minimum is a design floor, not a proof of adequate power or statistical independence. Register power assumptions before exposure; report distinct dates, dependence and effective sample size (ESS estimate with its limitations).

Use a paired moving-block bootstrap of the date-ordered d_t series, **24-session block bootstrap**, 10,000 replicates, fixed seed 42. Resample contiguous non-circular blocks with replacement, concatenate and truncate to the original number of dates; never resample symbols independently. Report point estimate D and one-sided 95% upper percentile bound. Confirmatory decision requires the upper bound strictly below zero and complete prespecified evidence. Familywise alpha 0.05; multiplicity family size exactly one, so no additional Bonferroni division. No favorable metric, block length, horizon, comparator or subgroup selection after exposure.

## Secondary and exploratory reporting

All other comparisons and metrics are secondary: five existing baselines, CRPS, log loss, calibration/reliability, coverage, abstention, interval scores, scenario metrics, individual arms, and 6/12/60-session block sensitivity. Report descriptively with uncertainty where useful, **without confirmatory claims**. No secondary result can rescue a failed or inconclusive primary comparison. Historical/previously exposed windows are exploratory.

## Sealed prospective window

Before first forecast, record the registration fields above in an immutable review record. Produce and record the two fixed-model forecasts before outcomes, with no rewrites to existing ledger or bundle records. Seal the evaluation outcomes/scores from developers until the fixed analysis date. No tuning, intermediate score-driven decisions, optional stopping, model substitutions, or extension after inspecting results. A missing required paired origin or symbol invalidates the complete-cohort confirmatory test for that registered window: report missingness and insufficient evidence; do not selectively drop dates or add replacements after exposure. Do not use future receipt timestamps or outcome labels in any forecast. All labels must mature before analysis.

## Decision and limitations

If verified golden evidence for the registered reference classification, registration, complete paired data, minimum dates, maturity, or sealing is absent, the result is insufficient evidence. If the prespecified upper bound is not below zero, do not claim superiority. No predictive edge is established by this template; even a future successful comparison is not trading approval, investment advice, or automatic promotion. Maintainer review is required before activation. This protocol does not change existing exploratory gates or scoring implementations.
