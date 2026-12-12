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

## Consumed evaluation windows — irrevocably exploratory

The 2025 benchmark window is **consumed** (all 2025 exchange-session origins). The wider archived retrospective evaluation window, 2024-01-02 through 2026-11-24 inclusive, with three-session labels maturing through 2026-11-30, is also consumed. Its 728 origin dates and 4,368 symbol-date rows were exposed in benchmark run 48794444345 and regression diagnostic run 48990647740. All further results on these windows are exploratory only, including reruns, ablations, bootstrap intervals and comparisons. No tuning, threshold selection, shrinkage-weight fitting, model selection, feature selection, or confirmatory reuse based on these windows. Previously exposed development and training history does not become a fresh evaluation holdout. No historical files or ledger rows are changed by this declaration.

## Proposed operational no-skill floor — design only, awaiting approval

This proposal is not implemented or activated. It does not alter the designated frozen reference, stored historical probabilities, existing model bundles or the single prospective confirmatory hypothesis above.

- Baseline: choose and preregister an expanding-window base rate (preferred), or a fixed long-window alternative, before any new outcome exposure. Do not use a 60-session rolling rate. For each origin, use only complete registered cohorts with label maturity and receipt eligibility strictly before that origin's cutoff; weight origin dates equally, then average the registered symbols within each date. Fix the initial history start, universe, minimum matured dates, missingness policy and any smoothing prior before evaluation. Never use evaluation outcomes that have not yet matured.
- Proposed operational output: p_out = p_base + lambda * (p_AI - p_base), with lambda = 0 until skill is independently validated on untouched prospective data. Thus no evidence or insufficient evidence means exactly the baseline, not an optimistic model fallback. Freeze any proposed nonzero lambda and all baseline choices before the prospective evaluation; no fitting or selection on the consumed 2025 or 2024–2026 windows.
- Acceptance metric: paired date-mean Brier skill, BSS = 1 - BS_policy / BS_base. Require strictly positive BSS and a paired confidence interval wholly above zero on the untouched preregistered prospective window. Use the same complete cohorts, 24-session non-circular moving blocks, 10,000 replicates and seed 42; recompute the ratio in each paired replicate, not separate unpaired intervals. Require at least the registered minimum 252 complete origin dates, matured labels and fixed evaluation date; no optional stopping. A nonzero weight requires explicit maintainer approval after validation, never automatic promotion. This proposed operational acceptance rule is separate from, and does not add a confirmatory hypothesis to, the existing protocol; any future formal testing/multiplicity plan must be preregistered.
- Input/model failure: if the AI path is unavailable, invalid, unvalidated or fails, use the valid independently computed baseline (lambda = 0), with a typed reason and provenance. If baseline-required input/cohort/history is itself missing or invalid, abstain explicitly; do not invent a rate, use future labels, silently substitute another baseline, or mislabel a fallback as the frozen model. Keep raw p_AI, p_base, lambda and operational probability distinct in any future approved reporting design. Any associated distribution/risk output requires its own coherent baseline construction and validation before use. No code changes until explicit approval.

## Nine-expert retrospective diagnostic — inactive

Do not execute the one-shot nine-expert benchmark. The draft preregistration on audit/integrated-benchmark-preregistration remains inactive: genuine event, headline and information_v2 coverage and receipt/outcome provenance are incomplete. No synthetic replacement, repeated attempts, or score-based configuration. Complete the input manifest and preflight coverage first without seeing new scores; explicit authorization is required before a run. Any eventual result on the consumed historical window remains exploratory.
