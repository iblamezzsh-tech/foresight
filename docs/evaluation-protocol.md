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


## Proposed one-shot nine-expert integration diagnostic (not activated)

This is a **retrospective exploratory engineering diagnostic**, not the confirmatory hypothesis above. The consumed 2024–2026 window must never select parameters, experts, gates, features, chronology or the no-skill floor. No run is authorized until the manifest below is complete, verified without viewing new performance, and committed to this protocol. No retries after outcome exposure; failed or incomplete execution is recorded as such.

Fixed configuration: compare legacy training and explicit 2.0-cognitive using source commit 849a91b45d9db600c7be2bfa251b6a04bf528075 (legacy and candidate modes), Python 3.11.18 and requirements-research-v09.txt, CPU single thread, seed 42; price snapshot SHA-256 37dd1e6e3281e009a879d8c86052bcca121f5a24d61d4acb4b61865b78d6c9cc, six targets AAPL/AMZN/GOOGL/META/MSFT/NVDA and its exact eight archived context instruments. As-of 2026-11-30, three exchange sessions, evaluation start 2024-01-02, last matured origin 2026-11-24, 728 dates and 4,368 paired rows. Use the unchanged legacy and candidate split rules, original gate thresholds, no PIT substitution, identical nonempty local research directory, no network during training, no production registry/ledger writes. Pin script hash, exact input file hashes, receipt lineage and outcome source model IDs in the manifest before running. Missing inputs must not be filled with synthetic records, lookahead, reconstructed historical receipt times or repeated attempts.

Expert prerequisites: neural_world, factor, deep, transfer from the fixed price/context snapshot; event from pinned news archive with actual evaluation-period coverage; earnings and filing from pinned archives; headline from recorded eligible snapshots and matured outcomes with original model provenance; information_v2 from genuine timestamped receipt records and fixed clock configuration. The prior archive run 48569682510 had only 6/9 available experts, event/headline/information_v2 absent; the news archive ended 2020-06-10. Original headline and information receipt evidence for the required historical periods has not been recovered. The manifest is therefore **BLOCKED**: hashes and eligible date counts for all auxiliary inputs are not yet registered. Preflight may inspect dates, schemas, provenance and coverage without calculating model scores; it must establish at least 50 matured fit dates (or higher existing arm-specific minimum), nonempty eligible B and C inputs for cognitive arms and nonzero F coverage for each of nine arms, with per-arm fit and evaluation coverage counts disclosed. Partial or absent arms mean no nine-expert benchmark claim.

Prespecified engineering success: all nine experts train and supply nonzero legitimate matched F predictions, the 4,368 paired keys and outcomes match exactly, frozen artifact hashes unchanged, exact saved-model replay, no nonfinite probabilities, no future labels or receipts, no automatic promotion. Diagnostic directional success additionally requires lower paired date-mean Brier than both the legacy reference and common fixed historical base rate, and the literal trailing-frequency comparator, with two-sided 95% paired 24-session moving-block percentile intervals wholly below zero (10,000 replicates, seed 42, identical noncircular block draws). Report log loss, pooled AUC, CRPS, 90% interval coverage and gate decisions as secondary descriptive results. These are exploratory criteria only; no confirmatory claims or tuning may follow from them. No-skill floor is not implemented by this protocol. The sole prospective confirmatory hypothesis remains unchanged.
