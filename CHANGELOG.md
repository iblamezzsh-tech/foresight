# Foresight — historical changelog

Historical release descriptions, moved from README for clarity. They describe the evolution of the research system, not a claim that any historical artifact is equivalent to the current implementation. No historical results have been changed.

## Historical releases and research milestones

V0.5 introduced development-only baseline-aware stacking, chronological calibration selection, volatility-scaled return intervals, and a new fixed 2025 benchmark. See docs/prediction-core.md. No established trading edge.

V0.6 introduced the three-trading-session default. Optional context ETFs can be collected with market --context-symbols QQQ SPY TLT HYG SMH. These are context only, not forecast targets. See docs/prediction-core.md for limits.

**V0.7.0 (historical).** Default three trading sessions; optional `market --bars` for OHLC, `filings` for SEC metadata (requires real SEC contact), unified signed empirical return distribution with CRPS and tail risk. All predictions are research-only pending prospective validation. See [methodology](docs/prediction-core.md).

**V0.8.0 (historical).** Introduced optional FRED yield-curve and SEC same-filing ratio features, matched exploratory ablation, grouped sensitivity, and contemporaneous prospective baseline ledger. Default forecast horizon remains 3 trading sessions. All forecasts are research-only.

**V0.9.0 (historical).** Introduced ordered lag models (linear and small independently trained MLP), recorded expert probabilities, one-time prospective research artifact. Three trading sessions; research-only.

**Prospective research:** [protocol](docs/research-protocol.md) describes preservation of the frozen V0.9 artifact and original forecasts, recorded-feedback learning and independent headline feature collection. No scheduled paid workloads or approved trading signals.

## Unified research integration
See [project architecture and optional research inputs](docs/project-architecture.md). Research experts run alongside the reference path; their raw zero weight does not imply zero cognitive contribution. See Current status. No predictive edge is established.

## Data Intelligence V1

A separate local snapshot warehouse, source adapters, integrity checks and observed-time exports are available via `python -m foresight data --help`. See [Data Intelligence](docs/data-intelligence.md) for contracts, examples, and explicit evidence limitations. This warehouse is separate from the historical reference contract; current engine feature parity with authentic V0.9 has not been verified.

### Data Intelligence V2

Record-level incremental revisions, publication/availability/receipt clocks, historical instrument membership, causal feature assembly and source reconciliation are documented in [Data Intelligence V2](docs/data-intelligence-v2.md). Historical bundles are retained; this does not imply equivalence of newly fitted models to the original V0.9 reference.

## Advanced intelligence extensions
Optional deep shadow expert, recorded-reward bandit, bounded local autonomous research cycle, and domain evidence reasoning (not AGI). See [advanced intelligence](docs/advanced-intelligence.md). Bandit outputs remain diagnostic; the gated cognitive path described in Current status can change the primary probability in the current implementation. No trading approval is conferred.

## Integrated research contracts
See [integration contracts](docs/integration-contracts.md) for observed Data V3 inputs, shared cutoffs, expert catalog, reward policy, settlement audit and controlled autonomous collection. All outputs remain research-only.

## Evidence-grounded cognition research

[Scenario studies and adaptive fusion](docs/cognition-research.md) extend the forecast report, recorded experience and autonomous research cycle. Adaptive fusion is diagnostic; it is distinct from the gated cognitive policy that can change `p_up`. Neither establishes trading approval.

## Neural World Model V1

New three-session training runs include a CPU neural transition expert, trained on future observable price/volume/volatility states and calibrated on a separate chronological block. It produces joint return-path scenarios and an immutable research probability. See [neural world model](docs/neural-world.md). Old model bundles are not retroactively retrained.

## Foresight 2.0 — unified cognitive core

New three-session training runs can use a development-gated multi-domain meta-learner, with contextual pooling, missing-input fallback, coherent risk outputs and reference/provenance recording. In the current implementation its accepted policy can change `p_up`; explicit candidate-family routing is planned, not implemented. See [architecture and validation contract](docs/cognitive-core.md). Old model bundles are unchanged.

## Predictive Intelligence V3

Dynamic reservoir-state architecture selection, episodic memory, conditional uncertainty, pre-exposure falsification, and bounded continual-refit research with an optional ledger-driven agent. See [V3 protocol](docs/predictive-v3.md).
