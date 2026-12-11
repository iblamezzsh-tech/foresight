# Foresight — Financial forecasting lab

An independent CPU-friendly research pipeline for US equities. Estimates the probability that an adjusted close will rise over the next three observed trading sessions. It is not a trading bot, and no predictive edge has been established.

## Current status

**Current implemented behavior:** the engine reports `0.9.0` as its version, and three-session training attempts development-gated cognitive meta-learner training (Foresight 2.0) by default. When its gate passes, the cognitive policy changes the top-level `p_up`; otherwise it falls back to the reference path, including when development blocks are too short or the gate fails. This fallback reference path is not necessarily the original V0.9 probability: it includes the selected online replay policy. An active gate retains at least 0.20 reference weight. Saved-model inference follows the policy in the selected bundle. The engine version string alone does not identify the model family.

Research expert records retain raw `weight: 0`. This is not a guarantee of zero effective weight: neural_world, factor, deep, transfer and information_v2 are eligible cognitive inputs. Their actual contributions are reported separately in `cognitive_core.effective_weights` and `expert_contributions[].primary_weight`. Legacy event, earnings, filing and headline experts, recorded-feedback bandit and adaptive fusion remain diagnostic with respect to `p_up`.

**Approved target (not implemented):** the canonical `forecast` entrypoint is intended to default to a designated authentic frozen V0.9 reference bundle in its original runtime, contingent on verified golden evidence (PR1); the cognitive family will require explicit opt-in. Authentic V0.9 bit-for-bit compatibility is not yet verified. Existing bundles and historical records must not be rewritten or refit. All outputs remain research-only; no predictive edge or trading approval is established.

## Quick start (Python 3.11+)
```sh
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
python -m foresight demo --out data/demo.csv
python -m foresight run --prices data/demo.csv
python -m unittest discover -s tests -v
```
The demo data are **synthetic**. Its scores are not real market performance.

## Real data
Provide a CSV with date,symbol,close,volume (adjusted close, consistent volume; complete NASDAQ trading sessions, chronological daily observations). Optional sources:
```sh
python -m foresight market --symbols AAPL MSFT NVDA AMZN GOOGL --start 2018-01-01 --out data/prices.csv
python -m foresight sec --symbol AAPL --cik 320193 --out data/aapl_filings.csv
python -m foresight news --symbol AAPL --start 2026-01-01 --end 2026-02-01 --out data/aapl_news.csv
python -m foresight run --prices data/prices.csv --events data/aapl_filings.csv data/aapl_news.csv
```
Set SEC_USER_AGENT to a descriptive organization/contact email for EDGAR and ALPHA_VANTAGE_API_KEY for news. Market downloader uses unofficial yfinance for research; availability and usage rights are not guaranteed. Supply licensed point-in-time data for production. News API limits, coverage and access may vary; a capped response fails rather than silently truncating. Query short windows and assemble separate CSVs without duplicate events. SEC companyfacts includes historical filings, but is not a complete point-in-time archive. The event adapters preserve publication dates and apply a conservative next-calendar-day availability rule. Audit source coverage and revision history before real evaluation. SEC examples capture quarterly revenue and net income only; no analyst-consensus data yet. Alpha Vantage sentiment is a provider-derived feature, not an independently trained news model. Missing events are not proof of no news; use consistent coverage across symbols and time.

## Design
- Daily features use information available by the close; labels use the close three sessions ahead per symbol. A row must represent one actual exchange session; missing sessions must be corrected upstream.
- Chronological holdout across all tickers, with training labels ending strictly before the first test date. No random split, no fitting preprocessors on test data. Exchange calendar validation rejects gaps within each ticker's observed history.
- Prediction Core 0.6: nested chronological model selection, regime-aware ensemble, separate calibration, frozen evaluated models, five baselines, distribution forecasts and local prospective learning ledger. See [prediction methodology](docs/prediction-core.md).
- Prediction is close-to-close directional research, not a tradable return estimate. No commissions, slippage, execution simulator, calibration study, or survivorship-bias adjustment yet.
- JSON output includes dataset date, features, training/test counts and metrics. Optional append-only forecast journal: --journal data/forecasts.jsonl. Do not treat old forecasts as live prices.
- No external generative AI API or GPU required. Local registry, prospective evaluation and reviewed promotion are available; live deployment and scheduling are not enabled.

## Event CSV schema
symbol,available_on,kind,value,source,event_id
Kinds: news_sentiment ([-1,1]), revenue, net_income. Each row is a public release available from the specified date, not a fiscal period date. Use globally unique IDs per symbol/kind/source; duplicates with conflicting contents are rejected. The source field records provenance, not a guarantee of truth. Only event types and symbols represented in the input affect the features.

Research only. No investment advice, no orders, no guaranteed accuracy.

A fixed retrospective price-only benchmark is available in scripts/benchmark.py (see methodology). No trade execution and no established predictive edge. Use --holdout-start to reserve a new nonoverlapping historical evaluation window.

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
