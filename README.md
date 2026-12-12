# Foresight — Financial forecasting lab

An independent CPU-friendly research pipeline for US equities. Estimates the probability that an adjusted close will rise over the next three observed trading sessions. It is not a trading bot, and no predictive edge has been established.

## Current status

**Current implemented behavior:** the engine reports `0.9.0` as its version, and three-session training attempts development-gated cognitive meta-learner training (Foresight 2.0) by default. When its gate passes, the cognitive policy changes the top-level `p_up`; otherwise it falls back to the reference path, including when development blocks are too short or the gate fails. This fallback reference path is not necessarily the original V0.9 probability: it includes the selected online replay policy. An active gate retains at least 0.20 reference weight. Saved-model inference follows the policy in the selected bundle. The engine version string alone does not identify the model family.

Research expert records retain raw `weight: 0`. This is not a guarantee of zero effective weight: neural_world, factor, deep, transfer and information_v2 are eligible cognitive inputs. Their actual contributions are reported separately in `cognitive_core.effective_weights` and `expert_contributions[].primary_weight`. Legacy event, earnings, filing and headline experts, recorded-feedback bandit and adaptive fusion remain diagnostic with respect to `p_up`.

**Approved target (not implemented):** the canonical `forecast` entrypoint is intended to default to a designated authentic frozen V0.9 reference bundle in its original runtime, contingent on verified golden evidence (PR1); the cognitive family will require explicit opt-in. Authentic V0.9 bit-for-bit compatibility is not yet verified. Existing bundles and historical records must not be rewritten or refit. All outputs remain research-only; no predictive edge or trading approval is established.

### Version and role matrix

| Scope | Implemented behavior / target |
|---|---|
| Engine version `0.9.0` | Current version string; does not identify the original frozen artifact. |
| Current reference path | Selected calibration and online replay; not verified as authentic V0.9. |
| Current gated cognitive path | Can change `p_up` under its validated policy; fallback retains the reference path. |
| Frozen V0.9 reference | Intended default after PR1 authentic golden verification and PR3a routing; original runtime only. |
| Candidate family `2.0-cognitive` | Intended explicit opt-in after PR3a; separate model ID and prospective evidence. |

New reports expose `forecasts[].contribution_roles` with the report's `model_id` and an `arms` map. Each arm has a `role` and `effective_weight`. `reference` denotes the evaluated model's reference component, not proof of authentic V0.9 identity. `cognitive_input` denotes eligible arms in a cognitive model, even when the gate rejects them or the input is missing. `diagnostic_shadow` has zero effective weight. Actual weights are copied from `cognitive_core.effective_weights` (or reference-only weight 1.0). Legacy `research_experts.weight` remains 0.0; `expert_contributions` and ledger persistence are unchanged. Report metadata is not persisted in the ledger.

See [historical changelog](CHANGELOG.md) and the [preregistered evaluation protocol](docs/evaluation-protocol.md).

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

### Delegated CLI routes

The following three routes are dispatched before the root argparse parser and therefore do not appear in `python -m foresight --help`. Their own help is available directly:

```sh
python -m foresight command-center --help
python -m foresight autonomous --help
python -m foresight data --help
```

- `command-center`: inspect a local report, registry and optional ledger; use `--snapshot` for JSON without serving HTTP. See [Command Center](docs/command-center.md).
- `autonomous`: run the configured native research cycle (`--config`, `--cycles`, `--poll-seconds`); it may collect data and write research state, so use only an explicitly reviewed configuration.
- `data`: warehouse import, capture, validation, feature and forecast operations; use `python -m foresight data <command> --help` for subcommand options. See [Data Intelligence V3](docs/data-intelligence-v3.md).

## Real data
Provide a CSV with date,symbol,close,volume (adjusted close, consistent volume; complete NASDAQ trading sessions, chronological daily observations). Optional sources:
```sh
python -m foresight market --symbols AAPL MSFT NVDA AMZN GOOGL --start 2018-01-01 --out data/prices.csv
python -m foresight sec --symbol AAPL --cik 320193 --out data/aapl_filings.csv
python -m foresight news --symbol AAPL --start 2026-01-01 --end 2026-02-01 --out data/aapl_news.csv
python -m foresight run --prices data/prices.csv --events data/aapl_filings.csv data/aapl_news.csv
```
Set SEC_USER_AGENT to a descriptive organization/contact email for EDGAR and ALPHA_VANTAGE_API_KEY for news. Market downloader uses unofficial yfinance for research; availability and usage rights are not guaranteed. Supply licensed point-in-time data for production. News API limits, coverage and access may vary; a capped response fails rather than silently truncating. Query short windows and assemble separate CSVs without duplicate events. SEC companyfacts includes historical filings, but is not a complete point-in-time archive. Legacy event adapters apply a next-calendar-day availability rule; archive adapters use the next exchange session, and the receipt-aware information panel uses its configured cutoff. These policies are intentionally distinct. Audit source coverage and revision history before real evaluation. SEC examples capture quarterly revenue and net income only; no analyst-consensus data yet. Alpha Vantage sentiment is a provider-derived feature, not an independently trained news model. Missing events are not proof of no news; use consistent coverage across symbols and time.

## Design
- Daily features use information available by the close; labels use the close three sessions ahead per symbol. A row must represent one actual exchange session; missing sessions must be corrected upstream.
- Chronological holdout across all tickers, with training labels ending strictly before the first test date. No random split, no fitting preprocessors on test data. Exchange calendar validation rejects gaps within each ticker's observed history.
- Prediction core: nested chronological model selection, regime-aware ensemble, separate calibration, frozen evaluated models, five baselines, distribution forecasts and local prospective learning ledger. See [prediction methodology](docs/prediction-core.md).
- Prediction is close-to-close directional research, not a tradable return estimate. No commissions, slippage, execution simulator, calibration study, or survivorship-bias adjustment yet.
- JSON output includes dataset date, features, training/test counts and metrics. Optional append-only forecast journal: --journal data/forecasts.jsonl. Do not treat old forecasts as live prices.
- No external generative AI API or GPU required. Local registry, prospective evaluation and reviewed promotion are available; live trading deployment is not enabled. Observed-evidence and prospective-research workflows define opt-in weekday schedules gated by `FORESIGHT_PROSPECTIVE_ENABLED=true`; the scheduled runs inspected for the 2026-12-12 audit were skipped. Manual dispatch can run these write-capable research workflows. See [integration V4](docs/integration-v4.md).

## Event CSV schema
symbol,available_on,kind,value,source,event_id
Kinds: news_sentiment ([-1,1]), revenue, net_income. Each row is a public release available from the specified date, not a fiscal period date. Use globally unique IDs per symbol/kind/source; duplicates with conflicting contents are rejected. The source field records provenance, not a guarantee of truth. Only event types and symbols represented in the input affect the features.

Research only. No investment advice, no orders, no guaranteed accuracy.

A fixed retrospective price-only benchmark is available in scripts/benchmark.py (see methodology). No trade execution and no established predictive edge. Use --holdout-start to reserve a new nonoverlapping historical evaluation window. The consumed 2025 benchmark window is exploratory only: do not re-run or tune on it. `scripts/benchmark_v05.py`, `scripts/benchmark_v06.py`, `scripts/benchmark_v07.py`, `scripts/benchmark_v071.py` and `scripts/benchmark_v08.py` are historical scripts, **not version-locked**: they import the current `run_prediction`, so their filenames do not recreate an original runtime. Preserve their provenance and use the original source/environment for historical replay.

## Research documentation

- [Prediction methodology](docs/prediction-core.md), [architecture](docs/project-architecture.md), and [cognitive core](docs/cognitive-core.md).
- [Data Intelligence](docs/data-intelligence.md), [Data Intelligence V2](docs/data-intelligence-v2.md), and [integration contracts](docs/integration-contracts.md): observed snapshots and receipt clocks do not certify historical row-wise point-in-time correctness.
- [Advanced intelligence](docs/advanced-intelligence.md), [cognition research](docs/cognition-research.md), [neural world model](docs/neural-world.md), and [Predictive Intelligence V3](docs/predictive-v3.md): exploratory research, not established evidence or approved trading.
- [Prospective research protocol](docs/research-protocol.md) and [confirmatory evaluation protocol](docs/evaluation-protocol.md). The latter defines the single future confirmatory comparison and does not claim that the current engine implements it.
