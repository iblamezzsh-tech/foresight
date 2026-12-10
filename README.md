# Foresight 0.2 — Financial forecasting lab

An independent CPU-friendly research pipeline for US equities. Estimates the probability that an adjusted close will rise over the next seven observed trading sessions. It is not a trading bot, and no predictive edge has been established.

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
Provide a CSV with date,symbol,close,volume (adjusted close, consistent volume; complete trading sessions, chronological daily observations). Optional sources:
```sh
python -m foresight market --symbols AAPL MSFT NVDA AMZN GOOGL --start 2018-01-01 --out data/prices.csv
python -m foresight sec --symbol AAPL --cik 320193 --out data/aapl_filings.csv
python -m foresight news --symbol AAPL --start 2026-01-01 --end 2026-02-01 --out data/aapl_news.csv
python -m foresight run --prices data/prices.csv --events data/aapl_filings.csv data/aapl_news.csv
```
Set SEC_USER_AGENT to a descriptive organization/contact email for EDGAR and ALPHA_VANTAGE_API_KEY for news. Market downloader uses unofficial yfinance for research; availability and usage rights are not guaranteed. Supply licensed point-in-time data for production. News API limits, coverage and access may vary; a capped response fails rather than silently truncating. Query short windows and assemble separate CSVs without duplicate events. SEC companyfacts includes historical filings, but is not a complete point-in-time archive. The event adapters preserve publication dates and apply a conservative next-calendar-day availability rule. Audit source coverage and revision history before real evaluation. SEC examples capture quarterly revenue and net income only; no analyst-consensus data yet. Alpha Vantage sentiment is a provider-derived feature, not an independently trained news model. Missing events are not proof of no news; use consistent coverage across symbols and time.

## Design
- Daily features use information available by the close; labels use the close seven rows ahead per symbol. A row must represent one actual exchange session; missing sessions must be corrected upstream.
- Chronological holdout across all tickers, with training labels ending strictly before the first test date. No random split, no fitting preprocessors on test data.
- Prediction Core 0.2: purged walk-forward selection of two of three CPU estimators, separate sigmoid calibration, untouched chronological holdout, three baselines, approximate date-block uncertainty test, and abstention. Latest model is refit on matured labels with a separate calibration block. See [prediction methodology](docs/prediction-core.md).
- Prediction is close-to-close directional research, not a tradable return estimate. No commissions, slippage, execution simulator, calibration study, or survivorship-bias adjustment yet.
- JSON output includes dataset date, features, training/test counts and metrics. Optional append-only forecast journal: --journal data/forecasts.jsonl. Do not treat old forecasts as live prices.
- No external generative AI API or GPU required. Live deployment, scheduling and feedback-based promotion of new models are later milestones.

## Event CSV schema
symbol,available_on,kind,value,source,event_id
Kinds: news_sentiment ([-1,1]), revenue, net_income. Each row is a public release available from the specified date, not a fiscal period date. Use globally unique IDs per symbol/kind/source; duplicates with conflicting contents are rejected. The source field records provenance, not a guarantee of truth. Only event types and symbols represented in the input affect the features.

Research only. No investment advice, no orders, no guaranteed accuracy.
