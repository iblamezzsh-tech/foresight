# Information Intelligence V2 — research challenger

This is an opt-in CPU-only architecture. It does not change the primary forecast
or modify the frozen research-state branch. No scheduled tasks, paid feeds or
model downloads are enabled. The legacy headline model keeps its original
feature schema; do not mix vectors from different schemas.

## Contract

Place licensed, original observed-time records in the optional research folder
as information.jsonl (one JSON object per line). Example (synthetic):

    {"schema":1,"id":"doc-1","symbol":"X","event_id":"release-1","source":"issuer","source_group":"issuer","url":"https://example.com/release","published_at":"2024-07-02T15:00:00Z","observed_at":"2024-07-02T15:01:00Z","kind":"earnings","text":"Revenue beats estimates.","facts":[{"metric":"revenue","period":"2024Q2","unit":"USD","actual":120,"estimate":100,"estimate_observed_at":"2024-07-01T15:00:00Z"}]}

Each source/document ID is immutable per symbol. Repeated identical records are
idempotent; conflicting records are rejected. Source group denotes shared
editorial/primary lineage (not independently verified). Event IDs and symbol
links must be provided by the upstream adapter, not guessed by this model.
Use one canonical unit and period for each metric; no currency conversion is
performed. Estimates must have a timestamp strictly before publication.
Source attribution and timestamps are caller-provided, not proof of truth.
Do not backfill observed_at from publication dates. An upstream verified
append-only capture process and source rights are required for real evaluation.

## Processing

At each NASDAQ session close, select only documents observed within the
preceding 72 hours and also published within that window; future records cannot affect features. Group by event ID,
deduplicate normalized text within the event, retain source lineage and
suppress conflicting numeric claims. Source agreement is a lineage and distinct-text count, not
a truth probability. Exact copied text does not count as independent confirmation. Conservative lexical cues abstain on negated/speculative
clauses; twelve event categories cover macro and corporate events. Structured
facts cover 18 metrics, with symmetric relative surprise and explicit presence
masks. Eight same-event, same-period, same-unit financial ratios include profit and FCF margins, debt/assets, cash/assets, equity/assets and related measures. Missing inputs are not neutral evidence. Repeated source reports still
affect document count and text features; cross-event semantic deduplication,
automatic entity linking, causal inference and multilingual understanding are
not implemented.

The challenger combines standardized event features with training-only word
and character TF-IDF and regularized logistic regression. It requires at least
100 distinct training dates, 200 rows and both classes. These are minimums,
not evidence of model adequacy. Vocabulary is learned from supplied text and
may retain terms: only use material whose license permits this. No external
language model is claimed. Where sufficient independent dates exist, a purged chronological training/calibration/selection split chooses a prespecified mapping using log loss. Otherwise the candidate is explicitly uncalibrated. Holdout reports fixed-bin reliability; no gate is certified.

## Use and evaluation

    python -m foresight.information_v2 data/research/information.jsonl --symbol X --cutoff 2024-07-02T20:00:00Z
    python -m foresight run --prices data/prices.csv --research-dir data/research

The research hub fits the optional information_v2 expert on the primary
engine's purged training keys and compares it on matched holdout rows against
primary and neutral. Report coverage and paired Brier differences. Forecast
and ledger integration use zero decision weight and are optional; absence of
the file does not alter the original six experts. The model does not require
QQQ for its own features. No historical result is a prospective result.

## Evidence gates still outstanding

Real licensed multi-source capture and independent provenance audit; annotated
financial NLP/event/entity benchmarks; coverage and contradiction evaluation;
separate chronological calibration and locked prospective comparisons against
all baselines; stable performance across sectors and market regimes. A
successful CI does not establish predictive edge or automatic promotion.

## Local real-source capture (V2.3)

See [capture and validation](information-capture.md). The collector is opt-in and stores first-seen revisions and coverage in a local SQLite database. It never backdates observed_at. No provider access or coverage is certified by fixture tests.

## V2.4: graph and ablation

The bounded evidence graph connects observed documents, events, source lineages, entities and structured claims. Optional related_symbols are caller assertions. Lexical-overlap edges are hypotheses, not causal links. The model uses graph summary features and retains latest observed document revisions at each cutoff. Four candidates (structured, text, joint and training-only truncated-SVD latent joint) are compared on the internal selection block, including calibration mappings. No transformer or verified causal intelligence is claimed. Use --graph on the information summary CLI to inspect evidence relationships.
