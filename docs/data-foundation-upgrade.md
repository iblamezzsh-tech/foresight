# Data Foundation: bounded acquisition candidate

This change is deliberately scoped to the smallest native maintenance and evidence
path. Existing contracts, registry, prediction algorithms and Studio are unchanged.
No model training, scoring, or 2025 benchmark use is authorized.

## Operating commands

Use an isolated local workspace and a JSON maintenance plan. Example (declared
IDs are local identifiers, not verified historical company identities):

```json
{"mapping":{"AAPL":"US-AAPL","MSFT":"US-MSFT"},"start":"2010-01-01","end":"2024-12-31","max_catchup_sessions":90,"lookback_sessions":5}
```

For later-listed instruments add `start_by_ticker` with independently checked
first applicable dates. Do not infer historical universe membership. Omit end
for a live catch-up plan. End is inclusive, adjusted down to an actual session;
future end dates are rejected. Preserve the declared start and instrument IDs
when extending the end; a different start requires deliberate identity migration.
A shorter forced plan never regresses a checkpoint. Existing plans remain valid.

```sh
python -m foresight data --db workspace/warehouse.sqlite bootstrap --plan plan.json
python -m foresight data --db workspace/warehouse.sqlite update --plan plan.json
python -m foresight data --db workspace/warehouse.sqlite status --plan plan.json
python -m foresight data --db workspace/warehouse.sqlite doctor
python -m foresight data --db workspace/warehouse.sqlite validate
python -m foresight data --db workspace/warehouse.sqlite news --archive workspace/news.sqlite --universe universe.json
python -m foresight data --db workspace/warehouse.sqlite build --provider yfinance-observed --instruments US-AAPL --start 2024-07-01 --end 2024-07-05 --out workspace/candidate.csv
```

Bootstrap/update are aliases for the existing bounded maintain operation, not
new collectors; use explicit --cycles and --interval-seconds for finite local
recurrence. Nonzero exit indicates incomplete maintenance; inspect JSON and resume
rather than discarding checkpoints. Status health pertains to the target scope,
not independent certification or production freshness. Build is a candidate
feature export through existing feature_panel; it emits metadata and returns
nonzero when the original gate fails. It does not create training labels,
authorize production inputs, or synthesize membership. Validate checks warehouse
and record integrity, not source certification. Doctor also reports configuration
presence (never credential values); it is not a live connectivity test.

The existing sync command still orchestrates ALFRED and SEC snapshot requests.
Supply FRED_API_KEY and a genuine contact SEC_USER_AGENT in the local environment.
Missing configuration is explicitly blocked; other jobs continue. Snapshot
cache cannot hide subsequent recorded failures. Yahoo news reuses the existing
information archive (not a new duplicate database); universe JSON requires
explicit aliases, e.g. {"AAPL":{"aliases":["Apple","AAPL"]}}. Partial/empty/error
results exit nonzero and news is contextual evidence only. No remote schedule is
enabled.

## Evidence policy

Raw provider returns and normalized snapshots remain immutable. Failed attempts
are logged; a failed raw record conversion may leave an existing normalized
snapshot archived, but health reports the later failure. An observed receipt
today is not a historical observation. Yahoo does not certify publication,
historical membership, corporate actions or coverage. Current adjusted prices
may contain retrospective revisions; do not use them as vintage-certified PIT
features. No 2025 evaluation, model refit or registry write is performed.

Remaining scope: verified historical price reconstruction and separate versioned
training/inference datasets with labels, macro/fundamental incremental record
routing, VIX index contract, news freshness/categorization, broader feature
families, Engine compatibility and physical hardware validation. This is a draft
candidate, not full acceptance.
