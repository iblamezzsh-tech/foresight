# Advanced intelligence extensions

Four requested capabilities have different meanings and evidence levels.

* Deep learning: optional Research Hub schema 2 includes a three-hidden-layer
  (48,24,12) ReLU MLP trained from scratch on the same purged training keys as
  the primary model. Requires QQQ context, at least 100 training dates and
  sufficient variable features. Its probabilities are evaluated on matching
  keys and recorded as shadow research; its primary weight is zero. No test
  tuning, GPU, pretrained weights, or additional dependency. It is a compact
  tabular network, not a transformer or large language model.
* Reinforcement-style learning: full-information delayed bandit selects an
  existing forecast expert, using negative Brier loss from original settled
  ledger records. Requires 30 complete cohorts; prior shrinkage and a fixed
  margin protect against premature selection. It observes all arms and does
  not interact with the market, so it is not full sequential trading RL.
  Its own prospective predictions are recorded atomically with the primary.
* Autonomous orchestration: explicit local, bounded cycle collects through the
  Data Intelligence plan, verifies snapshot freshness, settles outcomes,
  runs frozen inference, updates the bandit and writes one cohort. Closed
  windows, missing data, partial cohorts and existing forecasts fail closed.
  No automatic promotion or base-model retraining, no autonomous code writing,
  no recurring GitHub schedule or paid compute. Running locally requires the
  user's computer to stay on. The cycle is not a running service until invoked.
* Reasoning: deterministic financial-domain evidence synthesis from primary,
  research experts, risk interval and recorded-feedback policy. Exposes
  disagreement, missing domains and mutually exclusive direction scenarios.
  It cannot infer causation or solve general tasks. This is NOT AGI. There is
  no established engineering recipe to deliver genuine AGI in this project.

Example local config (replace the model ID and paths with actual local values;
the registered model's feature and context schema must match the snapshots):
```json
{
  "warehouse": "data/warehouse.sqlite",
  "registry": "artifacts/registry",
  "model_id": "REPLACE_WITH_REGISTERED_MODEL_ID",
  "ledger": "data/experience.db",
  "price_dataset": "market",
  "event_datasets": [],
  "jobs": [
    {"dataset":"market","adapter":"market","args":{"symbols":["AAPL","MSFT"],"start":"2016-01-01","end":"latest_completed"}}
  ]
}
```
Use a model trained on that exact universe and schema. For context instruments,
prepare warehouse snapshots with the explicit CTX: schema required by the model.
Optional research_dir points to local research inputs. Existing frozen V0.9
archive remains untouched; the deep expert trains only in new research-enabled
runs. Run python -m foresight autonomous --config config.json --cycles 1.
Cycles can be increased explicitly (maximum 96); default one cycle. No
claim of predictive advantage is made from synthetic tests or implementation.

Bandit v2 includes the deep expert when trained and available for every target. It refuses incomplete deep cohorts rather than silently changing the arm set. The selected action and reward diagnostics are recorded atomically in an immutable policy_decisions table. The original research archive is untouched.
