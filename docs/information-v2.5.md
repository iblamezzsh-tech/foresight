# Information Intelligence V2.5

Section 02 only. The features flow through the optional `information_v2` expert. New model artifacts use a new feature version; older frozen primary models are not changed.

Current three-session models may use five eligible cognitive arms: `neural_world`, `factor`, `deep`, `transfer` and `information_v2`. The legacy research-expert field retains raw `weight: 0`; this does not imply zero effective weight. Only the validated cognitive gate can assign these arms primary probability weight; an active policy retains reference weight >= 0.20. A failed gate falls back to the reference path, which may include online replay and is not necessarily authentic frozen V0.9. Legacy event, earnings, filing and headline experts, recorded-feedback bandit and adaptive fusion remain diagnostic with respect to `p_up` (zero effective weight). Actual contributions are reported in `cognitive_core.effective_weights` and `expert_contributions[].primary_weight`; `contribution_roles` distinguishes `cognitive_input` from `diagnostic_shadow`. Existing frozen bundles and historical records are preserved; saved inference follows the selected bundle's policy.

## Claim intelligence and evidence
Metric-specific clauses distinguish reported, forecast, negated, uncertain,
and ambiguous assertions. Percent and basis-point magnitudes are kept only
when unambiguous; no text-derived value is silently treated as an audited
financial fact. Opposing same-event claims suppress mechanism hypotheses.
Cash flow, costs and discount-rate sign hypotheses are explicitly
all-else-equal, not empirical price impacts or verified causal inference.
Exact copies across events are counted and removed from the learning text;
paraphrase deduplication and automatic event identity remain open problems.
Evidence reports preserve URLs and timestamps and identify numeric disputes
and mixed units. SEC source structure is checked, not independently verified.
Caller-provided lineage is not proof of editorial independence.

    python -m foresight.information_v2 data/research/information.jsonl --symbol X --cutoff 2024-07-02T20:00:00Z --evidence --graph

## Independent annotated NLP evaluation
Provide licensed independently annotated JSONL with text, label, event_id,
observed_at. Labels: reported, forecast, uncertain, negated. Fixed chronological
split; reject duplicate normalized text and events spanning both partitions.
Compare learned word/character model, majority and lexical classifier with
balanced accuracy and class metrics. This is not a return-prediction task.
No real gold dataset is bundled and fixture scores are not real performance.

    python -m foresight.information_nlp_benchmark data/annotated.jsonl --cutoff 2025-01-01T00:00:00Z

## Prospective read-only review
Use existing settled ledger and explicit model ID/universe. Match complete
symbol/date cohorts against the primary and all five originally recorded
baselines; reject inconsistent references, target sessions and outcomes.
Report fixed-bin reliability, proper scores and multiplicity-adjusted paired
date block intervals. At least 100 complete cohorts is a minimum evidence
gate, not a guarantee. No promotion or ledger edits.

    python -m foresight.information_review --db data/experience.db --model-id MODEL --symbols AAPL MSFT --start 2026-12-10 --end 2027-06-01 --cutoff 2027-06-02T00:00:00Z

Remaining work requires real licensed observations, independently annotated
NLP data, source verification, calibrated prospective results, and model
review. A deep transformer and causal market-impact model are not claimed.

Archive export requires an internal read-only checksum and coverage-lineage audit (`python -m foresight.information_capture verify --db data/info.db`). This detects accidental or uncoordinated changes, not a malicious rewrite of the entire archive. Prospective review also enforces target-session market close and originally matched creation times.


## Optional local transformer challenger

The annotated NLP benchmark can evaluate a locally supplied sequence
classifier with exactly the four claim-status labels. The checkpoint must
include a file-hash manifest, config, tokenizer.json, single-file
model.safetensors, explicit label order and declared training completion
timestamp before the test split. The manifest is not proof of training
provenance. Inference uses CPU only, no automatic network downloads,
no custom remote code, and abstains on overlong or low-score inputs.
Scores are not calibrated confidence and no output changes the primary
or shadow forecast.

    python -m foresight.information_nlp_benchmark data/annotated.jsonl --cutoff 2025-01-01T00:00:00Z --transformer-dir data/local-claim-model

Torch and transformers are optional local dependencies; they are not added
to base requirements or installed by CI. The manifest contract is unit-tested;
actual inference requires a legitimate trained checkpoint and local runtime.
No checkpoint, real gold dataset or trained deep model is supplied.
Reference: https://huggingface.co/docs/transformers/model_doc/auto
