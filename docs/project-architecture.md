# Foresight development architecture

Current engine version string: V0.9.0; it does not identify authentic frozen V0.9. The research integration has schema 2 (schema 1 remains readable).

Current three-session models may use five eligible cognitive arms: `neural_world`, `factor`, `deep`, `transfer` and `information_v2`. The legacy research-expert field retains raw `weight: 0`; this does not imply zero effective weight. Only the validated cognitive gate can assign these arms primary probability weight; an active policy retains reference weight >= 0.20. A failed gate falls back to the reference path, which may include online replay and is not necessarily authentic frozen V0.9. Legacy event, earnings, filing and headline experts, recorded-feedback bandit and adaptive fusion remain diagnostic with respect to `p_up` (zero effective weight). Actual contributions are reported in `cognitive_core.effective_weights` and `expert_contributions[].primary_weight`; `contribution_roles` distinguishes `cognitive_input` from `diagnostic_shadow`. Existing frozen bundles and historical records are preserved; saved inference follows the selected bundle's policy.

The integrated probability feeds the unified return distribution and diagnostics. The existing archived V0.9 model and research-state branch remain unchanged.

## Integration

The optional --research-dir on run/forecast enables shared research inputs.
Train candidate models on exactly the primary engine's purged training keys;
evaluate on matching holdout keys; report coverage and paired primary/neutral
metrics. Persist fitted shadow models inside the registry bundle. A separate
model identity includes research input hashes. No retrospective model is
automatically promoted. Transfer's independent multi-year validation remains
available via its original benchmark; the live adapter uses its fixed
ensemble-shrink candidate, not a post-hoc chosen holdout winner. Filing uses
the linear candidate; event and earnings use fixed joint candidates. Missing
inputs, short samples and absent current events remain unavailable, not 0.5.

Input folder (local, not committed):
- news.csv: ticker,article_date,article_headline
- earnings.csv: ticker,date_pub,actual_earning_result,estimated_earning
- filings.csv: ticker,filing_date,accession,form,date_uncertain
- headlines/*.json: original observed-time snapshots
- experience.db: original recorded and settled outcomes
- headline-source.json: {"model_id":"original primary model ID"}
Factor requires CTX:QQQ; transfer requires all eight explicit context ETFs.
Historical archive timestamps are proxies, not verified point-in-time feeds.
Headline snapshots can be observed after close and before next open; their
information cutoff is not identical to close-only features. Do not treat the
comparison as independent prospective evidence. No future snapshots are used
in headline training, and actual observed-time inputs require settled labels.
Provider collection is explicit or opt-in via the scheduled workflows described in [integration V4](integration-v4.md). Archived model loading preserves the registered feature schema and requires its original environment when incompatible. All experiments are research-only.

## Main development sections, ordered by dependencies

1. Data Intelligence: sources, observations, sessions, context, economic,
   fundamental, events. Goal: validated, versioned, point-in-time data.
2. Information Intelligence: headlines, event_research, earnings_research,
   filing_reaction. Goal: measurable incremental information value.
3. Feature & World-State Intelligence: core, intelligence, temporal, context,
   factor_research. Goal: causal-in-time feature contracts and regime features.
4. Prediction Core: engine, prediction, stacking, cognitive_core, unified, distribution.
   Goal: calibrated direction and return distributions over three sessions.
5. Research & Validation: research_hub, transfer, evaluation, experiment scripts.
   Goal: matched comparisons, unseen symbols, locked evaluation protocols.
6. Learning & Memory: online, prospective, lifecycle, ledger, registry, research-state.
   Goal: reliable recorded feedback, drift-aware reviewed promotion.
7. Reliability & Operations: diagnostics, CLI, tests, workflows, documentation.
   Goal: reproducible CPU-only runs, recovery, observability and integrity.
8. Command Center: read-only local user interface and reports over the existing
   forecast, registry and prospective ledger artifacts. See [Command Center](command-center.md).
9. Studio: `studio/` provides a managed desktop runtime, supervisor, persistence,
   credentials, updater and QML UI; `distribution/` contains Windows build,
   installer and signed-release tooling. See [Studio architecture](studio-architecture.md).

### Current implementation edges

- CLI `run` -> `prediction.run_prediction` -> `engine.run`; `forecast` -> registry -> `engine.predict_saved`.
- Engine -> `intelligence.panel` -> versioned world-state features; optional `pit_bridge` -> data warehouse/records/features/clock. Saved bundles select their registered feature schema.
- Engine -> `stacking` and `online` reference policy -> `research_hub` inputs -> `cognitive_core` validated gate -> `unified` distribution (using `distribution` helpers) -> `lifecycle.annotate` report roles.
- `lifecycle` -> bandit/adaptive_fusion/reasoning feedback diagnostics; ledger validates and records contributions. CLI/data pipeline share saved inference; Command Center reads reports and ledger, not a second prediction pipeline.
- `data_cli` -> `data_pipeline` -> engine; `autonomy` uses data pipeline, ledger and lifecycle. Studio manages the native runtime via its launcher/supervisor and worker, while `distribution/` builds and verifies the installer/release. It does not establish a new predictive model.

Each stage requires passing functional and evidence gates appropriate to its
purpose. No code-only change can certify actual future predictive skill.

Available shadow probabilities are recorded by the standard forecast --ledger path with the primary forecast in the same SQLite transaction. Missing expert values are not written as fake probabilities. Existing research-state and frozen workflow are preserved; the new hub is available for new model runs, not silently inserted into the archived model.

## Information Intelligence V2 (optional challenger)

See [information-v2](information-v2.md). An optional information expert is present only when `information.jsonl` is supplied. It uses a receipt-aware observation cutoff, independent of QQQ, and is eligible for effective weight only through the validated cognitive gate described above. Existing research artifacts and archived source revisions remain usable. Its feature schema/version is included in research input identity. It does not replace legacy research or certify a predictive edge.

V2.3 adds explicit local source capture with versioned observation storage and optional purged chronological calibration; see [capture](information-capture.md).

Information V2.5 adds an optional information_v2 expert alongside the existing deep expert; the current cognitive gate can assign either effective primary weight, while recorded-feedback bandit remains diagnostic. The input is information.jsonl; see [V2.5](information-v2.5.md). The Data Intelligence fundamental module remains under Section 01 ownership.
