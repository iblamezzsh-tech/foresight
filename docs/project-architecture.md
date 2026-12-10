# Foresight development architecture

Current primary engine: V0.9.0. The research integration has schema 2 (schema 1 remains readable). All
research experts are shadow-only: their weights are exactly zero, and they
cannot alter the primary probability, return distribution or abstention.
The existing archived V0.9 model and research-state branch remain unchanged.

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
No automatic data download or scheduled jobs are added. Archived model loading
is unchanged; optional new research state is backward-compatible with the
primary model schema. All experiments are research-only.

## Main development sections, ordered by dependencies

1. Data Intelligence: sources, observations, sessions, context, economic,
   fundamental, events. Goal: validated, versioned, point-in-time data.
2. Information Intelligence: headlines, event_research, earnings_research,
   filing_reaction. Goal: measurable incremental information value.
3. Feature & World-State Intelligence: core, intelligence, temporal, context,
   factor_research. Goal: causal-in-time feature contracts and regime features.
4. Prediction Core: engine, prediction, stacking, unified, distribution.
   Goal: calibrated direction and return distributions over three sessions.
5. Research & Validation: research_hub, transfer, evaluation, experiment scripts.
   Goal: matched comparisons, unseen symbols, locked evaluation protocols.
6. Learning & Memory: online, prospective, ledger, registry, research-state.
   Goal: reliable recorded feedback, drift-aware reviewed promotion.
7. Reliability & Operations: diagnostics, CLI, tests, workflows, documentation.
   Goal: reproducible CPU-only runs, recovery, observability and integrity.
8. Command Center: read-only local user interface and reports over the existing
   forecast, registry and prospective ledger artifacts. See [Command Center](command-center.md).

Each stage requires passing functional and evidence gates appropriate to its
purpose. No code-only change can certify actual future predictive skill.

Available shadow probabilities are recorded by the standard forecast --ledger path with the primary forecast in the same SQLite transaction. Missing expert values are not written as fake probabilities. Existing research-state and frozen workflow are preserved; the new hub is available for new model runs, not silently inserted into the archived model.

## Information Intelligence V2 (optional challenger)

See [information-v2](information-v2.md). An optional information expert is present only when `information.jsonl` is supplied. It uses an exchange-close observation cutoff, independent of QQQ, and has exactly zero decision weight. Existing existing research artifacts and archived source revisions remain usable. Its feature schema/version is included in research input identity. It does not replace legacy research or certify a predictive edge.

V2.3 adds explicit local source capture with versioned observation storage and optional purged chronological calibration; see [capture](information-capture.md).

Information V2.5 adds an optional information_v2 expert alongside the existing deep expert, without changing primary forecasts or bandit policy. The input is information.jsonl; see [V2.5](information-v2.5.md). The Data Intelligence fundamental module remains under Section 01 ownership.
