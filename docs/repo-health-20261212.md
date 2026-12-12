# Repository health audit — 2026-12-12

**Scope:** read-only assessment of [main at 838338d8dbacea7c3a0dcd5a6f19de305b85c987](https://github.com/iblamezzsh-tech/foresight/commit/838338d8dbacea7c3a0dcd5a6f19de305b85c987) (tree 739afbfa1bec02b73ab5fde834f58e61c9703d4b; signed merge of Studio 0.3, 2026-12-11). Findings/proposals only. No production edits, historical refits, provider calls, ledger changes or consumed-window re-runs were performed. **Partial verification, not a clean bill of health.**

Evidence conventions: paths and line numbers refer to the pinned tree, not the latest branch after this document is added. CI evidence is an existing run on the same SHA, not a new local execution. UNVERIFIED denotes missing execution or incomplete source analysis, not a failed test. Severity measures operational or assurance impact; no Critical defect is established. S/M/L are proposed effort estimates. All frozen V0.9 / historical replay paths are **legacy-protected**.

## A. Does it run, end to end?

| Finding | Severity | Evidence | Proposed action | Effort |
|---|---|---|---|---|
| A1. Core suite: 223 passed, 0 failures/errors/skips; +1 vs supplied 222 baseline. 163.235 s; prior runtime unavailable. | Low | [CI run 48991728292](https://github.com/iblamezzsh-tech/foresight/actions/runs/48991728292/job/150687630593), job 150687630593: `Ran 223 tests in 163.235s`, `OK`, 223 per-test OK lines, 2026-12-12 15:32:50 UTC. | keep | S |
| Studio tests separately: Linux 17 passed/1 skipped in 2.860 s; Windows 18 passed in 5.150 s. Installer smoke and recovery green. | Low | [Studio validation 48811705651](https://github.com/iblamezzsh-tech/foresight/actions/runs/48811705651), jobs 150076498038, 150076498405; .github/workflows/studio.yml:25–37,45–68. | keep | S |
| A2. Three real CLI routes omitted from root argparse help: command-center, autonomous, data. | Med | foresight/__main__.py:30–42 (manual dispatch before parser); docs/command-center.md:11–17,55–59; docs/data-intelligence-v3.md:21,28–30. | document | S |
| CLI help runtime and exhaustive documentation comparison UNVERIFIED. | Med | Local `git ls-remote https://github.com/iblamezzsh-tech/foresight.git refs/heads/main` exited 128: `Could not resolve host: github.com`. No checkout or CLI run. Static parser inventory below. | test | M |
| A3. Existing CI synthetic demo, run and journal command succeed; no proof of complete offline sequence. | Med | CI job 150687630593 successful steps; log `Synthetic data only: data/demo.csv`; .github/workflows/ci.yml:19–23. No forecast/settle/monitor/command-center smoke step in that workflow. | test | M |
| A4. Historical benchmark workflow remains dispatchable and path-triggered despite consumed-window policy; no re-run authorized. | High | .github/workflows/benchmark.yml:2–7,22–23; scripts/benchmark_v09.py:23–58; README.md:63; docs/evaluation-protocol.md:32. | document | S |
| Prospective cycle script is not directly importable against the current main tree: it imports a nonexistent prospective_challenger module; workflow intentionally supplies alias inside frozen checkout. **legacy-protected**. | Med | scripts/research_cycle.py:18; .github/workflows/research-cycle.yml:20–40 copies current foresight/prospective.py to frozen/foresight/prospective_challenger.py before execution; tree has prospective.py, no prospective_challenger.py. Actual frozen cycle runtime UNVERIFIED. | document | S |
| A5. All eight direct core requirements are version ranges, not exact pins. Normal dependency resolution succeeded in CI. | Med | requirements.txt:1–8; job 150687630593 successful pip install, including numpy 2.4.6, pandas 2.3.3, sklearn 1.9.1, scipy 1.17.1, idna 3.22. | document | M |
| Original lock is exact and had a successful isolated installation on PR1; do not change it. New clean-venv resolution and unused/conflicting dependency scan UNVERIFIED. | Med | requirements-research-v09.txt:1–34; .github/workflows/reference-characterization.yml:33–39; [PR1 golden run 48717322368](https://github.com/iblamezzsh-tech/foresight/actions/runs/48717322368/job/149754963885) install step success; original lock idna==3.21 vs ordinary CI idna 3.22, not a demonstrated conflict. | keep / test | M |

### A2. CLI inventory (static only)

All 16 root argparse commands: demo, market, sec, filings, macro, fundamentals, news, run, forecast, settle, compare, promote, rollback, monitor, review-baselines, review-experts (foresight/__main__.py:43–131). The three manually dispatched commands make **19 top-level routes** in total. All 19 individual --help invocations: UNVERIFIED, no execution. README:33–45 documents demo, run, market, sec, news; README:11,23 discusses forecast. Other routes require docs cross-check, not classified as undocumented without exhaustive review.

Nested data commands (foresight/data_cli.py:17–116): import, market, alfred, sec, export, vintage, macro-panel, financial-facts, capture-market, records-import, records-asof, features, records-compare, data-monitor, maintain, records-verify, health, verify, backup, sync, forecast, reconcile. All nested --help UNVERIFIED. Autonomous flags are --config, --cycles, --poll-seconds (autonomy.py:115–123). Command Center flags --report, --registry, --ledger, --model-id, --port, --snapshot, --cycle-journal, --state, --interval (command_center.py:369–379); documented examples in docs/command-center.md:11–17,49–59. Root CLI has no independent journal/evaluation subcommand: these are run's --journal and evaluation in engine/ledger (not missing promises in README:54).

### A3. Smoke matrix

| Step | Evidence / result |
|---|---|
| demo | Existing exact-SHA CI PASS, demo uses seeded RNG 42 and 800 sessions from 2019–2023, __main__.py:18–27. |
| run | Existing exact-SHA CI PASS, synthetic demo file; run_prediction -> engine.run (__main__.py:205–208; prediction.py:243–244). |
| forecast | UNVERIFIED end-to-end: load registry -> predict_saved -> review_state.apply (__main__.py:183–187). |
| journal | Existing CI command PASS with --journal; file contents/row counts UNVERIFIED; append at __main__.py:211–215. |
| ledger | UNVERIFIED sequential execution; forecast only records when --ledger supplied (__main__.py:197–202); settle is separate (169–175). |
| evaluation | UNVERIFIED chained settlement/metrics; engine evaluates holdout (engine.py:216–226); ledger compare/monitor separate (__main__.py:167–180). |
| command_center | UNVERIFIED with actual preceding artifacts; tests/test_command_center.py and tests/test_command_center_ops.py exist; command_center.py:369–407 supports snapshot/read-only serving. |

The CI demo uses ordinary job-local paths, not an independently verified isolated temp registry/ledger or network denial. A future smoke should use one fresh TemporaryDirectory, explicit registry, journal and ledger paths, disable outbound sockets, train on synthetic dates, forecast an origin with future synthetic observations withheld, settle with them, check ledger counts/metrics and run command-center --snapshot against the forecast JSON. Assert nonempty forecast rows, exactly expected journal and ledger cohorts, no unexpected missing evidence, and no writes outside temp. Do not call providers or promotion. No silent skips are ruled out by current evidence.

### A4. Scripts and workflows

All 20 script paths in the pinned recursive Git tree accounted for below. References establish intent, not successful execution. Existing CI ran only the three synthetic benchmark scripts; other scripts were not executed by this audit.

| Script(s) | Reference / execution status |
|---|---|
| benchmark.py | README:63; scripts/benchmark.py:50–71 fetches market data and writes results. Not run. |
| benchmark_v05.py, benchmark_v06.py, benchmark_v07.py, benchmark_v071.py, benchmark_v08.py | Versioned historical scripts; each imports the current run_prediction and provider market (lines 5–8; v08:5–9), so filenames alone do not freeze historical behavior. No direct current workflow found; broader references UNVERIFIED. Historical reproducibility candidates, retain pending provenance review. |
| benchmark_v09.py | .github/workflows/benchmark.yml:23; historical baseline/registry provenance, **legacy-protected**. Not run. |
| archive_inputs.py | scripts/predictive_intelligence_benchmark.py:73–75; network archive collection, not orphan. Not run. |
| capture_observations.py | .github/workflows/observed-evidence.yml:34; actual providers, not run. |
| collect_headlines.py | .github/workflows/preserve-research.yml:56; research-cycle.yml:42; **legacy-protected**, not run. |
| cognitive_benchmark.py, world_model_benchmark.py, predictive_intelligence_benchmark.py | ci.yml:19–21; all synthetic executions successful in job 150687630593. Real modes not exercised. |
| earnings_benchmark.py, event_benchmark.py, factor_benchmark.py, filing_benchmark.py, transfer_benchmark.py | Matching *-research.yml workflows execute each; earnings/event additionally feed archive_inputs.py:21–23. Network/historical, not run. |
| research_cycle.py | research-cycle.yml:37–40 frozen alias contract, **legacy-protected**; direct main import issue above, not run. |
| verify_genesis.py | preserve-research.yml:30; **legacy-protected**, not run. |
| world_state_benchmark.py | Standalone CLI, script:1,9–14; no workflow invocation found, docs references UNVERIFIED. Not run. |

All 14 workflows in tree:

| Workflow | Evidence / status |
|---|---|
| ci.yml | Exact SHA push CI 48991728292 successful. |
| studio.yml | Exact SHA run 48811705651 successful (Linux contracts and Windows installer). |
| studio-release.yml | Exact SHA dispatch run 48991797419 success; signing workflow, not dispatched here. |
| reference-characterization.yml | PR1 run 48717322368 successful; no exact-main run returned by head-SHA listing; separate pinned environment. |
| observed-evidence.yml / research-cycle.yml | Exact SHA scheduled runs 48968904836 / 48970872653 skipped; gating at lines 13 in both, writes research-state when enabled. No live capture attempted. |
| benchmark.yml / predictive-v3.yml | Historical/real-mode workflow references benchmark_v09.py and predictive_intelligence_benchmark.py respectively (benchmark:23; predictive-v3:21). Not triggered. |
| earnings-research.yml / event-research.yml / factor-research.yml / filing-research.yml / transfer-research.yml | Dispatch/path-triggered, corresponding script invocation lines 23 (transfer:24). Current runtime UNVERIFIED. |
| preserve-research.yml | Genesis verification and historical archive jobs, lines 30,37,55–67; **legacy-protected**. Not triggered. |

No workflow absence established. Workflow enabled-state enumeration was rejected by connector (HTTP 400 for /actions/workflows?per_page=100). Main source tree is complete, but workflow runtime is not.

## B. Is it integrated?

| Finding | Severity | Evidence | Proposed action | Effort |
|---|---|---|---|---|
| B6. Architecture document incorrectly says all experts are shadow-only and cannot alter p_up/distribution. Current README is more accurate. | High | docs/project-architecture.md:3–5,64,68 vs README.md:7–23; engine.py:165–180,207–209,337–341; cognitive_core.py:17,128–146. | document | S |
| Architecture misses important current modules/edges in its enumerated eight sections, including cognitive_core, lifecycle, PIT bridge, and Studio. | Med | docs/project-architecture.md:38–55; engine.py:121,162–180,326–327,419,448–450; studio/ and distribution/ in tree; docs/studio-architecture.md exists. | document | M |
| B6. Complete AST import graph, reachability from CLI/engine/tests, and exhaustive bidirectional docs graph UNVERIFIED. Do not label inferred unreachability as dead. | High | Git DNS failure above; Graphify graph_stats reports repository unknown/not indexed for this connection. Direct inspected edges below. | test | L |
| B7. Multiple time, feature, calibration, distribution and loading paths coexist; some are intentional historical/versioned paths, not duplicated dead code. | Med | Evidence in responsibility matrix below. | keep / document / test | M |
| B8. Root help misses delegated routes; stale feature-role documentation in two more places. | High | __main__.py:30–42; docs/information-v2.5.md:3–6 says no primary probabilities modified; docs/project-architecture.md:64,68 says information_v2 exactly zero decision weight; cognitive_core.py:17. | document | S |
| Unactivated protocol must not be presented as implemented feature. | Med | docs/evaluation-protocol.md:3,26–28,40; engine.py:216 uses existing gate; README:70 calls protocol future. | keep / document | S |
| Scheduling wording needs qualification. | Med | README:55 says scheduling not enabled; observed-evidence.yml:3–5,13 and research-cycle.yml:3–5,13 define opt-in schedules; integration-v4.md:16 correctly explains flag. Current schedule runs skipped; no evidence schedules enabled. | document | S |
| B8. Exhaustive public flag/function-to-doc/test mapping UNVERIFIED. | Med | Only selected parsers, README and architecture/contract documents inspected; no full AST or all-doc traversal. | test | L |

### Observed integration edges (source imports, not a complete AST graph)

- __main__ -> core, prediction, registry, engine, ledger, sources (9–15); lazy routes -> command_center, autonomy, data_cli (32–40).
- prediction -> core (18); run_prediction -> engine.run (243–244); engine -> prediction (17): mutual import with delayed wrapper, not evidence of a runtime crash.
- engine -> intelligence, distribution, evaluation, stacking, context, world_state, world_state_v3, unified, online, temporal, cognitive_core (17–32); -> research_hub (162,431), pit_bridge (121,419), lifecycle/reasoning (326–327,448–450).
- intelligence -> legacy prediction.build_panel (20,35–37), world_state and world_state_v3 (92–109), stacking (225–245,279–298); world_state_v3 -> world_state contract (11,39–46).
- research_hub -> factor/event/earnings/filing/transfer/headlines/information_v2/deep/neural_world (13–17); cognitive_core -> prediction/stacking (11–12); lifecycle -> bandit/adaptive_fusion/reasoning (41–54).
- data_cli -> data_intelligence/data_providers (9–10), data_records/features/quality/operations (184–219), data_pipeline (236,242); data_pipeline -> registry/core/engine (70–75); pit_bridge -> warehouse/records/features/clock (10–13).
- command_center -> command_center_ops and command_center_ui (387–407); autonomy -> data_pipeline, ledger, registry, lifecycle (14–20). These are wired even though the original architecture list does not enumerate all of them.
- Dedicated historical research cycle is deliberately wired outside main engine in frozen checkout (research-cycle.yml:20–40). Not an orphan.

### Competing responsibilities

| Responsibility | Default path and alternatives (evidence) | Disposition |
|---|---|---|
| Time/cutoff | Engine uses clock.observation_cutoff (117,429–430) and sessions target_session/latest_completed (343–344). PIT imports same clock (pit_bridge.py:13). README:47 explicitly distinguishes legacy next-calendar-day, archive next-session and receipt-aware policies. data_features.py:13 origins and information_v2.py:293 panel have separate temporal contracts. | Keep distinct semantics; test parity only where intended. No universal-clock refactor proposed during audit. |
| Feature building | intelligence.panel defaults world_version=3, calls _legacy_panel -> prediction.build_panel -> core.features, then V2 build and V3 additions (intelligence.py:20,35–37,87–109; prediction.py:31; core.py:70). Saved inference chooses schema from registered features (engine.py:412–428). Optional PIT augmentation separate (419–424). | **legacy-protected** V1/V2 and schema selection. V3 extends, not replaces, V2. |
| Calibration | Current engine uses stacking.fit_calibration_policy and apply_calibration (engine.py:143–153), online selection/replay (156–161), cognitive fit (169–179). prediction.fit_calibrated/estimate (143,165) are older alternative helpers; full caller analysis UNVERIFIED. intelligence.fit_calibrator (272) is still used by stacking:91. | Keep default/gate and replay; investigate older helpers without removing. |
| Distribution/risk | Current engine uses unified.fit_unified/unified_forecast/unified_score (181,209,217,341). unified imports distribution.scale/distribution_metrics (8). Older distribution.fit_distribution and predict_distribution (30,57) coexist and engine imports them (20); full call sites UNVERIFIED. | Do not remove on import evidence alone; protect replay-dependent schemas. |
| Data loading | Plain CSV core.read_prices/read_events (__main__.py:185,205); warehouse data_pipeline.forecast delegates to same reader and predict_saved (data_pipeline.py:70–75); sources.market/sec vs data_providers.collect_market/collect_sec (sources.py:18,40; data_providers.py:45,126) are different transport/persistence paths. | Keep; transport parity tests plus broader integration tests. |
| Report building | Engine forecast_panel/predict_saved (330,406) -> lifecycle.annotate (450), optional CLI review_state and ledger feedback (183–202). Command Center consumes reports/read-only snapshots rather than rebuilding p_up (command_center.py:265,369–407; docs/command-center.md:19–26). | Keep one model report source, document adapter differences. |

## C. Old vs final code, dead code

| Finding | Severity | Evidence | Proposed action | Effort |
|---|---|---|---|---|
| C9. Branch coverage, vulture, full AST unused-name scan NOT RUN. No defensible zero-coverage/dead-symbol list. | High | Checkout failure; ordinary CI ci.yml:18 uses unittest, no coverage output. Graphify unavailable for this repo. | test | L |
| C10. Legacy versioned feature paths demonstrably active in training and replay. | High | intelligence.py:87–109; engine.py:412–428; world_state_v3.py:11,39–46. **legacy-protected**. | keep | S |
| Older benchmark filenames are not version locks: historical scripts call current run_prediction. | Med | scripts/benchmark_v05.py:7, v06.py:7, v07.py:7, v071.py:7, v08.py:7; prediction.py:243–244 delegates to current engine. | document | S |
| Older prediction helpers and distribution functions may be superseded for new training, but full usage is UNVERIFIED. | Med | prediction.py:115,143,165,225; core.py:107,121; distribution.py:30,57; current engine.py:147–153,181,209. | test | M |
| C11. Six open PRs, two stacked routing PRs intentionally unmerged. | Med | GitHub pulls API on 2026-12-12: #10 information V2.6, #12 real predictive stage 1, #13 multimodal discovery, #22 PR3a, #23 PR3b, #24 consumed-window/no-skill design. No merges or changes to these. | keep | S |
| Several branch tips are fully contained in pinned main, candidates for branch housekeeping after provenance review. | Low | GitHub compare API against pinned main: audit/pr0-readme-hotfix 0 ahead/28 behind; pr1-current-reference-characterization 0/14; pr2-report-roles 0/23; pr4-expert-failure-boundary 0/19; pr6-clock-transport-tests 0/25; feat/studio-runtime 0/12. | document | S |
| PR3a and PR3b diverged, not stale/merged. | High | Same compare API: audit/pr3a-frozen-routing 1 ahead/14 behind; audit/pr3b-candidate-chronology 2 ahead/14 behind. Do not touch. | keep | S |
| Root license file absent in complete main tree. | Med | Recursive Git tree SHA 739afbfa1bec02b73ab5fde834f58e61c9703d4b, truncated=false, no LICENSE/COPYING path. Legal licensing status otherwise UNVERIFIED. | document | S |
| No large (>1 MiB) committed blob or tracked model/ledger artifact in inspected main tree; largest blob studio/ui/Main.qml 48,909 bytes. Other branches/history and generated status UNVERIFIED. | Low | Same full Git tree; no tracked data/ or artifacts/ paths. | keep | S |
| Ignore coverage gaps for branch coverage, packaging and local DB artifacts outside data/artifacts. | Med | .gitignore:1–9 covers .venv, __pycache__, pyc, env, data, artifacts, pytest cache; no .coverage, htmlcov/, build/, dist/, *.sqlite or *.db. studio.yml:50–51,63–67 uses build/ and dist/. | document | S |
| Secrets scan incomplete. Sample SEC contact is placeholder and API key blank; inspected source reads SEC_USER_AGENT from environment. No credential disclosure in report. | High | .env.example:1–3; sources.py:40–43; data_providers.py:129–131,195–197; studio-release.yml:59–61 handles signing key via environment. No full code/history/log/fixture secret scan, so no assertion of absence. | test | M |
| Main branch reports no traditional branch protection; rulesets not checked. | Med | GitHub branches/main API: protected=false, protection.enabled=false, required_status_checks.enforcement_level=off. CI is not proven enforced. | document | S |

31 branch tips returned, six open PRs before audit branch creation. Full stale-branch classification outside the eight comparisons is UNVERIFIED; preserve research-state and any frozen/provenance references. Version/TODO/FIXME/HACK/XXX, commented-out blocks, duplicate helpers, unused constants/config keys: full inventory UNVERIFIED. Stale docs are verified in B; do not infer additional removed behavior.

### Candidate-removal list ranked by safety

| Rank / category | Candidate | Rationale |
|---|---|---|
| 1 — Safe to delete now | None established. | No combined AST, branch coverage and historical usage proof. |
| 2 — Needs deprecation step | Fully merged branch refs listed above, excluding any retained provenance/replay references. | Ahead=0 is containment, not evidence refs are unused; obtain approval and check workflows/tags/links. |
| 2 — Needs deprecation step | Historical benchmark_v05/v06/v07/v071/v08 and older calibration/distribution helpers. | Potentially obsolete for new-model routing; exact legacy/consumer usage UNVERIFIED. Document original commits and verify replay before even considering removal. |
| 3 — Protected | V0.9 lock, frozen original commit, research-state, genesis verification, historical scripts/registry/ledger replay, V1/V2 feature semantics, saved-schema checks, existing online replay policies. | Explicit audit rule; reference-characterization.yml:23–50; research-cycle.yml:20–40; engine.py:412–428. No removals. |
| 3 — Keep wired shadow | research_hub, eligible cognitive arms, legacy event/earnings/filing/headline diagnostics, bandit and adaptive fusion. | engine.py:162–180,431–450; lifecycle.py:41–54; cognitive_core.py:17. Shadow is not dead. |

Classification requested in C9: (a) truly dead: none proven; (b) legacy-protected: as above; (c) test-only production symbols: UNVERIFIED (reference_characterization.py itself is a dedicated workflow test, not dead); (d) experimental/shadow but wired: research_hub and listed experts, bandit/fusion; (e) wired but never exercised: UNVERIFIED without branch coverage; scheduled jobs skipped on the observed run only, not proof of never exercised.

## D. Contract checks

| Finding | Severity | Evidence | Proposed action | Effort |
|---|---|---|---|---|
| D12. Synthetic reference-only hex equality has passing focused unit tests. Not authentic original-input golden equivalence. | Med | tests/test_research_failure_boundary.py:67–73 verifies .625 hex invariant with optional exception; :134–143 missing/failed arm fallback hex and reference weight; tests/test_report_roles.py:42–71 verifies annotation does not change p_up hex. Core suite exact-SHA CI passed. | keep / test | S |
| Separate frozen/current characterization previously passed, using six pinned synthetic hex expectations; exact current-main dedicated golden UNVERIFIED. | High | PR1 [run 48717322368](https://github.com/iblamezzsh-tech/foresight/actions/runs/48717322368/job/149754963885) successful isolated install and exact-hex step; tests/reference_characterization.py:41–69; docs/reference-characterization.md:3–5; tests/test_reference_manifest.py:7–18 explicitly authentic_v09_replay=false. Original December 9 input snapshots missing per docs. | test / keep | M |
| Raw zero and effective weight separation is implemented and correctly stated in README and cognitive/integration docs. Older architecture/information docs contradict. | High | research_hub.py:29–31,306,334; lifecycle.py:8–39; README:9,23; docs/cognitive-core.md:5; integration-v4.md:8; tests/test_report_roles.py:42–71,80–111; conflicting project-architecture.md:3–5,64,68 and information-v2.5.md:3–6. | document | S |
| Static primary probability path accepts only five eligible arms under validated gate, retains reference weight >=0.20; other expert feedback is annotated after probability computation. | High | cognitive_core.py:17–21,128–146,156–162; engine.py:337–341,384–385,439–450; lifecycle.py:41–54. Focused tests above green; universal absence of any unobserved mutator across all paths UNVERIFIED. | keep / test | M |
| Default forecast does not yet select authentic V0.9 automatically; model ID explicitly required, saved policy followed. | High | __main__.py:86–95,183–185; README:7–21; PR #22 open. Not a silent regression relative to current README. | keep / document | S |
| D13. Full CLI-to-command-center seam not demonstrated by CI. | High | ci.yml:18–23 stops after run+journal; unit tests cover individual components but this full chain was not run. | test | M |
| No automated root/subcommand help smoke or coverage report in main CI. | Med | ci.yml:17–23; delegated commands __main__.py:30–40. | test | S |
| No complete docs-to-code contract test; existing test checks selected tokens, not all architecture docs. | Med | tests/test_documented_contract.py:8–36 only README and evaluation-protocol. Verified contradictions in B. | test | M |
| Modules without tests / complete seam gap enumeration UNVERIFIED. | Med | Tree contains tests for engine, clock adapters, transport parity, lifecycle, research failure boundary, report roles, reference manifest, Command Center and Studio; full AST test reachability/coverage not available. | test | L |

### Verdict

**Foresight is substantially integrated in the inspected default training/saved-inference paths, but repository-wide coherence is not established; old documentation is shadowing the final architecture, while old code is partly an active dependency rather than dead.** Three strongest facts: (1) exact-main CI records 223 passing core tests plus a successful synthetic run/journal and separate Studio Windows validation; (2) engine actually wires online replay, cognitive gate and unified distributions together, with saved bundle schema selection preserving older feature behavior; (3) current architecture documentation still contradicts the five-arm cognitive gate, and neither comprehensive branch coverage nor the entire offline operational chain is proven. No predictive-edge or authentic-original-input equivalence claim follows from this audit. Highest next priorities: reconcile role docs, add isolated CLI-to-ledger-to-Command-Center smoke, and run branch coverage plus actual AST reachability before deprecating anything.

### What could not be verified and why

- Independent fresh full suite, CLI --help executions, offline full-chain smoke and isolated current-main coverage: direct Git checkout failed (exit 128, DNS), no mounted source checkout. GitHub API returned source and existing CI evidence, but is not an execution environment. Previous 222-test runtime was not supplied.
- Full AST graph, Vulture, unused names/config/constant and comment-marker inventory, comprehensive CLI/function-to-doc crosswalk and per-function coverage/test-gap matrix: same limitation; Graphify returned unknown repository for Foresight. Selected file evidence is not an exhaustive substitute.
- New clean venv dependency lock resolution/conflicts/unused deps: no fresh checkout/package-install test; prior CI install evidence only.
- Remaining script and workflow runtime: historical/provider/write-capable tasks intentionally not run; current workflow list endpoint rejected. No 2025 benchmark re-run or tuning.
- Exact main frozen golden, original-input authentic replay, full-gate negative-path coverage: prior PR1 synthetic characterization only; original inputs missing according to manifest/docs. Current main CI did not enumerate a dedicated golden for that SHA.
- All branch staleness, tags, full historical blob inventory, full secrets scan (including logs and fixtures) and licensing/ruleset state: only current tree, selected source and eight branch comparisons were inspected. No security clearance implied.

**Stop condition:** this report is the only intended changed file. No production changes or removals. Merge this docs-only PR only after its own applicable CI is actually green; never infer success from the base branch or from an absent/pending check.
