# Foresight Studio / foundation release candidate

Studio is a separate package; it does not change prediction, registry or
ledger algorithms. It imports the existing Command Center read model in a
supervisor process, never in Qt's GUI thread. Local inherited stdio is the
versioned IPC transport, replacing a public localhost server. This first
implementation uses a private child process instead of a separately installed
Windows service or named pipe; it does not run after machine shutdown.

## Ownership and invariants

- Qt Quick presentation: overview, inference, training, data, model registry,
  queue and incidents. No model fit, network download or database query on GUI.
- Supervisor: single workspace OS lock, bounded protocol frames, 20 queued
  jobs, one native writer at a time, independent child-held writer lease, conservative resource admission. A restarted supervisor refuses to overlap an orphaned native writer. SQLite
  persists job intent and state. Queued cancellation only. A disconnected UI
  stops admissions and drains the active native operation. Unexpected crash
  marks previous running work interrupted; no unsafe automatic scientific replay.
- Native CLI adapter: typed allowlist, subprocess without shell, workspace
  relative trusted inputs, original three-session train/forecast; model outputs
  remain original probabilities. Inference intentionally does not write the
  prospective ledger. Market and demo data go to unique job directories.
  Autonomous config is deliberately disabled pending native clock/receipt
  integration. No promotion, execution or arbitrary command runner.
- Workspace: separate from installed runtime; registry, native reports, ledger,
  experiment history, job DB and monitoring DB have distinct owners. Report
  publication uses atomic replace. Native stdout and stderr stay in job dirs.
- Existing monitoring: persistent incident history via Command Center Store,
  separate from job DB. UI shows a bounded projection, not full heavy reports.
- Resource policy: one worker, conservative available-RAM/disk admission and
  BLAS thread limits. No hard process memory limit, Windows Job Object,
  priority/preemption or measured performance certification yet.
- Install: versioned per-user install directory, Python and dependencies in
  candidate package, workspace retained. Windows CI relocates the runtime,
  smoke-tests Qt and compiles an installer artifact. No publishing or signing
  secrets assumed. Dependency inventory is not a fully locked reproducible build.
- Update trust: offline Ed25519 signed-manifest verification, expiry, sequence
  and installer SHA-256 validation. Opt-in hourly release discovery and signed staging are implemented; no requests until a separately provisioned public key exists. The private GitHub transport token is environment-only. Automatic activation is disabled pending recovery launcher and end-to-end fault tests.
  An unsigned CI artifact is a candidate, not an automatically trusted release.
- Existing model bundles require their original dependency versions. No
  automatic conversion of joblib or bypass of the registry's runtime checks.

## Start from source

    python -m pip install -r requirements.txt -r requirements-studio.txt
    python -m studio

Use a trusted workspace-relative CSV or collect market data with the native
adapter. Completed data job paths appear in Operations. The default workspace
on Windows is %LOCALAPPDATA%/Foresight Studio/workspace.

## Acceptance gates

Linux and Windows contract tests; real Windows relocated runtime smoke and
installer compile. Still required before stable publication: install on clean
Windows VM, GUI responsiveness benchmark on 8 GiB hardware, hard process
containment, abrupt power loss recovery, workspace backup/restore, native
autonomous job contracts, signed end-to-end update/rollback and endurance
tests. No test should be represented as evidence of future predictive skill.


## Release operator workflow

After the Windows candidate passes clean install and acceptance tests, choose
a strictly increasing sequence and a new semantic version. The offline
distribution/sign_release.py utility produces the signed metadata. The operator
must protect the signing key independently and provision the raw 32-byte
public key at updates/release-trust.pub, sibling to the workspace. Upload the
installer, studio-release.json and studio-release.sig as assets of the stable
GitHub release. Never publish the private key or embed a private-repository
token. The updater uses the current user's FORESIGHT_RELEASE_TOKEN only if
provided, and does not transmit it to redirected CDN hosts or native workers.
The current candidate stages verified installers but does not execute them.
The sequence floor lives in the local staging pointer and does not protect
against a malicious local user deleting trusted state. Full TUF role separation
and threshold signing remain future work.

## Studio 0.2 desktop experience

A cohesive dark research workstation with keyboard navigation (Ctrl+1 through Ctrl+7), semantic status labels, responsive scrollable pages, bounded native forecast rows and probability bars, explicit empty states and resource warnings. Completed datasets can be sent directly into training or prediction; model IDs are selectable from the registry. Operations supports queue filtering, job details, safe folder opening and clipboard actions. UI signals isolate changing resource telemetry from stable jobs and snapshot data. No AI algorithms, worker admission thresholds or update activation policies were changed. The Windows desktop smoke visits all seven pages before shutdown. The candidate still needs visual QA on actual Windows hardware.

## 0.3 managed activation

The initial installer shortcut anchors a launcher in the initial runtime. Subsequent signed installers run silently into fresh version slots, without replacing the shortcut or workspace. A disposable workspace smoke probe precedes activation; a startup handshake commits the active slot only when the new UI and monitor are ready. Failed candidate sequences are blocked and the old slot is retained. No automatic data-schema migration or rollback of research writes is permitted. Update installation is opt-in (checkbox); private repository access uses per-user Windows DPAPI and independently pinned Ed25519 key. Signed release channel still needs operator provisioning. Old bootstrap runtime must not be uninstalled. Recovery covers activation failure, not arbitrary later application bugs or malicious local tampering.

Update shutdown uses an atomic supervisor idle handshake, not a stale UI resource reading. Automatic installation is explicitly enabled in Settings. Windows CI also attempts real silent installation of the signed candidate into a disposable slot and verifies the old runtime and workspace remain unchanged.


## First installation and signed release provisioning

1. Run the validated 0.3 installer once. Keep its initial bootstrap slot;
   all future signed updates use the stable shortcut and fresh slots.
2. A maintainer generates a signing key offline using
   python -m distribution.generate_release_key --out <private-path>.
   Store the base64 of that raw private key in GitHub's protected
   studio-release environment as STUDIO_SIGNING_KEY_B64; set the verified
   public hex as STUDIO_TRUST_KEY_HEX environment variable. Never commit
   the key or paste it into chat. Keep a secure offline backup.
3. After a main push's Studio validation succeeds, manually dispatch
   Studio signed release with that exact run ID and a monotonically increasing
   sequence. It signs the already-tested Windows candidate, not an untested
   rebuild. Existing tag cannot be replaced by this workflow.
4. In Software Updates, pin the independently verified public hex and,
   for a private repository, save a fine-grained read-only Contents token.
   Enable automatic installation if desired. Thereafter no manual installer
   download is required for compatible signed releases.
5. Release scripts must bump studio.VERSION. The Windows artifact name and
   installer version derive from that value in CI.

A working signed channel requires the maintainer's secret/variable and a real
published release. CI fixtures deliberately use throwaway keys. The bootstrap
is not silently replaced, and no update is allowed while a native job is
queued/running. Full automatic publishing on every main commit is intentionally
not enabled: only explicitly validated and signed versions are distributed.


## Engine / Command Center / Studio integration candidate

The ordinary forecast job remains ledger-free. A separate explicitly confirmed
record job forwards the existing native forecast --ledger operation; Engine
retains the synthetic-model, session-clock, cohort and immutable-record checks.
Settlement uses the existing native settle command against the managed
workspace ledger and applies across all eligible models, not only the model
in the latest report. A failure after a native write may require operator
reconciliation: inspect the durable job log and ledger, never retry blindly.
No existing historical results are migrated or rewritten.

The monitor reads the existing Command Center snapshot, refreshes after
successful jobs, and projects bounded per-symbol contribution roles and
effective weights from native reports without recomputing them. Missing or
invalid metadata is displayed as unavailable. The Studio GUI shows the
actual report model separately from the model chosen for future inference.
A monitoring error marks the previous snapshot stale.

The Windows installer already copies both complete packages (foresight and
studio); it does not bundle a user's data or trained models. The signed
release still requires the existing validated distribution process. This
candidate does not enable arbitrary research directories, PIT configuration,
autonomy, promotion, or automatic training. Those require managed data and
receipt contracts and separate review. No new predictive skill is claimed.


### Integration audit (main 13a8c0134ccfc4c2b803aba912dce289972eaa7a)

| Capability | Native entrypoint / owner | Studio before candidate | Candidate / remaining gate |
|---|---|---|---|
| Runtime packaging | distribution/build_windows.ps1 copies foresight and studio into private CPython | Both packages included by build | Existing relocated runtime and installer CI; clean physical PC not verified |
| Demo and price collection | foresight CLI demo / market | Typed jobs through supervisor and native worker | Preserved; no new provider calls in tests |
| Model fit and registration | run / prediction / engine / registry | Three-session price-only job | Preserved; optional events, research and PIT inputs still CLI-only |
| Saved inference | forecast / registry.load / engine.predict_saved | Explicit model ID; no ledger | Preview preserved; separate confirmed native record job |
| Cognitive and information experts | engine / research_hub / cognitive_core / lifecycle | Calculated by engine when compatible inputs exist; weights not displayed | Bounded native contribution_roles and abstention projection; no weights inferred for old reports |
| Prospective ledger | forecast --ledger / ledger.record | No recording job; settlement adapter not exposed | Explicit recording and settlement controls, no bypass of native validation |
| Evidence monitoring | command_center.snapshot / command_center_ops.Store | Shared read model, periodic polling | Refresh after completed jobs; model-scoped evidence and stale-monitor warning |
| Data Intelligence warehouse | data_cli / data_pipeline / pit_bridge | No managed configuration | CLI-only; needs trusted data import and receipt-aware configuration |
| Autonomous workflow | autonomy | Explicitly rejected by Studio contract | Remains disabled until clock/path/receipt safety reviewed |
| Registry promotion / rollback / review | native ledger / registry / review_state | Display only | Explicitly not enabled; maintainer-reviewed research evidence required |
| Releases | launcher / updater / distribution | Signed staged installer and managed activation | No new signed release from this PR; exact-head CI and maintainer approval first |

Evidence is source inspection and candidate tests, not a completed desktop
acceptance run. No assertion is made that the currently published installer
contains the new candidate functionality. The package does not include
historical model artifacts or user datasets. The installed engine version
and GitHub main are different until a new validated signed release is
published and applied.


## Studio 0.5 managed research control plane

Warehouse jobs use the native data CLI with a fixed workspace database:
CSV prices/events/vintages import with user-supplied provenance, market
collection, explicit cutoff export, health and verification, and observed
snapshot inference. A single confirmed autonomous cycle builds its own
restricted config from the selected model, dataset and ticker universe;
the native clock, freshness, real-model and ledger validation remain
authoritative. Outside-window and already-recorded receipts do not imply a
new forecast; collection/cycle failures are visibly failed jobs. No arbitrary
configs, background scheduler, automatic promotion, or credential
entry is enabled. Experiment Lab delegates compare and baseline/expert
reviews to the native CLI with explicitly chosen prospective dates after
2025. Results remain available as job-local native JSON; the UI does not
calculate or certify predictive skill. Full PIT/record-store configuration,
provider-specific credential management and automatic scheduling are not
included. No historical evaluation is rerun by CI tests.

An optional explicitly selected continual-research mode routes the native
checkpoint recovery output into the current job directory. No promotion or
background scheduler is enabled; the existing ledger controls determine
whether research is due and whether enough evidence exists.
