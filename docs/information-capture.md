# Information capture and validation (V2.3)

No schedule, paid API, or external inference is enabled. Local SQLite capture
is transactional, retains content revisions, and records per-source status.
It is not tamper-proof and local clock correctness must be audited. Repeated
unchanged payloads keep their first observed timestamp. Revisions are new
observations, not overwrites. Raw titles may be retained only when permitted by
source terms. SEC XBRL facts are limited to listed tags and exact reporting
periods; no analyst estimates, annual-to-quarter conversion, or full document
semantic parsing is fabricated.

Create a local JSON universe (example, not an investment recommendation):

    {"AAPL":{"cik":320193,"aliases":["Apple Inc","Apple"]}}

Use only accurate, nonambiguous aliases; news titles mentioning several
configured symbols or no configured symbol are excluded. Unknown publishers
share one unverified lineage. SEC validates CIK and reported ticker mapping.
Acceptance time is not a public dissemination guarantee: the later observed
time after the two requests is the availability constraint.

    python -m foresight.information_capture collect --db data/info.db --universe data/universe.json --sec
    python -m foresight.information_capture collect --db data/info.db --universe data/universe.json --yahoo
    python -m foresight.information_capture export --db data/info.db --out data/research/information.jsonl --start 2026-01-01T00:00:00Z --end 2027-01-01T00:00:00Z

Set SEC_USER_AGENT to a genuine descriptive contact email. Yahoo is unofficial;
verify its terms and coverage. Empty, partial and error statuses are not proof
that no events exist. Export is atomic and bounded by the model size limit.
Only observations actually captured during the interval are exported.

References:
- https://www.sec.gov/search-filings/edgar-application-programming-interfaces
- https://ranaroussi.github.io/yfinance/reference/api/yfinance.Ticker.get_news.html

The model splits chronological, purged training keys into base fit,
calibration and selection when feasible. It does not learn from the external
holdout. It chooses among identity, sigmoid, half sigmoid and neutral shrink
using only internal selection log loss. If insufficient, it explicitly marks
the model uncalibrated. Reliability bins on matched holdout rows are
descriptive, not proof of future calibration.

Remaining evidence: independent source completeness, semantic/entity gold
labels, observed historical coverage, prospective outcomes, all-baseline
evaluation, and reviewed promotion. The expert remains zero-weight.

V2.4 exports a stable document_key alongside the revision ID. Feature generation selects the latest observed revision of a source document at each cutoff; ambiguous simultaneous versions remain visible to conflict checks. Historical exports remain available and unchanged.

Capture rejects a backwards clock per symbol/source. Reappearance of an older payload after a revision is recorded as a new observation; same-batch conflicts are rejected transactionally.
