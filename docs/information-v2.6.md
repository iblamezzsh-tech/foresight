# Information Intelligence V2.6

New observed-time memory (180 calendar days), fiscal-quarter trend features,
bounded representative-based near-duplicate story clustering, and a
first-release consensus-vintage diagnostic. The existing V2.5 feature
columns remain available for older V2.5 fitted artifacts; the new feature
version is included in the existing research input identity. No other
Foresight section or primary forecast is altered.

Memory features require current evidence, and use only revisions observed
and published before the same close cutoff. Quarterly growth requires
explicit start/end, 75–105 day intervals, adjacent quarters and compatible
units. Ambiguous facts abstain. This is sequential quarter growth, not YoY.
Story matches preserve numerical and claim-status differences. The
first-publication consensus check is a new diagnostic feature, not a verified
vendor consensus archive; the old surprise features are retained for legacy
compatibility. A bounded nonlinear gradient-boosted candidate is trained
only when there are 500 rows and 180 distinct dates in base-fit data;
the existing purged calibration and model selection compare it against
linear alternatives. No automatic promotion or new dependency.

No real-world 9/10 score is certified. Licensed observed data, human gold
labels, live capture, and independent prospective comparison remain gates.

V2.6 excludes the old per-metric surprise columns from new fitted models and uses strict first-release per-metric estimates. A read-only `python -m foresight.information_event_study --information data/research/information.jsonl --prices data/prices.csv --market CTX:QQQ --cutoff ISO_TIMESTAMP` estimates market-adjusted reactions versus prior non-event windows. It uses only matured sessions and reports descriptive block intervals; it is not causal evidence, nor are price vintages independently certified.

First-release checks also consult earlier observed event identities outside the 72-hour current-document window (bounded by the 180-day panel history). This still cannot establish a complete historical source vintage. The nonlinear candidate and V2.5 feature compatibility have explicit regression tests.
