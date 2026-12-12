# Validation record — candidate

Baseline: 06e8849fb6e10b9a029967b4651cd3f3c39f4632.

The isolated runtime could not resolve github.com, so a local clone and full
suite execution were blocked. Repository changes were authored through the
authorized GitHub connector. The existing GitHub Actions CI runs the full core
suite plus synthetic benchmarks. Check the exact PR head run before review;
this document does not represent a completed run.

New tests in tests/test_data_foundation.py cover synthetic market acquisition,
bounded exchange-calendar range, per-ticker start, checkpoint resume, forced
idempotent replay, genuine observation cutoff, warehouse/record integrity,
future-range rejection, failure-aware snapshot cache, independent provider
configuration blockers, and CLI validation/news partial exit.

Reproduce from a clean checkout with dependencies installed:

```sh
python -m unittest discover -s tests -p test_data_foundation.py -v
python -m unittest discover -s tests -v
/usr/bin/time -v python -m unittest discover -s tests -p test_data_foundation.py -v
```

The last command is Linux-specific and measures fixture process RSS, not
production bootstrap memory. On the target Windows PC use an external process
monitor for RSS and disk usage. Record actual environment, data ranges,
elapsed time, peak RSS and disk size. No performance threshold is certified here.

No genuine Yahoo, ALFRED, or SEC dataset was acquired or verified during this
candidate implementation. Live connectivity, coverage, 99% target, 4 GB RSS,
complete training/inference parity, full provider smoke tests and independently
verified source evidence are unverified. The fixture is synthetic and cannot
establish these properties. Exact-head CI must be checked separately; do not
merge until all applicable gates and maintainer authorization are satisfied.
