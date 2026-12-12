# Canonical forecast routing (PR3a)

Default `forecast` uses the designated frozen model `b2a08f6413ca3637d657a4b3` through the original clean source commit and a separate Python 3.11.18 venv with the exact original dependency lock. The golden is a **current-reference characterization**, not authentic December 9 replay. Earlier CI found one-ULP differences for AMZN and META; subsequent repeated runs on AMD EPYC 9V74 matched exactly. The cause of the earlier variation is not established. The CLI therefore runs the strict pinned golden in the actual reference runtime before any forecast; mismatch is a hard failure, never a fallback. It checks artifact SHA-256 and source identity before loading, does not install anything, and never trains the frozen reference.

Example (paths must exist locally):

```sh
python -m foresight forecast --registry /path/to/copied/registry --prices prices.csv --events macro.csv --reference-python /path/to/original-venv/bin/python --reference-source /path/to/original-checkout
```

On Windows use the venv's Scripts/python.exe. Reference flags can also come from FORESIGHT_REFERENCE_PYTHON and FORESIGHT_REFERENCE_SOURCE. Explicit --model-id must match the designated reference. Original V0.9 lacks observed-before, PIT and research-dir CLI support, so those options fail closed in reference mode. Existing saved bundles keep their stored inference behavior via explicit `--model-family legacy-replay --model-id ID`. Candidate forecasts require `--model-family 2.0-cognitive --model-id ID` and a registered bundle explicitly marked with that family; PR3b supplies the new training contract. A model's engine version alone is not its family. No change to existing registered bundles or their model IDs. The current `run` training API is not the frozen default forecast and is not changed by this PR.
