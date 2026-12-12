# Frozen reference runtime profile — 2026-12-12

This is a synthetic compatibility characterization, not a rerun of the consumed 2025 benchmark or evidence of predictive performance.

## Evidence
- Successful strict replay: [48993466437](https://github.com/iblamezzsh-tech/foresight/actions/runs/48993466437). Ubuntu 26.04, AMD EPYC 9V74, both OpenBLAS libraries report SkylakeX and two threads. Original/current, two replays each, equal pinned hex.
- Failed strict replay: [48994910246](https://github.com/iblamezzsh-tech/foresight/actions/runs/48994910246), both attempts. AMD EPYC 7763, Haswell, no AVX-512. Original/current agree exactly, but AMZN is one ULP below and META one ULP above the pinned values. Python and pinned dependencies match. CPU dispatch is a strong explanation, not yet an isolated causal proof.

## Configuration
Pin Ubuntu 26.04 and Python 3.11.18; keep existing exact dependency lock. Validate CPU capabilities before selecting any AVX-512 kernel. Pin SkylakeX, two OpenBLAS/OpenMP threads, no dynamic OpenMP and Python hash seed 0 for the characterization subprocess only. Check actual loaded BLAS version, architecture and thread counts; record NumPy runtime dispatch and installed package versions. Original/current replay and all exact golden assertions remain unchanged.

## Limitation
A standard GitHub-hosted x64 runner does not guarantee an AVX-512 CPU. If the host is incompatible, the job fails explicitly as REFERENCE_ENVIRONMENT_UNSUPPORTED before forcing a kernel; this is not a passing or skipped golden test. A consistently available compatible runner is needed for a guaranteed scheduling-level solution. Do not regenerate golden hex, retry until green, relax assertions, or alter the frozen artifact. A successful replay under this pinned profile must be observed before claiming the fix reproduces the golden.

The profile applies only to this test. The Studio desktop and production AI code remain unchanged. No real market benchmark is executed.
