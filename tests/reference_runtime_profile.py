"""Fail closed unless the synthetic frozen-reference replay has its known CPU profile.

No forecasts, fixture, artifact or expected hex values are changed here.
Run --cpu-only before forcing any AVX-512-dependent numerical kernel.
"""
import argparse
import json
import os
import platform
from pathlib import Path

# Capabilities present on the successful run 48993466437 (EPYC 9V74).
# Check every CPU visible to the process, not just the first /proc entry.
REQUIRED_FLAGS=frozenset(
    "avx avx2 fma bmi1 bmi2 avx512f avx512dq avx512cd avx512bw avx512vl "
    "avx512ifma avx512vbmi avx512_vbmi2 avx512_vnni avx512_bitalg "
    "avx512_vpopcntdq avx512_bf16 gfni vaes vpclmulqdq".split()
)
EXPECTED_BLAS={"0.3.30","0.3.31.188.0"}


def cpu_records(text):
    records=[]
    for block in text.strip().split("\n\n"):
        row={}
        for line in block.splitlines():
            if ":" in line:
                key,val=line.split(":",1)
                row[key.strip()]=val.strip()
        if "processor" in row:
            records.append(row)
    return records


def verify_cpu(records,affinity,machine):
    if machine!="x86_64":
        raise RuntimeError("Reference environment requires x86_64")
    available=[r for r in records if int(r["processor"]) in affinity]
    if {int(r["processor"]) for r in available}!=set(affinity) or len(available)<2:
        raise RuntimeError("Reference requires at least two fully described logical CPUs")
    missing=sorted(set().union(*(REQUIRED_FLAGS-set(r.get("flags","").split()) for r in available)))
    result={"models":sorted({r.get("model name","unknown") for r in available}),
            "logical_cpus":len(available),"missing_flags":missing}
    print("REFERENCE_CPU "+json.dumps(result,sort_keys=True),flush=True)
    if missing:
        raise RuntimeError("REFERENCE_ENVIRONMENT_UNSUPPORTED: missing CPU features: "+", ".join(missing))
    return result


def verify_pools(pools):
    blas=[p for p in pools if p.get("internal_api")=="openblas"]
    if len(blas)!=2 or {p.get("version") for p in blas}!=EXPECTED_BLAS:
        raise RuntimeError("Reference requires the two recorded NumPy/SciPy OpenBLAS versions")
    if any(p.get("architecture")!="SkylakeX" or p.get("num_threads")!=2 for p in blas):
        raise RuntimeError("Reference requires SkylakeX OpenBLAS kernels with two threads")
    omp=[p for p in pools if p.get("user_api")=="openmp"]
    if not omp or any(p.get("num_threads")!=2 for p in omp):
        raise RuntimeError("Reference requires two OpenMP threads")


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--cpu-only",action="store_true")
    args=p.parse_args()
    if platform.python_version()!="3.11.18":
        raise RuntimeError("Reference requires Python 3.11.18")
    verify_cpu(cpu_records(Path("/proc/cpuinfo").read_text()),os.sched_getaffinity(0),platform.machine())
    if args.cpu_only:
        return
    required={"OPENBLAS_CORETYPE":"SkylakeX","OPENBLAS_NUM_THREADS":"2","OMP_NUM_THREADS":"2",
              "OMP_DYNAMIC":"FALSE","PYTHONHASHSEED":"0"}
    if any(os.environ.get(k)!=v for k,v in required.items()):
        raise RuntimeError("Reference numerical environment variables are not pinned")
    import numpy as np
    import scipy.linalg
    import sklearn
    from threadpoolctl import threadpool_info
    print("REFERENCE_RUNTIME "+json.dumps({"python":platform.python_version(),"libc":platform.libc_ver(),
          "numpy":np.__version__,"scipy":scipy.__version__,"sklearn":sklearn.__version__},sort_keys=True),flush=True)
    np.show_runtime()
    pools=threadpool_info()
    print("REFERENCE_POOLS "+json.dumps(pools,sort_keys=True),flush=True)
    verify_pools(pools)
    print("REFERENCE_ENVIRONMENT_VERIFIED",flush=True)


if __name__=="__main__":
    main()
