"""Conservative admission control for an 8 GB local workstation."""
import os
import shutil

MIN_FREE_DISK = 2*1024**3
MIN_AVAILABLE_RAM = 2*1024**3


def measure(root):
    import psutil
    memory=psutil.virtual_memory()
    disk=shutil.disk_usage(root)
    return {"ram_total":memory.total,"ram_available":memory.available,
            "disk_free":disk.free,"logical_cpu":os.cpu_count() or 1}


def admission(kind,metrics):
    if metrics["disk_free"]<MIN_FREE_DISK:
        return "At least 2 GiB free disk required"
    required=MIN_AVAILABLE_RAM if kind=="train" else 768*1024**2
    if metrics["ram_available"]<required:
        return "Insufficient available RAM; waiting for safe admission"
    return None


def worker_env(root):
    env=os.environ.copy()
    env.pop("FORESIGHT_RELEASE_TOKEN",None)
    count=str(max(1,min(2,(os.cpu_count() or 2)//2)))
    for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS",
              "NUMEXPR_NUM_THREADS","VECLIB_MAXIMUM_THREADS"):
        env[k]=count
    env["FORESIGHT_EXPERIMENT_DB"]=str(root/"experiment-history.sqlite")
    from pathlib import Path
    env["PYTHONPATH"]=str(Path(__file__).resolve().parent.parent)
    env["PYTHONUTF8"]="1"
    return env
