"""Local trusted model artifacts, immutable manifests, explicit holdout history."""
from pathlib import Path
import hashlib
import json
import os
import re
import tempfile

import joblib

def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()

def write_once(path,data):
    with path.open("x",encoding="utf-8") as f:
        json.dump(data,f,indent=2,allow_nan=False)

def register(root,bundle,report):
    root=Path(root); root.mkdir(parents=True,exist_ok=True)
    model_id=bundle["model_id"]
    dest=root/model_id
    if dest.exists():
        return {"model_id":model_id,"fresh_holdout":False,"reason":"existing_model"}
    previous=[]
    for manifest in root.glob("*/manifest.json"):
        m=json.loads(manifest.read_text(encoding="utf-8"))
        if m["horizon"]==bundle["horizon"]:
            previous.append(m)
    fresh=not any(m["holdout_start"]<=bundle["holdout_end"] and
                  bundle["holdout_start"]<=m["holdout_end"] for m in previous)
    shared=os.environ.get("FORESIGHT_EXPERIMENT_DB")
    if shared and not bundle.get("synthetic",False):
        from .experiment_history import reserve
        fresh=reserve(shared,bundle) and fresh
    elif bundle.get("implementation_sha256") and not bundle.get("synthetic",False):
        fresh=False
    if not fresh:
        bundle["historical_evidence"]=False
        report.setdefault('evidence',{}).update(passed=False,reason='reused_holdout')
    # Atomic directory rename keeps partial files out of the registry.
    temp=Path(tempfile.mkdtemp(prefix=".staging-",dir=root))
    try:
        artifact=temp/"model.joblib"
        joblib.dump(bundle,artifact,compress=3)
        manifest={"model_id":model_id,"version":bundle["version"],"horizon":bundle["horizon"],
                  "holdout_start":bundle["holdout_start"],"holdout_end":bundle["holdout_end"],
                  "fresh_holdout":fresh,"artifact_sha256":digest(artifact),
                  "implementation_sha256":bundle.get("implementation_sha256"),
                  "experiment_history":"shared" if shared else "local_only",
                  "historical_evidence":bundle["historical_evidence"],
                  "distribution_evidence":bundle["distribution_evidence"]}
        write_once(temp/"manifest.json",manifest)
        write_once(temp/"evaluation.json",report)
        os.rename(temp,dest)
    finally:
        if temp.exists():
            import shutil
            shutil.rmtree(temp)
    return {"model_id":model_id,"fresh_holdout":fresh,"path":str(dest)}

def load(root,model_id):
    # Joblib uses pickle. Load only artifacts created by this local application.
    # A hash detects accidental damage, not a malicious registry owner.
    if not re.fullmatch(r"[a-f0-9]{24}",model_id):
        raise ValueError("Invalid model ID")
    dest=Path(root)/model_id
    manifest=json.loads((dest/"manifest.json").read_text(encoding="utf-8"))
    artifact=dest/"model.joblib"
    if digest(artifact)!=manifest["artifact_sha256"]:
        raise ValueError("Model artifact checksum mismatch")
    bundle=joblib.load(artifact)
    if "environment" in bundle:
        import numpy, pandas, sklearn
        installed={"sklearn":sklearn.__version__,"numpy":numpy.__version__,"pandas":pandas.__version__}
        if bundle["environment"]!=installed:
            raise ValueError("Model runtime dependency versions differ; use the original environment")
    if bundle["model_id"]!=model_id:
        raise ValueError("Model identity mismatch")
    return bundle
