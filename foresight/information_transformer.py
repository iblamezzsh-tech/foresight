"""Optional local transformer challenger for annotated claim-state evaluation.

No model is bundled, fetched, installed or promoted. Only a local, explicitly
approved safetensors checkpoint with a manifest may be evaluated.
"""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import re

LABELS=("reported","forecast","uncertain","negated")
MAX_CHECKPOINT_BYTES=2*1024**3

def sha_file(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda:f.read(1024*1024),b""):h.update(chunk)
    return h.hexdigest()

def verify_manifest(root,cutoff):
    from .information_v2 import stamp
    root=Path(root)
    if not root.is_dir() or root.is_symlink():
        raise ValueError("A local checkpoint directory is required")
    manifest=root/"information-manifest.json"
    if not manifest.is_file() or manifest.is_symlink() or manifest.stat().st_size>65536:
        raise ValueError("Missing or oversized checkpoint manifest")
    raw=manifest.read_bytes();m=json.loads(raw)
    if m.get("schema")!=1 or not isinstance(m.get("files"),dict):
        raise ValueError("Unsupported checkpoint manifest")
    labels=m.get("labels")
    if not isinstance(labels,list) or len(labels)!=len(LABELS) or set(labels)!=set(LABELS):
        raise ValueError("Checkpoint must declare output label order")
    if stamp(m.get("training_completed_at"))>=stamp(cutoff):
        raise ValueError("Checkpoint training must precede benchmark split")
    listed=m["files"]
    actual={x.name for x in root.iterdir() if x.name!=manifest.name}
    if actual!=set(listed) or not {"config.json","model.safetensors","tokenizer.json"}.issubset(actual):
        raise ValueError("Checkpoint file manifest does not match directory")
    permitted={"config.json","model.safetensors","tokenizer.json","tokenizer_config.json",
               "special_tokens_map.json","vocab.txt","vocab.json","merges.txt","added_tokens.json"}
    if not actual.issubset(permitted):
        raise ValueError("Unexpected checkpoint format; only single-file safetensors allowed")
    total=0
    for name,expected in listed.items():
        path=root/name
        if path.is_symlink() or not path.is_file() or not isinstance(expected,str) or not re.fullmatch(r"[0-9a-f]{64}",expected):
            raise ValueError("Invalid checkpoint file")
        total+=path.stat().st_size
        if total>MAX_CHECKPOINT_BYTES:raise ValueError("Checkpoint exceeds size bound")
        if sha_file(path)!=expected:raise ValueError("Checkpoint checksum mismatch")
    config=json.loads((root/"config.json").read_text())
    if "auto_map" in config:
        raise ValueError("Custom remote-code model configuration unsupported")
    idmap=config.get("id2label")
    if not isinstance(idmap,dict) or [idmap.get(str(i)) for i in range(len(labels))]!=labels:
        raise ValueError("Model config and manifest label ordering differ")
    return {"manifest_sha256":hashlib.sha256(raw).hexdigest(),"labels":labels,
            "training_completed_at":m["training_completed_at"],
            "training_provenance":"caller_declared_not_certified"}

def predict(root,texts,cutoff,*,batch_size=8,max_tokens=256,threshold=.65):
    if not 1<=batch_size<=32 or not 32<=max_tokens<=512 or not .5<=threshold<=1:
        raise ValueError("Invalid inference bounds")
    meta=verify_manifest(root,cutoff)
    try:
        import torch
        from transformers import AutoTokenizer,AutoModelForSequenceClassification
    except ImportError as exc:
        raise RuntimeError("Optional torch/transformers runtime not installed") from exc
    root=str(Path(root).resolve())
    tokenizer=AutoTokenizer.from_pretrained(root,local_files_only=True,trust_remote_code=False,use_fast=True)
    model=AutoModelForSequenceClassification.from_pretrained(root,local_files_only=True,
               trust_remote_code=False,use_safetensors=True).to("cpu").eval()
    if model.config.num_labels!=len(meta["labels"]):
        raise ValueError("Unexpected model output dimension")
    model_limit=getattr(model.config,"max_position_embeddings",max_tokens)
    limit=min(max_tokens,int(model_limit))
    if limit<32:raise ValueError("Insufficient context length")
    out=[]
    with torch.inference_mode():
        for i in range(0,len(texts),batch_size):
            batch=list(texts[i:i+batch_size])
            if any(not isinstance(t,str) or len(t)>20000 for t in batch):
                raise ValueError("Invalid inference text")
            # Do not silently classify only a truncated fragment of a document.
            full=tokenizer(batch,add_special_tokens=True,truncation=False)
            lengths=[len(x) for x in full["input_ids"]]
            keep=[j for j,n in enumerate(lengths) if n<=limit]
            results=[{"label":"abstain","confidence":None,"reason":"context_limit"} for _ in batch]
            if keep:
                encoded=tokenizer([batch[j] for j in keep],padding=True,truncation=False,return_tensors="pt")
                probs=torch.softmax(model(**encoded).logits,dim=-1)
                if not torch.isfinite(probs).all():raise ValueError("Nonfinite transformer output")
                for j,row in zip(keep,probs.tolist()):
                    k=max(range(len(row)),key=row.__getitem__)
                    results[j]={"label":meta["labels"][k] if row[k]>=threshold else "abstain",
                                "confidence":float(row[k]),"reason":None if row[k]>=threshold else "below_threshold"}
            out.extend(results)
    return {"checkpoint":meta,"predictions":out,"threshold":threshold,
            "status":"optional_research_inference_not_calibrated"}
