"""Content-derived implementation identity for newly fitted bundles."""
import hashlib
import json
from pathlib import Path

def implementation():
    root=Path(__file__).parent
    files={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(root.glob("*.py"))}
    return hashlib.sha256(json.dumps(files,sort_keys=True).encode()).hexdigest()
