"""Offline verification gate for a future signed release channel.

A detached Ed25519 signature binds exact manifest bytes. A trusted key is
provisioned independently of downloaded files. This module never executes
a downloaded binary or silently changes the active runtime.
"""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re


def verify_manifest(manifest_bytes,signature,public_key,highest_sequence,now=None):
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
    if len(manifest_bytes)>32768 or len(signature)!=64 or len(public_key)!=32:
        raise ValueError("Invalid release metadata")
    Ed25519PublicKey.from_public_bytes(public_key).verify(signature,manifest_bytes)
    def unique(items):
        result={}
        for k,v in items:
            if k in result:
                raise ValueError("Duplicate manifest key")
            result[k]=v
        return result
    m=json.loads(manifest_bytes,object_pairs_hook=unique)
    if set(m)!={"schema","channel","sequence","version","expires","filename","sha256","size"}:
        raise ValueError("Unexpected manifest schema")
    if m["schema"]!=1 or m["channel"]!="stable":
        raise ValueError("Unsupported release channel")
    if type(m["sequence"]) is not int or m["sequence"]<=highest_sequence:
        raise ValueError("Rollback or repeated release")
    if not re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+",m["version"]):
        raise ValueError("Invalid release version")
    t=datetime.fromisoformat(m["expires"])
    if t.tzinfo is None or t<=(now or datetime.now(timezone.utc)):
        raise ValueError("Release metadata expired")
    if m["filename"]!="ForesightStudio-"+m["version"]+".exe":
        raise ValueError("Unexpected installer filename")
    if type(m["size"]) is not int or not 0<m["size"]<=2*1024**3:
        raise ValueError("Installer size invalid")
    if not isinstance(m["sha256"],str) or not re.fullmatch(r"[a-f0-9]{64}",m["sha256"]):
        raise ValueError("Invalid installer digest")
    return m


def verify_release(manifest_bytes,signature,public_key,installer,highest_sequence,now=None):
    m=verify_manifest(manifest_bytes,signature,public_key,highest_sequence,now)
    path=Path(installer)
    if m["filename"]!=path.name or path.stat().st_size!=m["size"]:
        raise ValueError("Installer name or size mismatch")
    with path.open("rb") as f:
        digest=hashlib.file_digest(f,"sha256").hexdigest()
    if digest!=m["sha256"]:
        raise ValueError("Installer digest mismatch")
    return m
