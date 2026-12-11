"""CI-only: install a real signed candidate via the updater into a fresh slot.
Uses disposable paths and a throwaway test signing key, never release credentials.
"""
from datetime import datetime,timedelta,timezone
import hashlib
import json
from pathlib import Path
import shutil
import sys
import tempfile

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives.serialization import Encoding,PublicFormat
from studio import VERSION
from studio.launcher import prepare,read_state
from studio.persistence import atomic_json


def main():
    installer=Path(sys.argv[1]).resolve()
    with tempfile.TemporaryDirectory(prefix="studio-real-install-") as temp:
        root=Path(temp)
        old=root/"versions"/"0.1.0"
        old.mkdir(parents=True)
        (old/"python.exe").write_bytes(b"old slot marker")
        workspace=root/"workspace"
        workspace.mkdir()
        sentinel=workspace/"research.txt"
        sentinel.write_text("preserve")
        state=read_state(root,"0.1.0")
        updates=root/"updates"
        dest=updates/"release-1"
        dest.mkdir(parents=True)
        path=dest/installer.name
        shutil.copy2(installer,path)
        key=Ed25519PrivateKey.generate()
        (updates/"release-trust.pub").write_bytes(key.public_key().public_bytes(Encoding.Raw,PublicFormat.Raw))
        with path.open("rb") as f:
            digest=hashlib.file_digest(f,"sha256").hexdigest()
        m={"schema":1,"channel":"stable","sequence":1,"version":VERSION,
           "expires":(datetime.now(timezone.utc)+timedelta(days=1)).isoformat(),
           "filename":path.name,"size":path.stat().st_size,"sha256":digest}
        raw=json.dumps(m).encode()
        (dest/"studio-release.json").write_bytes(raw)
        (dest/"studio-release.sig").write_bytes(key.sign(raw))
        atomic_json(updates/"staged.json",{"sequence":1,"filename":path.name})
        slot=prepare(root,state)
        assert state["active"]=="0.1.0"
        assert state["pending"]["slot"]==slot
        assert sentinel.read_text()=="preserve"
        assert (old/"python.exe").read_bytes()==b"old slot marker"
        recovered=read_state(root,"0.1.0")
        assert recovered["active"]=="0.1.0" and recovered["blocked_sequence"]==1
        print("Signed installer ran into isolated slot; actual relocated desktop probe passed; interrupted activation recovered.")


if __name__=="__main__":
    main()
