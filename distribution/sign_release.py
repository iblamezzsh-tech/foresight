"""Offline release manifest signer. Never store the private key in the repository.

Example:
 python distribution/sign_release.py --key C:/secure/key.raw --sequence 1 \
   --version 0.1.0 --installer dist/ForesightStudio-0.1.0.exe
The corresponding 32-byte public key must be provisioned independently.
"""
import argparse
from datetime import datetime,timedelta,timezone
import hashlib
import json
from pathlib import Path

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives.serialization import Encoding,PublicFormat


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--key",required=True)
    p.add_argument("--sequence",type=int,required=True)
    p.add_argument("--version",required=True)
    p.add_argument("--installer",required=True)
    args=p.parse_args()
    import re
    if not re.fullmatch(r"\d+\.\d+\.\d+",args.version) or args.sequence<1:
        p.error("Invalid version or sequence")
    path=Path(args.installer).resolve()
    if path.name!="ForesightStudio-"+args.version+".exe" or not 0<path.stat().st_size<=2*1024**3:
        p.error("Invalid installer name or size")
    key=Ed25519PrivateKey.from_private_bytes(Path(args.key).read_bytes())
    with path.open("rb") as f:
        digest=hashlib.file_digest(f,"sha256").hexdigest()
    m={"schema":1,"channel":"stable","sequence":args.sequence,"version":args.version,
       "expires":(datetime.now(timezone.utc)+timedelta(days=90)).isoformat(),
       "filename":path.name,"sha256":digest,"size":path.stat().st_size}
    raw=json.dumps(m,separators=(",",":"),sort_keys=True).encode()
    for name,content in (("studio-release.json",raw),("studio-release.sig",key.sign(raw)),
        ("release-trust.pub",key.public_key().public_bytes(Encoding.Raw,PublicFormat.Raw))):
        with (path.parent/name).open("xb") as f:
            f.write(content)
    print("Signed manifest and detached signature created. Provision public key separately; never publish private key.")


if __name__=="__main__":
    main()
