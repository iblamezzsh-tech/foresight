"""Generate an offline Ed25519 release root; public fingerprint only on stdout."""
import argparse
import os
from pathlib import Path
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives.serialization import Encoding,PrivateFormat,PublicFormat,NoEncryption

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--out",required=True,type=Path)
    a=p.parse_args()
    key=Ed25519PrivateKey.generate()
    fd=os.open(a.out,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600)
    with os.fdopen(fd,"wb") as f:
        f.write(key.private_bytes(Encoding.Raw,PrivateFormat.Raw,NoEncryption()))
    print("Public trust key (hex):",key.public_key().public_bytes(Encoding.Raw,PublicFormat.Raw).hex())
    print("Protect the private key offline; never commit or paste it into chat.")

if __name__=="__main__":
    main()
