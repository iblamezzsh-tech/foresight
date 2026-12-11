"""Opt-in release discovery and signed staging; no shell, no implicit execution.

Only a separately provisioned public key is trusted. GitHub is the transport,
not the trust root. The private repository token is read only from environment.
"""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
from urllib.parse import urlparse,urljoin

from . import VERSION
from .persistence import atomic_json,WorkspaceLock
from .update_verifier import verify_manifest,verify_release

REPO="iblamezzsh-tech/foresight"
API="https://api.github.com/repos/"+REPO+"/releases?per_page=50"


def key_from(root):
    # This key is installed independently by the operator, never by a release.
    path=root/"release-trust.pub"
    if not path.is_file():
        return None
    raw=path.read_bytes()
    if len(raw)!=32:
        raise ValueError("Release trust key must be 32 raw Ed25519 bytes")
    return raw


def version_tuple(s):
    return tuple(int(v) for v in s.split("."))


def response(session,url,accept):
    # Do not forward bearer tokens to redirected asset CDNs.
    for _ in range(5):
        u=urlparse(url)
        host=u.hostname or ""
        api=host=="api.github.com"
        if u.scheme!="https" or u.username or u.password or u.port not in (None,443) or not (
              api or host=="github.com" or host.endswith(".githubusercontent.com")):
            raise ValueError("Unexpected release transport host")
        headers={"Accept":accept,"User-Agent":"Foresight-Studio"}
        token=os.environ.get("FORESIGHT_RELEASE_TOKEN")
        if api and token:
            headers["Authorization"]="Bearer "+token
        r=session.get(url,headers=headers,stream=True,timeout=(8,20),allow_redirects=False)
        if r.is_redirect:
            url=urljoin(url,r.headers["Location"])
            r.close()
            continue
        if r.status_code!=200:
            status=r.status_code
            r.close()
            raise ValueError("Release service HTTP "+str(status))
        return r
    raise ValueError("Too many release redirects")


def limited(session,url,accept,limit):
    with response(session,url,accept) as r:
        result=bytearray()
        for chunk in r.iter_content(65536):
            result.extend(chunk)
            if len(result)>limit:
                raise ValueError("Release metadata too large")
        return bytes(result)


def asset_urls(release):
    if release.get("draft") or release.get("prerelease"):
        raise ValueError("Only stable published releases accepted")
    out={}
    for asset in release.get("assets",[]):
        name=asset.get("name")
        aid=asset.get("id")
        if not isinstance(name,str) or type(aid) is not int or aid<=0:
            continue
        if name in out:
            raise ValueError("Duplicate release asset")
        out[name]="https://api.github.com/repos/"+REPO+"/releases/assets/"+str(aid)
    return out


def stage(root):
    import requests
    from .credentials import load_token
    root=Path(root).resolve()
    root.mkdir(parents=True,exist_ok=True)
    public=key_from(root)
    if public is None:
        return {"status":"unconfigured","message":"Signed release trust key not provisioned"}
    if not os.environ.get("FORESIGHT_RELEASE_TOKEN"):
        token=load_token(root)
        if token:
            os.environ["FORESIGHT_RELEASE_TOKEN"]=token
    with WorkspaceLock(root/".update.lock"):
        pointer=root/"staged.json"
        prior=json.loads(pointer.read_text()) if pointer.exists() else {"sequence":0}
        with requests.Session() as session:
            releases=json.loads(limited(session,API,"application/vnd.github+json",4*1024**2))
            release=next((x for x in releases if str(x.get("tag_name","")).startswith("studio-v") and not x.get("draft") and not x.get("prerelease")),None)
            if release is None:
                return {"status":"unavailable","message":"No published stable Studio release"}
            assets=asset_urls(release)
            if not {"studio-release.json","studio-release.sig"}<=assets.keys():
                return {"status":"unavailable","message":"No signed Studio release in current stable channel"}
            raw=limited(session,assets["studio-release.json"],"application/octet-stream",32768)
            signature=limited(session,assets["studio-release.sig"],"application/octet-stream",64)
            # Authenticate before trusting sequence, size or asset name.
            m=verify_manifest(raw,signature,public,0)
            launcher_state=root.parent/"active-runtime.json"
            if launcher_state.is_file():
                blocked=json.loads(launcher_state.read_text()).get("blocked_sequence",0)
                if m["sequence"]<=blocked:
                    return {"status":"blocked","message":"Previous activation failed; a newer signed release is required"}
            if m["sequence"]<prior["sequence"]:
                raise ValueError("Release sequence below previously accepted floor")
            if version_tuple(m["version"])<=version_tuple(VERSION):
                return {"status":"current","message":"Installed version is current"}
            if m["sequence"]==prior["sequence"] and pointer.exists():
                verified=staged(root)
                dest=root/("release-"+str(m["sequence"]))
                if (dest/"studio-release.json").read_bytes()!=raw:
                    raise ValueError("Same sequence published with different signed metadata")
                return {"status":"staged","version":verified["version"],"message":"Verified update already staged"}
            if m["filename"] not in assets:
                raise ValueError("Signed installer absent")
            if shutil.disk_usage(root).free < m["size"]+2*1024**3:
                raise ValueError("Insufficient disk space for update")
            with tempfile.TemporaryDirectory(prefix=".download-",dir=root) as temp:
                temp=Path(temp)
                path=temp/m["filename"]
                count=0
                with response(session,assets[m["filename"]],"application/octet-stream") as stream, path.open("xb") as f:
                    for chunk in stream.iter_content(256*1024):
                        count+=len(chunk)
                        if count>m["size"]:
                            raise ValueError("Installer exceeds signed size")
                        f.write(chunk)
                    f.flush()
                    os.fsync(f.fileno())
                verify_release(raw,signature,public,path,prior["sequence"])
                (temp/"studio-release.json").write_bytes(raw)
                (temp/"studio-release.sig").write_bytes(signature)
                dest=root/("release-"+str(m["sequence"]))
                if dest.exists():
                    # Recover a crash between staging directory commit and pointer
                    # commit only after re-verifying the existing directory.
                    existing=verify_release((dest/"studio-release.json").read_bytes(),
                       (dest/"studio-release.sig").read_bytes(),public,dest/m["filename"],prior["sequence"])
                    if existing!=m:
                        raise ValueError("Conflicting staged release")
                else:
                    os.replace(temp,dest)
                atomic_json(pointer,{"sequence":m["sequence"],"filename":m["filename"]})
            return {"status":"staged","version":m["version"],"message":"Signed update ready; install after stopping jobs"}


def staged(root,installed=VERSION):
    root=Path(root).resolve()
    key=key_from(root)
    if key is None:
        raise ValueError("Release trust not provisioned")
    p=json.loads((root/"staged.json").read_text())
    seq=p["sequence"]
    if type(seq) is not int or seq<1:
        raise ValueError("Invalid staged sequence")
    dest=root/("release-"+str(seq))
    raw=(dest/"studio-release.json").read_bytes()
    sig=(dest/"studio-release.sig").read_bytes()
    m=verify_manifest(raw,sig,key,seq-1)
    if m["sequence"]!=seq or m["filename"]!=p["filename"]:
        raise ValueError("Staging pointer mismatch")
    installer=dest/m["filename"]
    verify_release(raw,sig,key,installer,seq-1)
    if version_tuple(m["version"])<=version_tuple(installed):
        raise ValueError("Staged version is not newer")
    return {"version":m["version"],"path":str(installer),"sequence":seq}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--directory",required=True)
    parser.add_argument("--inspect",action="store_true")
    args=parser.parse_args()
    try:
        data=staged(args.directory) if args.inspect else stage(args.directory)
        print(json.dumps(data,ensure_ascii=True))
    except Exception as exc:
        # Avoid leaking URLs with signed query strings or credentials.
        print(json.dumps({"status":"error","message":type(exc).__name__}))
        return 1
    return 0


if __name__=="__main__":
    raise SystemExit(main())
