"""Windows per-user DPAPI storage for a read-only GitHub release credential."""
import ctypes
from ctypes import wintypes
import os
from pathlib import Path
import tempfile


class Blob(ctypes.Structure):
    _fields_=[("cbData",wintypes.DWORD),("pbData",ctypes.POINTER(ctypes.c_ubyte))]


def transform(data,encrypt):
    if os.name!="nt":
        raise ValueError("Windows credential storage only")
    buf=(ctypes.c_ubyte*len(data)).from_buffer_copy(data)
    source=Blob(len(data),buf)
    result=Blob()
    fn=ctypes.windll.crypt32.CryptProtectData if encrypt else ctypes.windll.crypt32.CryptUnprotectData
    fn.argtypes=[ctypes.POINTER(Blob),ctypes.c_void_p,ctypes.c_void_p,ctypes.c_void_p,ctypes.c_void_p,wintypes.DWORD,ctypes.POINTER(Blob)]
    fn.restype=wintypes.BOOL
    if not fn(ctypes.byref(source),None,None,None,None,1,ctypes.byref(result)):
        raise ValueError("Windows credential protection failed")
    try:
        return ctypes.string_at(result.pbData,result.cbData)
    finally:
        ctypes.windll.kernel32.LocalFree(ctypes.cast(result.pbData,ctypes.c_void_p))


def atomic_bytes(path,data):
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    fd,tmp=tempfile.mkstemp(dir=path.parent)
    try:
        with os.fdopen(fd,"wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp,path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def store_token(root,token):
    token=token.strip()
    path=Path(root)/"github-token.dpapi"
    if not token:
        path.unlink(missing_ok=True)
        return
    if len(token)>512 or any(ch.isspace() for ch in token):
        raise ValueError("Invalid GitHub token")
    atomic_bytes(path,transform(token.encode("utf-8"),True))


def load_token(root):
    path=Path(root)/"github-token.dpapi"
    if not path.exists():
        return None
    if path.stat().st_size>16384:
        raise ValueError("Invalid protected credential")
    return transform(path.read_bytes(),False).decode("utf-8")


def pin_key(root,hex_key):
    key=bytes.fromhex(hex_key.strip())
    if len(key)!=32:
        raise ValueError("Expected 64 hexadecimal characters")
    path=Path(root)/"release-trust.pub"
    path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists():
        if path.read_bytes()!=key:
            raise ValueError("Trust key already pinned; manual verified recovery required")
        return
    with path.open("xb") as f:
        f.write(key)
        f.flush()
        os.fsync(f.fileno())
