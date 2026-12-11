"""Compatibility-only probe. No original input replay or golden claim."""
import hashlib
import json
import os
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from foresight.sessions import sessions
from foresight.registry import load
from foresight.engine import predict_saved

root=Path(sys.argv[1])
name=sys.argv[2]
mid="b2a08f6413ca3637d657a4b3"
registry=root/"registry"
artifact=registry/mid/"model.joblib"
expected="70466799a58b6f353a75cc7ad2e5f2725b016f19b58ed59d4fd72d8da5d2228b"
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def hashes():return {str(p.relative_to(root)):digest(p) for p in root.rglob("*") if p.is_file()}
before=hashes()
assert digest(artifact)==expected
result={"runtime":name,"python":sys.version.split()[0],"artifact_sha256":expected,"fixture":"synthetic_ohlc_macro_not_original_snapshot"}
with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always")
    try:
        b=load(registry,mid)
        result["load"]="pass"
        result["bundle_implementation_sha256"]=b.get("implementation_sha256")
        try:
            from foresight.identity import implementation
            result["runtime_implementation_sha256"]=implementation()
        except ImportError:result["runtime_implementation_sha256"]=None
        # The historical artifact is authentic; these inputs are intentionally
        # synthetic and identical across revisions. Never call providers.
        import socket
        def blocked(*a,**k):raise AssertionError("Network forbidden in replay")
        socket.socket.connect=blocked
        days=sessions("2016-01-01","2026-12-09")
        rng=np.random.default_rng(20261209)
        rows=[]
        for i,s in enumerate(("AAPL","AMZN","GOOGL","META","MSFT","NVDA","CTX:HYG","CTX:QQQ","CTX:SMH","CTX:SPY","CTX:TLT")):
            close=(100.+10*i)*np.exp(np.cumsum(rng.normal(.0002,.009,len(days))))
            op=close*(1+rng.uniform(-.006,.006,len(days)))
            high=np.maximum(op,close)*1.005;low=np.minimum(op,close)*.995
            rows.append(pd.DataFrame(dict(date=days,symbol=s,close=close,volume=rng.integers(100000,200000,len(days)),open=op,high=high,low=low)))
        prices=pd.concat(rows,ignore_index=True)
        events=pd.DataFrame([( "MACRO",d,k,2.+i+.001*(j%100),"fixture",str(d.date())) for i,k in enumerate(("macro_yield3m","macro_yield2y","macro_yield10y")) for j,d in enumerate(days)],columns=["symbol","available_on","kind","value","source","event_id"])
        report=predict_saved(b,prices,events,as_of="2026-12-09")
        result["replay"]="pass"
        result["rows"]=sorted((x["symbol"],x["as_of"],float(x["p_up"]).hex()) for x in report["forecasts"])
    except Exception as exc:
        result.setdefault("load","failed")
        result["replay"]="failed"
        result["error_type"]=type(exc).__name__
        result["error"]=str(exc)
    result["warnings"]=sorted(set(str(x.message) for x in w))
assert hashes()==before,"Read-only fixture mutated"
result["files_unchanged"]=True
print("LEGACY_REPLAY "+json.dumps(result,sort_keys=True))
