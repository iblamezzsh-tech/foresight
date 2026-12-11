"""Explicit offline golden replay; run with the original pinned venv.
This fixture characterizes a real frozen bundle on synthetic inputs only.
"""
import hashlib
import json
import os
import platform
import shutil
import socket
import tempfile
import unittest
import warnings
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from foresight.sessions import sessions
from foresight.registry import load
from foresight.engine import predict_saved

MANIFEST=Path(__file__).resolve().parent/"fixtures"/"current-reference-manifest.json"

def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def fixture(m):
    days=sessions(m["fixture"]["start"],m["fixture"]["as_of"])
    rng=np.random.default_rng(m["fixture"]["seed"])
    rows=[]
    for i,s in enumerate(("AAPL","AMZN","GOOGL","META","MSFT","NVDA","CTX:HYG","CTX:QQQ","CTX:SMH","CTX:SPY","CTX:TLT")):
        close=(100.+10*i)*np.exp(np.cumsum(rng.normal(.0002,.009,len(days))))
        op=close*(1+rng.uniform(-.006,.006,len(days)))
        high=np.maximum(op,close)*1.005;low=np.minimum(op,close)*.995
        rows.append(pd.DataFrame(dict(date=days,symbol=s,close=close,volume=rng.integers(100000,200000,len(days)),open=op,high=high,low=low)))
    prices=pd.concat(rows,ignore_index=True)
    events=pd.DataFrame([("MACRO",d,k,2.+i+.001*(j%100),"fixture",str(d.date())) for i,k in enumerate(("macro_yield3m","macro_yield2y","macro_yield10y")) for j,d in enumerate(days)],columns=["symbol","available_on","kind","value","source","event_id"])
    return prices,events

class CurrentReferenceCharacterization(unittest.TestCase):
    def test_frozen_bundle_hex_replay_twice(self):
        m=json.loads(MANIFEST.read_text())
        self.assertEqual(platform.python_version(),m["python"])
        source=Path(os.environ["FORESIGHT_CHARACTERIZATION_REGISTRY"])
        mid=m["model_id"]
        with tempfile.TemporaryDirectory() as td:
            root=Path(td)/"registry"
            shutil.copytree(source/mid,root/mid)
            def hashes():return {str(p.relative_to(root)):digest(p) for p in root.rglob("*") if p.is_file()}
            before=hashes()
            self.assertEqual(digest(root/mid/"model.joblib"),m["artifact_sha256"])
            actuals=[]
            for replay in range(2):
                with warnings.catch_warnings(record=True) as captured,patch.object(socket.socket,"connect",side_effect=AssertionError("Network forbidden")):
                    warnings.simplefilter("always")
                    b=load(root,mid)
                    prices,events=fixture(m)
                    report=predict_saved(b,prices,events,as_of=m["fixture"]["as_of"])
                    rows=report["forecasts"]
                    self.assertEqual(report["model_id"],mid)
                    self.assertEqual(len(rows),len(m["expected_p_up_hex"]))
                    self.assertEqual({x["as_of"] for x in rows},{m["fixture"]["as_of"]})
                    actual={x["symbol"]:float(x["p_up"]).hex() for x in rows}
                    actuals.append(actual)
                    print("REPLAY_HEX "+json.dumps({"replay":replay,"rows":actual},sort_keys=True),flush=True)
                    self.assertEqual([str(w.message) for w in captured],[])
                self.assertEqual(hashes(),before)
            self.assertEqual(actuals[0],actuals[1],"Repeat replay changed in the same environment")
            self.assertEqual(actuals[0],m["expected_p_up_hex"],"Pinned prior-run hex differs; do not regenerate the golden")

if __name__=="__main__":
    unittest.main(verbosity=2)
