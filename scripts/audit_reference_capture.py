"""Read-only holdout instrumentation. No tuning, registry, ledger or provider access."""
import hashlib,json,os,sys,socket
from pathlib import Path
from unittest.mock import patch
import numpy as np
import pandas as pd
from foresight import engine
from foresight.core import read_prices
from foresight.prediction import run_prediction
from foresight.unified import atoms,summarize,crps
from threadpoolctl import threadpool_limits
path,out,mode=sys.argv[1:]
assert hashlib.sha256(Path(path).read_bytes()).hexdigest()=="37dd1e6e3281e009a879d8c86052bcca121f5a24d61d4acb4b61865b78d6c9cc"
prices=read_prices(path)
os.environ.pop("FORESIGHT_EXPERIMENT_DB",None)
captured={}
real_gate=engine.gate
real_fit=engine.fit_unified
real_replay=engine.forecast_replay
real_select=engine.select_nested
real_cal=engine.fit_calibration_policy
def gate(test,p,base,horizon,calibrated):
    captured.update(test=test.copy(),p=np.asarray(p).copy(),base={k:np.asarray(v).copy() for k,v in base.items()})
    return real_gate(test,p,base,horizon,calibrated)
def fit(train,early,late,p1,p2,horizon):
    state,audit=real_fit(train,early,late,p1,p2,horizon)
    captured.update(risk=state,train=train.copy())
    return state,audit
def replay(bundle,data,rows):
    result=real_replay(bundle,data,rows)
    captured.setdefault("replays",[]).append((rows[["symbol","date"]].copy(),np.asarray(result[0]).copy()))
    return result
def select(train,cols):
    captured["selection_train"]=train[["symbol","date","label_end","target"]].copy()
    return real_select(train,cols)
def calibration(early,late,p1,p2):
    captured["cal_dates"]=[[str(x.date.min().date()),str(x.date.max().date()),str(x.label_end.max().date()),int(x.date.nunique())] for x in (early,late)]
    return real_cal(early,late,p1,p2)
with patch.object(socket.socket,"connect",side_effect=AssertionError("network forbidden")),patch.object(engine,"gate",side_effect=gate),patch.object(engine,"fit_unified",side_effect=fit),patch.object(engine,"forecast_replay",side_effect=replay),patch.object(engine,"select_nested",side_effect=select),patch.object(engine,"fit_calibration_policy",side_effect=calibration),threadpool_limits(limits=1):
    report=run_prediction(prices,horizon=3,as_of="2026-11-30",holdout_start="2024-01-02",**({"model_family":"2.0-cognitive"} if mode=="candidate" else {}))
    test=captured["test"];p=captured["p"];base=captured["base"]
    assert len(test)==4368 and test.date.nunique()==728
    assert report["cognitive_core"]["policy"]=="reference"
    keys,reference=captured["replays"][0]
    pd.testing.assert_frame_equal(keys.reset_index(drop=True),test[["symbol","date"]].reset_index(drop=True))
    assert np.array_equal(p,reference)
    frame=test[["symbol","date","target","future_return"]].copy()
    frame["p"]=p
    def risk_columns(prefix,state,prob):
        v,w=atoms(state,test,prob,3);q=summarize(v,w)["q"]
        frame[prefix+"_crps"]=crps(test.future_return,v,w)
        frame[prefix+"_coverage"]=((test.future_return.to_numpy()>=q[:,0])&(test.future_return.to_numpy()<=q[:,2])).astype(float)
    risk_columns("model",captured["risk"],p)
    risk=engine.fit_atoms(captured["train"],3,"scaled",False)
    for name in ("historical","trailing_frequency"):
        frame[name]=base[name]
        risk_columns(name,risk,base[name])
    frame=frame.sort_values(["date","symbol"]).reset_index(drop=True)
    assert frame.groupby("date").size().eq(6).all()
    assert abs(((frame.p-frame.target)**2).mean()-report["metrics"]["model"]["brier"])<1e-12
    np.savez_compressed(out,**{c:frame[c].to_numpy(dtype=str) if c in ("symbol","date") else frame[c].to_numpy(dtype=float) for c in frame})
    t=captured["selection_train"]
    meta={"model_id":report["model_id"],"metrics":report["metrics"]["model"],"risk":report["distribution"]["model"],
          "policy":report["cognitive_core"]["policy"],"reason":report["cognitive_core"]["reason"],
          "train":[str(t.date.min().date()),str(t.date.max().date()),str(t.label_end.max().date()),int(t.date.nunique()),len(t)],
          "calibration_blocks":captured["cal_dates"],"calibration_policy":report["calibration"]["historical"]["calibration_method"],
          "online_policy":report["online_learning"]["selected_policy"],"stack_weights":report["selection"]["stack_weights"],
          "recipes":report["selection"]["recipes"],"keys":report["evaluation_keys_sha256"],
          "p_sha256":hashlib.sha256(frame.p.to_numpy(dtype="<f8").tobytes()).hexdigest(),"reference_exact":True}
    Path(out+".json").write_text(json.dumps(meta,allow_nan=False))
    print("TRACE "+json.dumps({"run":Path(out).stem,**meta},allow_nan=False),flush=True)
