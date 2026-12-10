"""Validate original archive before persistent storage; never deserialize model."""
import hashlib
import json
import sqlite3
import sys
from pathlib import Path

MODEL="b2a08f6413ca3637d657a4b3"
SOURCE_RUN=48491110803
SOURCE_ARTIFACT=16374497837
SOURCE_COMMIT="50ad4845aaea747f35eb23582b6e21d3d48d8d75"

def main(root):
    root=Path(root)
    dest=root/"registry"/MODEL
    manifest=json.loads((dest/"manifest.json").read_text())
    sha=hashlib.sha256((dest/"model.joblib").read_bytes()).hexdigest()
    assert manifest["model_id"]==MODEL and manifest["version"]=="0.9.0"
    assert sha==manifest["artifact_sha256"]
    first=json.loads((root/"first-forecast.json").read_text())
    assert first["model_id"]==MODEL and first["forecast_as_of"]=="2026-12-09"
    assert len(first["forecasts"])==6
    with sqlite3.connect(root/"experience.db") as db:
        rows=db.execute("SELECT model_id,symbol,origin,target,horizon,p,created_at FROM forecasts").fetchall()
        assert len(rows)==90
        assert {r[2] for r in rows}=={"2026-12-09"}
        assert {r[3] for r in rows}=={"2026-12-14"}
        assert {r[4] for r in rows}=={3}
        assert len({r[1] for r in rows})==6
        assert sum(r[0]==MODEL for r in rows)==6
        assert db.execute("SELECT COUNT(*) FROM outcomes").fetchone()[0]==0
        lookup={(r[0],r[1]):r[5] for r in rows}
        for f in first["forecasts"]:
            assert lookup[MODEL,f["symbol"]]==f["p_up"]
            for name,p in f["baseline_probabilities"].items():
                assert lookup[MODEL+":baseline:"+name,f["symbol"]]==p
            for name,p in f["expert_probabilities"].items():
                assert lookup[MODEL+":expert:"+name,f["symbol"]]==p
    provenance={"source_run":SOURCE_RUN,"source_artifact":SOURCE_ARTIFACT,
                "source_commit":SOURCE_COMMIT,"model_id":MODEL,"model_sha256":sha,
                "original_files_sha256":{str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest()
                                         for p in sorted(root.rglob("*")) if p.is_file()}}
    (root/"genesis-provenance.json").write_text(json.dumps(provenance,indent=2))
    print("GENESIS_VERIFIED",len(rows),sha)

if __name__=="__main__":
    main(sys.argv[1])
