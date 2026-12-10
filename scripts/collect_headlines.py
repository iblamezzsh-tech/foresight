"""Record current raw-title features and fit only from previously settled origins."""
import json
import sys
from datetime import datetime,timezone
from pathlib import Path
from foresight.headlines import collect,append_snapshots,fit_headline_expert,predict_headlines
from foresight.ledger import connect,record
from foresight.sessions import latest_completed,origin_window_open

SYMBOLS=["AAPL","MSFT","NVDA","AMZN","GOOGL","META"]
MODEL="b2a08f6413ca3637d657a4b3"
CANDIDATE=MODEL+":headlines_v1"

def main(root):
    root=Path(root)
    archive=root/"headlines"
    origin=latest_completed().date().isoformat()
    if not origin_window_open(origin):
        print("HEADLINE_SNAPSHOT_RESULT "+json.dumps({"status":"outside_origin_window"}))
        return
    path=archive/(origin+".json")
    if not path.exists():
        status=append_snapshots(archive,collect(SYMBOLS))
    else: status={"status":"already_recorded"}
    if not path.exists():
        print("HEADLINE_SNAPSHOT_RESULT "+json.dumps(status))
        return
    current=json.loads(path.read_text())
    all_rows=[r for file in sorted(archive.glob("*.json")) for r in json.loads(file.read_text())["snapshots"]]
    db=connect(root/"experience.db")
    try:
        outcomes={(r[0],r[1]):dict(target=r[2],actual_return=r[3],settled_at=r[4])
            for r in db.execute("""SELECT f.symbol,f.origin,f.target,o.actual_return,o.settled_at
             FROM forecasts f JOIN outcomes o USING(model_id,symbol,origin,horizon)
             WHERE f.model_id=?""",(MODEL,))}
        primary={r[0]:(r[1],r[2]) for r in db.execute("SELECT symbol,target,reference_close FROM forecasts WHERE model_id=? AND origin=?",(MODEL,origin))}
        existing=db.execute("SELECT COUNT(*) FROM forecasts WHERE model_id=? AND origin=?",(CANDIDATE,origin)).fetchone()[0]
    finally: db.close()
    state=fit_headline_expert(all_rows,outcomes,datetime.now(timezone.utc))
    status.update({"training_status":state["status"],"training_dates":state["dates"],"training_rows":state["rows"],
                   "observed_symbols":len(current["snapshots"]),"missing_symbols":current["missing_symbols"]})
    # A partial source cohort is not backfilled and cannot issue a full-universe forecast.
    if not existing and state["model"] is not None and set(primary)==set(SYMBOLS) and {x["symbol"] for x in current["snapshots"]}==set(SYMBOLS):
        rows=current["snapshots"]
        p=predict_headlines(state,rows)
        f=[{"symbol":r["symbol"],"as_of":origin,"target_session":primary[r["symbol"]][0],
            "reference_close":primary[r["symbol"]][1],"p_up":float(v),"status":"abstain"} for r,v in zip(rows,p)]
        status["candidate"]=record(root/"experience.db",{"forecast_as_of":origin,"forecasts":f},
            {"model_id":CANDIDATE,"horizon":3,"synthetic":False,"holdout_end":"2026-11-30"})
    print("HEADLINE_SNAPSHOT_RESULT "+json.dumps(status,allow_nan=False))

if __name__=="__main__":
    main(sys.argv[1])
