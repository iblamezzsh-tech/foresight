import tempfile
import unittest
from pathlib import Path
import sqlite3
import pandas as pd
from foresight.ledger import connect
from foresight.information_review import review,BASELINES
from foresight.information_v2 import NAME
from foresight.sessions import target_session

class ReviewTests(unittest.TestCase):
    def test_missing_and_complete_cohorts(self):
        with tempfile.TemporaryDirectory() as root:
            path=Path(root)/"ledger.db";db=connect(path)
            origin="2024-07-02";target=target_session(origin,3).date().isoformat()
            ids=["m","m:research:"+NAME]+["m:baseline:"+n for n in BASELINES]
            for mid in ids:
                db.execute("INSERT INTO forecasts VALUES(?,?,?,?,?,?,?,?,?)",
                           (mid,"X",origin,target,3,"2024-07-02T21:00:00+00:00",.5 if mid.endswith(":neutral") else .6,100.,"research"))
                db.execute("INSERT INTO outcomes VALUES(?,?,?,?,?,?)",
                           (mid,"X",origin,3,target+"T21:00:00+00:00",.01))
            db.commit();db.close()
            a=review(path,"m",["X","Y"],origin,origin,"2024-07-10T00:00:00Z")
            self.assertEqual(a["matched_cohorts"],0)
            b=review(path,"m",["X"],origin,origin,"2024-07-10T00:00:00Z")
            self.assertEqual(b["matched_cohorts"],1)
            self.assertFalse(b["promotion_eligible"])
            self.assertIn("insufficient_prospective_cohorts",b["blockers"])
            self.assertEqual(len(b["comparisons"]),6)
            # A target-day settlement before exchange close is ineligible.
            with sqlite3.connect(path) as db:
                db.execute("DROP TRIGGER immutable_o_update")
                db.execute("UPDATE outcomes SET settled_at=? WHERE model_id=?",(target+"T12:00:00+00:00",ids[1]))
            c=review(path,"m",["X"],origin,origin,"2024-07-10T00:00:00Z")
            self.assertEqual(c["matched_cohorts"],0)
            self.assertEqual(c["invalid_rows"],1)

if __name__=="__main__":unittest.main()
