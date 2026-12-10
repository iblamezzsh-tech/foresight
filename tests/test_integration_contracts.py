"""Regression tests for cross-module contracts, synthetic fixtures only."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import pandas as pd
from foresight.clock import observation_cutoff
from foresight.expert_catalog import NAMES
from foresight.reasoning import analyze
from foresight.pit_bridge import config_contract,merge,augment,coverage
from foresight.data_intelligence import Warehouse,utc,csv_bytes
from foresight.data_records import RecordStore,COLUMNS
from foresight.settlement_evidence import capture,reconcile
from foresight.registry import load
from foresight.ledger import record,settle,connect
from foresight.experiment_history import reserve
from foresight.review_state import apply

class IntegrationContracts(unittest.TestCase):
    def test_clock_historical_and_requested(self):
        day="2024-07-03"
        self.assertEqual(observation_cutoff(day),pd.Timestamp("2024-07-03T17:00Z"))
        self.assertEqual(observation_cutoff(day,"2024-07-03T18:00Z"),pd.Timestamp("2024-07-03T18:00Z"))
        for bad in ("2024-07-03T16:59Z","2024-07-05T15:00Z","2024-07-03"):
            with self.assertRaises(ValueError):observation_cutoff(day,bad)

    def test_information_reasoning_and_catalog(self):
        from foresight.research_hub import catalog
        self.assertEqual(set(catalog()["experts"]),set(NAMES))
        r=analyze({"p_up":.5,"research_experts":{"information_v2":{"status":"shadow_prediction","p_up":.8,"weight":0.}}})
        self.assertIn("information_v2",{x["source"] for x in r["facts"]})
        self.assertIn("cross_domain_disagreement",r["limitations"])

    def test_archive_receipt_cutoff(self):
        from foresight.research_hub import observed_archives
        cut=pd.Timestamp("2024-07-03T18:00Z")
        raw={"event":pd.DataFrame({"article_date":["2024-07-01"]}),
             "filing":pd.DataFrame({"filing_date":["2024-07-01"]*2,
                   "observed_at":["2024-07-02T21:00Z","2024-07-03T19:00Z"]}),
             "earnings":pd.DataFrame({"date_pub":["2024-07-05"],
                   "observed_at":["2024-07-03T17:00Z"]})}
        out=observed_archives(raw,cut)
        self.assertNotIn("event",out)
        self.assertNotIn("earnings",out)
        self.assertEqual(out["filing"].filing_date.tolist(),["2024-07-02"])
        self.assertEqual(len(raw["filing"]),2)

    def test_pit_key_contract_and_missing(self):
        config={"provider":"v","mapping":{"X":"ID"}}
        c=config_contract(config,["X"])
        f=pd.DataFrame({"symbol":["X","X"],"date":pd.to_datetime(["2024-07-02","2024-07-03"]),"ret1":[.1,.2]})
        obs=pd.DataFrame({"instrument_id":["ID"],"date":["2024-07-02"],"price_status":["ok"],"ret1":[.05]})
        a,cols=merge(f,["ret1"],obs,c)
        self.assertEqual(a.pit_ret1.iloc[0],.05)
        self.assertTrue(pd.isna(a.pit_ret1.iloc[1]))
        self.assertEqual(a.ret1.tolist(),[.1,.2])
        with self.assertRaises(ValueError):merge(f,[],pd.concat([obs,obs]),c)
        with self.assertRaises(ValueError):config_contract(config,["Y"])

    def test_actual_warehouse_raw_revision_settlement(self):
        with tempfile.TemporaryDirectory() as td:
            w=Warehouse(Path(td)/"w.db");store=RecordStore(w)
            cfg={"provider":"v","mapping":{"X":"ID"},"price_policy":"raw_total_return"}
            contract=config_contract(cfg,["X"])
            days=["2024-07-02","2024-07-03","2024-07-05","2024-07-08"]
            values=[100.,50.,51.,52.]
            for day,value in zip(days,values):
                at=day+"T22:00:00Z"
                rows=[["ID","price","close",day,at,at,0,value,"USD","source"]]
                rows.extend([["ID","coverage",m,day,at,at,0,1,"boolean","source"] for m in ("raw_close","corporate_actions")])
                if day==days[1]:rows.append(["ID","action","split_ratio",day,at,at,0,2,"ratio","source"])
                with patch("foresight.data_records.utc",side_effect=lambda v=None:utc(at if v is None else v)):
                    store.ingest("v",csv_bytes(pd.DataFrame(rows,columns=COLUMNS)))
            ref=capture(store,contract,"X",days[0],days[0]+"T22:00:00Z")
            cut=days[-1]+"T22:00:00Z"
            value,detail=reconcile(store,ref,"X",days[0],days[-1],cut,50,52)
            self.assertAlmostEqual(value,.04)
            with self.assertRaises(ValueError):reconcile(store,ref,"X",days[0],days[-1],cut,50,49)
            report={"forecast_as_of":days[0],"forecasts":[{"symbol":"X","as_of":days[0],"target_session":days[-1],
                 "reference_close":100.,"p_up":.55,"status":"abstain","settlement_reference":ref}]}
            bundle={"model_id":"test","synthetic":False,"horizon":3,"holdout_end":"2024-06-01","pit_contract":contract}
            dbpath=Path(td)/"ledger.db"
            with patch("foresight.ledger.latest_completed",return_value=pd.Timestamp(days[0])),patch("foresight.ledger.origin_window_open",return_value=True):
                record(dbpath,report,bundle)
            prices=pd.DataFrame({"symbol":"X","date":pd.to_datetime(days),"close":[50.,50.,51.,52.]})
            stats=settle(dbpath,prices,store=store,cutoff=cut)
            self.assertEqual(stats["reconciled_revisions"],1)
            db=connect(dbpath)
            self.assertAlmostEqual(db.execute("SELECT actual_return FROM outcomes").fetchone()[0],.04)
            self.assertEqual(db.execute("SELECT status FROM settlement_audit").fetchone()[0],"reconciled")
            db.close()

    def test_shared_registry_across_horizons(self):
        with tempfile.TemporaryDirectory() as td:
            path=Path(td)/"shared.db"
            b={"model_id":"a","horizon":3,"holdout_start":"2027-01-01","holdout_end":"2027-06-01"}
            self.assertTrue(reserve(path,b))
            self.assertFalse(reserve(path,dict(b,model_id="b",horizon=7)))
            self.assertFalse(reserve(path,dict(b,model_id="c",holdout_start="2026-01-01",holdout_end="2026-06-01")))

    def test_reviewed_status_never_live_approval(self):
        with tempfile.TemporaryDirectory() as td:
            b={"model_id":"m","horizon":3,"historical_evidence":True,"distribution_evidence":True,"synthetic":False}
            data={"active":"m","review_end":"2024-07-02","review":{"passed":True,"end":"2024-07-02",
                  "baseline_review":{"model_id":"m","all_individual_gates_passed":True}}}
            (Path(td)/"champion-3.json").write_text(json.dumps(data))
            report={"forecast_as_of":"2024-07-03","forecasts":[{"p_up":.6,"status":"abstain","abstention_reasons":["prospective_validation_required"]}]}
            apply(report,b,td)
            self.assertEqual(report["review_state"]["status"],"prospectively_reviewed_research_champion")
            self.assertEqual(report["forecasts"][0]["status"],"abstain")
            self.assertFalse(report["review_state"]["live_approval"])

    def test_autonomy_recovers_without_erasing_prior_state(self):
        from foresight.autonomy import run
        with patch("foresight.autonomy.cycle",side_effect=[RuntimeError("provider"),{"status":"recorded"}]),patch("foresight.autonomy.time.sleep") as sleep:
            r=list(run({},2,60))
        self.assertEqual([x["status"] for x in r],["cycle_failed","recorded"])
        sleep.assert_called_once_with(120)

    def test_integrated_training_and_saved_model(self):
        from foresight.__main__ import demo
        from foresight.engine import predict_saved
        from foresight.prediction import run_prediction
        from foresight.pit_bridge import BASE
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);w=Warehouse(root/"w.db")
            prices=demo();prices.date=pd.to_datetime(prices.date)
            config={"warehouse":str(w.path),"provider":"v","mapping":{s:s for s in prices.symbol.unique()}}
            rng=np.random.default_rng(22)
            observed=prices[["symbol","date"]].rename(columns={"symbol":"instrument_id"}).assign(price_status="ok")
            for name in BASE:observed[name]=rng.normal(size=len(observed))
            manifest={"source_rows_sha256":"synthetic","model_eligible":False}
            with patch("foresight.pit_bridge.feature_panel",return_value=(observed,manifest)):
                report=run_prediction(prices,registry=root/"registry",pit_config=config)
                bundle=load(root/"registry",report["model_id"])
                self.assertIn("pit_ret1",bundle["features"])
                self.assertTrue(any(c.startswith("pit_") for c in bundle["selected_features"]))
                result=predict_saved(bundle,prices,pit_config=config)
                self.assertEqual(len(result["forecasts"]),3)
                self.assertIn("pit_data",result)
                with self.assertRaises(ValueError):predict_saved(bundle,prices)
                with self.assertRaises(ValueError):predict_saved(bundle,prices,pit_config=dict(config,provider="other"))

if __name__=="__main__":unittest.main()
