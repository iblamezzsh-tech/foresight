import json
import unittest

import numpy as np
import pandas as pd
from foresight import information_v2 as info

def record(**overrides):
    r = dict(schema=1, id="a", symbol="X", event_id="e", source="wire",
             source_group="wire-owner", url="https://example.com/a",
             published_at="2024-07-02T15:00:00Z", observed_at="2024-07-02T15:01:00Z",
             kind="earnings", text="Revenue beats estimates.",
             facts=[dict(metric="revenue", period="2024Q2", unit="USD",
                         actual=120, estimate=100, estimate_observed_at="2024-07-01T15:00:00Z")])
    r.update(overrides)
    return r

class InformationV2Tests(unittest.TestCase):
    def test_negation_and_uncertainty(self):
        self.assertEqual(info.directional("Revenue does not exceed estimates."), (False, False, False, True))
        self.assertEqual(info.directional("Revenue may beat estimates."), (False, False, True, False))
        self.assertTrue(info.directional("Revenue beats estimates.")[0])
        self.assertTrue(info.directional("Revenue misses estimates.")[1])

    def test_timestamp_and_consensus_vintage(self):
        for change in (dict(observed_at="2024-07-02"), dict(observed_at="2024-07-01T00:00:00Z"),
                       dict(published_at="2024-07-01T00:00:00Z")):
            with self.assertRaises(ValueError):
                info.parse(record(**change))

    def test_close_cutoff_and_prefix(self):
        earlier = info.parse(record())
        later = info.parse(record(id="b", event_id="new", observed_at="2024-07-02T21:00:00Z"))
        keys = pd.DataFrame({"symbol":["X","X"], "date":pd.to_datetime(["2024-07-02","2024-07-03"])})
        full = info.panel([earlier,later],keys)
        prefix = info.panel([earlier],keys.iloc[:1])
        pd.testing.assert_frame_equal(full.iloc[:1].reset_index(drop=True),prefix)
        self.assertEqual(full.event_count.tolist(),[1,2])

    def test_conflicts_and_lineage(self):
        a = info.parse(record())
        b = info.parse(record(id="b", source="syndicate"))
        c = info.parse(record(id="c", source="independent",source_group="another",text="Issuer revenue exceeded consensus."))
        cut = "2024-07-02T20:00:00Z"
        f = info.evidence_summary([a,b],cut)
        self.assertEqual(f["independent_agreement"],0)
        self.assertEqual(f["event_count"],1)
        self.assertEqual(f["positive_share"],1)
        self.assertEqual(info.evidence_summary([a,c],cut)["independent_agreement"],1)
        copied = info.parse(record(id="copy", source="copy", source_group="other"))
        self.assertEqual(info.evidence_summary([a,copied],cut)["independent_agreement"],0)
        raw = record(id="c",source="independent",source_group="another")
        raw["facts"][0]["actual"] = 130
        f = info.evidence_summary([a,info.parse(raw)],cut)
        self.assertEqual(f["fact_conflicts"],1)
        self.assertEqual(f["known_revenue"],0)
        self.assertEqual(f["surprise_revenue"],0)

    def test_duplicate_identity_and_missing(self):
        a = record()
        line = json.dumps(a)
        self.assertEqual(len(info.load_bytes((line+"\n"+line).encode())),1)
        with self.assertRaises(ValueError):
            info.load_bytes((line+"\n"+json.dumps(record(text="Different."))).encode())
        self.assertIsNone(info.evidence_summary([info.parse(a)],"2024-07-02T14:00:00Z"))

    def test_same_period_ratios_and_stale_release(self):
        raw = record()
        raw["facts"].extend([
            dict(metric="net_income",period="2024Q2",unit="USD",actual=24),
            dict(metric="cash",period="2024Q1",unit="USD",actual=40),
            dict(metric="assets",period="2024Q2",unit="USD",actual=200)])
        f = info.evidence_summary([info.parse(raw)],"2024-07-02T20:00:00Z")
        self.assertAlmostEqual(f["ratio_profit_margin"],.2)
        self.assertEqual(f["ratio_known_cash_assets"],0)
        stale = info.parse(record(published_at="2024-06-01T00:00:00Z",
                                  facts=[]))
        self.assertIsNone(info.evidence_summary([stale],"2024-07-02T20:00:00Z"))

    def test_optional_hub_without_market_context(self):
        from foresight import research_hub as hub
        from foresight.sessions import sessions
        days = sessions("2023-01-01","2023-08-01")[:130]
        records = []
        keys = []
        for i, d in enumerate(days):
            for sym in ("X","Y"):
                day = d.date().isoformat()
                records.append(info.parse(record(symbol=sym,id=day,event_id=day,
                    published_at=day+"T14:00:00Z",observed_at=day+"T14:01:00Z",
                    facts=[],text="Revenue beats estimates" if i%2 else "Revenue misses estimates")))
                keys.append(dict(symbol=sym,date=d,target=i%2,label_end=d+pd.Timedelta(days=3)))
        keys = pd.DataFrame(keys)
        train = keys.iloc[:240]
        cutoff = days[120]+pd.Timedelta(days=0)
        train = train[train.label_end < cutoff]
        prices = keys[["symbol","date"]].assign(close=100.,volume=1000.)
        raw = {info.NAME:records}
        state = hub.fit(prices,train,raw,cutoff)
        self.assertIn(info.NAME,state["models"])
        test = keys.iloc[240:]
        pred = hub.predict(state,prices,test,raw)
        self.assertEqual(len(pred[info.NAME]),len(test))
        report = {"forecasts":[{"symbol":test.iloc[0].symbol,
                               "as_of":test.iloc[0].date.date().isoformat(),"p_up":.61}]}
        hub.attach(report,state,pred)
        self.assertEqual(report["forecasts"][0]["p_up"],.61)
        self.assertEqual(report["forecasts"][0]["research_experts"][info.NAME]["weight"],0.)
        missing=hub.fit(prices,train,{info.NAME:[]},cutoff)
        self.assertNotIn(info.NAME,missing["models"])

    def test_information_ledger_integration_and_zero_weight(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from unittest.mock import patch
        from foresight.ledger import record as record_forecasts, connect
        from foresight.research_hub import attach, evaluate_matched, NAMES, SCHEMA
        from foresight.sessions import target_session
        origin="2024-07-02"
        keys=pd.DataFrame({"symbol":["X"],"date":pd.to_datetime([origin]),"target":[1]})
        state={"schema":SCHEMA,"models":{},"status":{info.NAME:{"status":"trained_shadow"}}}
        predictions={info.NAME:keys[["symbol","date"]].assign(p=.61)}
        forecast={"symbol":"X","as_of":origin,"target_session":target_session(origin,3).date().isoformat(),
                  "reference_close":100.,"p_up":.55,"status":"abstain"}
        report={"forecast_as_of":origin,"forecasts":[forecast]}
        attach(report,state,predictions)
        self.assertEqual(forecast["p_up"],.55)
        self.assertEqual(forecast["research_experts"][info.NAME]["weight"],0.)
        self.assertIn("deep",forecast["research_experts"])
        self.assertIn(info.NAME,evaluate_matched(state,predictions,keys,np.array([.55]))["experts"])
        bundle={"synthetic":False,"holdout_end":"2024-06-01","model_id":"m","horizon":3}
        with TemporaryDirectory() as root, patch("foresight.ledger.latest_completed",return_value=pd.Timestamp(origin)), patch("foresight.ledger.origin_window_open",return_value=True):
            path=Path(root)/"ledger.db"
            result=record_forecasts(path,report,bundle)
            self.assertEqual(result["research_inserted"],1)
            with connect(path) as db:
                self.assertEqual(db.execute("SELECT p FROM forecasts WHERE model_id=?",("m:research:"+info.NAME,)).fetchone()[0],.61)
            forecast["research_experts"][info.NAME]["weight"]=.1
            with self.assertRaises(ValueError):
                record_forecasts(path,report,bundle)

    def test_challenger_fit_and_unseen_text(self):
        rows = []
        for i,d in enumerate(pd.date_range("2020-01-01",periods=120)):
            for s in ("X","Y"):
                y = i%2
                f = {c:0. for c in info.COLUMNS}
                f.update(date=d,symbol=s,target=y,text="revenue beats" if y else "revenue misses")
                rows.append(f)
        frame = pd.DataFrame(rows)
        self.assertIsNone(info.fit(frame.iloc[:10]))
        state = info.fit(frame)
        p = info.predict(state,frame.iloc[:6])
        self.assertTrue(np.isfinite(p).all())
        self.assertGreater(p[2],p[0])
        self.assertTrue(np.isfinite(info.predict(state,frame.iloc[:1].assign(text="unseen words"))).all())

if __name__ == "__main__":
    unittest.main()
