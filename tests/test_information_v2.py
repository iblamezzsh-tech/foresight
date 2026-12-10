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
        c = info.parse(record(id="c", source="independent",source_group="another"))
        cut = "2024-07-02T20:00:00Z"
        f = info.evidence_summary([a,b],cut)
        self.assertEqual(f["independent_agreement"],0)
        self.assertEqual(f["event_count"],1)
        self.assertEqual(f["positive_share"],1)
        self.assertEqual(info.evidence_summary([a,c],cut)["independent_agreement"],1)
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
