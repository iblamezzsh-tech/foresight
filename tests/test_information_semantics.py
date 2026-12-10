import unittest
from foresight import information_v2 as info
from foresight import information_semantics as sem, information_evidence as ev

def row(**kw):
    r=dict(schema=1,id="a",symbol="X",event_id="e",source="wire",source_group="wire",
           url="https://example.org/a",published_at="2024-07-02T15:00:00Z",
           observed_at="2024-07-02T15:01:00Z",kind="news",
           text="Revenue rose 12.5% but guidance fell 5%.",facts=[])
    r.update(kw)
    return info.parse(r)

class SemanticTests(unittest.TestCase):
    def test_mixed_metric_and_decimal(self):
        claims=sem.extract("Revenue rose 12.5% but guidance fell 5%.")
        self.assertEqual(len(claims),2)
        self.assertEqual(claims[0]["value"],12.5)
        self.assertEqual(claims[0]["direction"],"up")
        self.assertEqual(claims[1]["direction"],"down")
        self.assertEqual(claims[1]["status"],"forecast")

    def test_no_negated_or_speculative_impact(self):
        for t in ("Revenue did not rise 5%.","Revenue might rise 5%.","Revenue and EPS rose 5%."):
            self.assertTrue(sem.extract(t))
            self.assertTrue(all(sem.impact(c) is None for c in sem.extract(t)))
        c=sem.extract("Policy rates rose 25 basis points.")[0]
        self.assertEqual(c["unit"],"bps")
        self.assertEqual(sem.impact(c)["sign"],"negative")

    def test_claim_conflict_and_copy(self):
        a=row(text="Revenue rose 5%.")
        b=row(id="b",text="Revenue fell 5%.")
        copied=row(id="c",event_id="other",text="Revenue rose 5%.")
        summary=sem.summarize([a,b,copied])
        self.assertEqual(summary["features"]["claim_conflict_count"],1)
        self.assertEqual(summary["features"]["semantic_copy_count"],1)
        self.assertEqual(summary["features"]["impact_hypothesis_count"],0)

    def test_unit_ambiguity_suppresses_surprise(self):
        fact=dict(metric="revenue",period="2024Q2",unit="USD",actual=120,
                  estimate=100,estimate_observed_at="2024-07-01T15:00:00Z")
        a=row(facts=[fact])
        b=row(id="b",source="other",facts=[dict(fact,unit="EUR")])
        audit=ev.summarize([a,b])
        self.assertEqual(audit["features"]["numeric_unit_mismatch_count"],1)
        self.assertTrue(all(f["actual"] is None for f in audit["facts"]))
        summary=info.evidence_summary([a,b],"2024-07-02T20:00:00Z")
        self.assertEqual(summary["known_revenue"],0)
        self.assertEqual(summary["verified_fact_count"],0)

    def test_future_evidence_invariance(self):
        a=row()
        b=row(id="b",observed_at="2024-07-02T21:00:00Z",text="Revenue fell 20%.")
        self.assertEqual(info.evidence_summary([a,b],"2024-07-02T20:00:00Z"),
                         info.evidence_summary([a],"2024-07-02T20:00:00Z"))

if __name__=="__main__":unittest.main()
