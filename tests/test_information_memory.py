import unittest
import pandas as pd
from foresight import information_v2 as info
from foresight.information_memory import stories

def row(id="a",text="Company revenue rose 12 percent in the latest quarter",**kw):
    r=dict(schema=1,id=id,symbol="X",event_id=id,source="wire",source_group="wire",
           url="https://example.org/"+id,published_at="2024-07-02T15:00:00Z",
           observed_at="2024-07-02T15:01:00Z",kind="news",text=text,facts=[])
    r.update(kw)
    return info.parse(r)

class MemoryTests(unittest.TestCase):
    def test_similarity_never_merges_different_numbers_or_signs(self):
        a=row()
        b=row("b",text="Company revenue rose 12 percent in the latest quarter today")
        c=row("c",text="Company revenue rose 13 percent in the latest quarter")
        d=row("d",text="Company revenue fell 12 percent in the latest quarter")
        groups,truncated=stories([d,c,b,a])
        self.assertEqual(len(groups),3)
        self.assertEqual(truncated,0)
        self.assertEqual(stories([a,b,c,d],max_documents=2)[1],1)

    def test_consensus_after_first_publication(self):
        a=row(event_id="e")
        b=row("b",event_id="e",published_at="2024-07-02T16:00:00Z",observed_at="2024-07-02T16:01:00Z",
              facts=[dict(metric="revenue",period="2024Q2",unit="USD",actual=120,
                          estimate=100,estimate_observed_at="2024-07-02T15:30:00Z")])
        s=info.evidence_summary([a,b],"2024-07-02T20:00:00Z")
        self.assertEqual(s["late_consensus_count"],1)
        self.assertEqual(s["early_surprise_known"],0)
        self.assertEqual(s["early_known_revenue"],0)
        self.assertNotIn("surprise_revenue",info.MODEL_COLUMNS)
        self.assertIn("early_surprise_revenue",info.MODEL_COLUMNS)

    def test_fiscal_memory_and_future_revision(self):
        a=row("old",kind="filing",published_at="2024-04-01T14:00:00Z",observed_at="2024-04-01T14:01:00Z",
              facts=[dict(metric="revenue",period="2024-01-01/2024-03-31",unit="USD",actual=100)])
        b=row("new",kind="filing",facts=[dict(metric="revenue",period="2024-04-01/2024-06-30",unit="USD",actual=120)])
        c=row("future",kind="filing",published_at="2024-07-03T14:00:00Z",observed_at="2024-07-03T14:01:00Z",
              facts=[dict(metric="revenue",period="2024-04-01/2024-06-30",unit="USD",actual=200)])
        key=pd.DataFrame({"symbol":["X"],"date":pd.to_datetime(["2024-07-02"])})
        s=info.panel([a,b,c],key)
        self.assertEqual(s.iloc[0].memory_growth_known_revenue,1)
        self.assertAlmostEqual(s.iloc[0].memory_growth_revenue,1/6)
        pd.testing.assert_frame_equal(s,info.panel([a,b],key))

if __name__=="__main__":unittest.main()
