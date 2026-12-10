import unittest
from foresight import information_v2 as info
from foresight.information_graph import build

def row(**kw):
    x=dict(schema=1,id="a",document_key="doc",symbol="X",event_id="e",source="wire",
           source_group="wire",publisher="Example",url="https://example.com",
           kind="news",published_at="2024-07-02T15:00:00Z",observed_at="2024-07-02T15:01:00Z",
           text="Company revenue beats estimates in second quarter",facts=[],related_symbols=["Y"])
    x.update(kw)
    return info.parse(x)

class GraphTests(unittest.TestCase):
    def test_revision_prefix(self):
        a=row()
        b=row(id="b",observed_at="2024-07-02T16:00:00Z",text="Company revenue misses estimates")
        old=info.evidence_summary([a,b],"2024-07-02T15:30:00Z")
        new=info.evidence_summary([a,b],"2024-07-02T16:30:00Z")
        self.assertEqual(old["positive_share"],1)
        self.assertEqual(new["positive_share"],0)
        self.assertEqual(new["negative_share"],1)
        self.assertEqual(new["revision_count"],1)

    def test_typed_graph_and_relatedness(self):
        a=row()
        b=row(id="b",document_key="doc2",event_id="e2",text="Company revenue beats estimates in second quarter")
        g=build([a,b])
        self.assertEqual(g["features"]["cross_event_exact_copies"],1)
        self.assertEqual(g["features"]["related_event_pairs"],1)
        self.assertEqual(g["features"]["related_entity_count"],1)
        self.assertTrue(any(e["relation"]=="mentions" for e in g["edges"]))
        self.assertEqual(build([a,b],max_documents=1)["features"]["graph_truncated"],1)

if __name__=="__main__":
    unittest.main()
