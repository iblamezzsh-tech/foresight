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

    def test_initial_event_outside_short_window(self):
        a=row(event_id="e",published_at="2024-06-24T15:00:00Z",observed_at="2024-06-24T15:01:00Z")
        b=row("b",event_id="e",facts=[dict(metric="revenue",period="2024Q2",unit="USD",actual=120,
                estimate=100,estimate_observed_at="2024-07-01T15:00:00Z")])
        s=info.evidence_summary([a,b],"2024-07-02T20:00:00Z")
        self.assertEqual(s["early_known_revenue"],0)
        self.assertEqual(s["late_consensus_count"],1)

    def test_nonlinear_candidate_and_legacy_feature_contract(self):
        import numpy as np
        rows=[]
        for i,d in enumerate(pd.date_range("2020-01-01",periods=180)):
            for j,s in enumerate(("X","Y","Z")):
                y=(i+j)%2
                values={c:0. for c in info.COLUMNS}
                values.update(date=d,symbol=s,target=y,text="revenue beats" if y else "revenue misses",
                              early_surprise_revenue=float(y))
                rows.append(values)
        frame=pd.DataFrame(rows)
        state=info.fit_base(frame)
        variants=info.predict_variants(state,frame.iloc[:6])
        self.assertIn("nonlinear_structured",variants)
        self.assertTrue(np.isfinite(variants["nonlinear_structured"]).all())
        # Legacy V2.5 artifacts use their original scaler columns. New
        # features are present in panel output but not injected into old models.
        from sklearn.preprocessing import StandardScaler
        from sklearn.linear_model import LogisticRegression
        from scipy.sparse import csr_matrix
        scaler=StandardScaler()
        values=csr_matrix(scaler.fit_transform(frame[list(info.LEGACY_COLUMNS)]))
        model=LogisticRegression().fit(values,frame.target)
        legacy={**state,"version":info.LEGACY_VERSION,"scaler":scaler,
                "models":{"structured":model},"variant":"structured","nonlinear":None}
        expected=model.predict_proba(values[:6])[:,1]
        np.testing.assert_allclose(info.predict_base(legacy,frame.iloc[:6]),expected)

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
