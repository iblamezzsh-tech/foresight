import unittest
import numpy as np
import pandas as pd
from foresight import information_v2 as info
from foresight.information_validation import diagnostics

class ValidationTests(unittest.TestCase):
    def test_purged_calibration(self):
        rows=[]
        for i,d in enumerate(pd.date_range("2020-01-01",periods=220)):
            for s in ("X","Y"):
                f={c:0. for c in info.COLUMNS}
                f.update(date=d,label_end=d+pd.Timedelta(days=3),symbol=s,target=i%2,
                         text="revenue beats" if i%2 else "revenue misses")
                rows.append(f)
        frame=pd.DataFrame(rows)
        state=info.fit(frame)
        self.assertEqual(state["calibration_status"],"chronological_selection")
        details=state["calibration_details"]
        self.assertLess(details["fit_label_end"],details["calibration_start"])
        self.assertLess(details["calibration_label_end"],details["selection_start"])
        p=info.predict(state,frame.iloc[-10:])
        self.assertTrue(np.isfinite(p).all())
        y=frame.iloc[-10:].target.to_numpy()
        self.assertGreater(p[y==1].mean(),p[y==0].mean())
        self.assertIn(state["variant"],{"joint","structured","text","latent_joint"})
        self.assertIn("joint:identity",details["selection_log_loss"])
        self.assertEqual(info.fit(frame.iloc[:240])["calibration_status"],"insufficient_independent_blocks")

    def test_reliability_edges(self):
        result=diagnostics([0,1],[0.,1.])
        self.assertEqual(result["ece"],0.)
        self.assertEqual(sum(b["rows"] for b in result["bins"]),2)
        with self.assertRaises(ValueError):
            diagnostics([0],[float("nan")])

if __name__=="__main__":
    unittest.main()
