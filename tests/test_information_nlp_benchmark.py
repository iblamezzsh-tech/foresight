import json
import unittest
import pandas as pd
from foresight.information_nlp_benchmark import benchmark,LABELS

class NLPBenchmarkTests(unittest.TestCase):
    def test_separate_events_and_labels(self):
        rows=[]
        phrases={"reported":"Revenue rose","forecast":"Revenue outlook forecasts",
                 "uncertain":"Revenue might rise","negated":"Revenue did not rise"}
        for i,d in enumerate(pd.date_range("2020-01-01",periods=60)):
            for k in LABELS:
                rows.append(dict(text=phrases[k]+f" {i+1} percent",label=k,
                                 event_id=str(i)+k,observed_at=d.isoformat()+"Z"))
        data="\n".join(json.dumps(r) for r in rows).encode()
        out=benchmark(data,"2020-01-31T00:00:00Z")
        self.assertEqual(out["train_rows"],120)
        self.assertEqual(out["test_rows"],120)
        self.assertGreater(out["learned"]["balanced_accuracy"],out["majority"]["balanced_accuracy"])
        rows[-1]["event_id"]=rows[0]["event_id"]
        with self.assertRaises(ValueError):
            benchmark("\n".join(json.dumps(r) for r in rows).encode(),"2020-01-31T00:00:00Z")

if __name__=="__main__":unittest.main()
