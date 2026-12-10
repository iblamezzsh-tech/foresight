import tempfile
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
from foresight import information_sentiment as s, information_v2 as info

class SentimentTests(unittest.TestCase):
    def test_training_and_artifact_roundtrip(self):
        phrases={"positive":"Revenue increased strong profit growth","negative":"Profit declined severe loss costs","neutral":"Company published report meeting date"}
        rows=[(f"{text} issuer{chr(97+i//26)}{chr(97+i%26)}",label)
              for label,text in phrases.items() for i in range(60)]
        meta,coef,intercept,report=s.train(rows,dataset_sha256="fixture",min_rows=100)
        self.assertEqual(sum(report[k] for k in ("train_rows","calibration_rows","test_rows")),180)
        self.assertGreater(report["learned"]["macro_f1"],report["prior"]["macro_f1"])
        with tempfile.TemporaryDirectory() as root:
            path=Path(root)/"model.npz";s.save(path,meta,coef,intercept)
            model=s.load(path);a=s.annotate(model,"Revenue increased strong profit growth")
            self.assertAlmostEqual(sum(a["probabilities"]),1.)
            self.assertGreater(a["probabilities"][2],a["probabilities"][0])

    def test_annotation_cutoff_and_mixed_models(self):
        raw=dict(schema=1,id="a",symbol="X",event_id="e",source="wire",source_group="wire",
            url="https://example.org/a",published_at="2024-07-02T15:00:00Z",observed_at="2024-07-02T15:01:00Z",
            kind="news",text="Revenue rises",facts=[],sentiment=dict(model_sha256="a"*64,
                trained_at="2024-07-02T16:00:00Z",probabilities=[.1,.2,.7]))
        a=info.parse(raw)
        self.assertEqual(info.evidence_summary([a],"2024-07-02T15:30:00Z")["learned_sentiment_coverage"],0.)
        f=info.evidence_summary([a],"2024-07-02T20:00:00Z")
        self.assertAlmostEqual(f["learned_sentiment_balance"],.6)
        b=info.parse(dict(raw,id="b",text="Other statement",sentiment=dict(raw["sentiment"],model_sha256="b"*64)))
        f=info.evidence_summary([a,b],"2024-07-02T20:00:00Z")
        self.assertEqual(f["learned_sentiment_mixed_model"],1.)
        self.assertEqual(f["learned_sentiment_coverage"],0.)
        with self.assertRaises(ValueError):
            info.parse(dict(raw,sentiment=dict(raw["sentiment"],probabilities=[.5,.5,.5])))

if __name__=="__main__":unittest.main()
