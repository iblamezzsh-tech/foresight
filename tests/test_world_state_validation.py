import unittest
import numpy as np
import pandas as pd
from foresight.world_state_validation import ablate

class AblationTests(unittest.TestCase):
    def test_purge_and_matched_rows(self):
        rng=np.random.default_rng(11)
        n=420
        dates=pd.bdate_range("2020-01-01",periods=n)
        x=rng.normal(size=n)
        f=pd.DataFrame({"date":dates,"label_end":pd.Series(dates).shift(-3),
                        "symbol":"X","target":(x>0).astype(int),"ret60":rng.normal(size=n),
                        "vol20":.02,"ws_v3_factor_beta_equity":x})
        cols=["ret60","vol20","ws_v3_factor_beta_equity"]
        r=ablate(f,cols,3,dates[320])
        self.assertLess(r["train_label_end"],r["holdout_start"])
        self.assertEqual(r["test_dates"],97)
        self.assertEqual(r["families"]["factor"]["active_features"],["ws_v3_factor_beta_equity"])
        self.assertLess(r["families"]["factor"]["metrics"]["log_loss"],r["baseline"]["log_loss"])
        self.assertEqual(len(r["evaluation_keys_sha256"]),64)
        self.assertEqual(r["status"],"research_only")

if __name__=="__main__":unittest.main()
