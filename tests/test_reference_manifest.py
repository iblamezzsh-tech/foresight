"""Manifest contract; the binary replay is mandatory in its separate pinned-runtime CI job."""
import json
import unittest
from pathlib import Path

class ReferenceManifestTests(unittest.TestCase):
    def test_characterization_is_not_authentic_replay(self):
        m=json.loads((Path(__file__).parent/"fixtures"/"current-reference-manifest.json").read_text())
        self.assertEqual(m["classification"],"current-reference characterization")
        self.assertIs(m["authentic_v09_replay"],False)
        self.assertIn("not archived",m["limitation"])
        self.assertEqual(m["fixture"]["type"],"synthetic_ohlc_macro_not_original_snapshot")
        self.assertEqual(m["fixture"]["horizon"],3)
        self.assertEqual(len(m["expected_p_up_hex"]),6)
        for p in m["expected_p_up_hex"].values():
            self.assertEqual(float.fromhex(p).hex(),p)
            self.assertTrue(0.<=float.fromhex(p)<=1.)
        self.assertRegex(m["artifact_sha256"],r"^[0-9a-f]{64}$")
