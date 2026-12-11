"""Documentation contract checks only; no predictive performance assertion."""
import re
import unittest
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]

class DocumentedContractTests(unittest.TestCase):
    def test_readme_has_one_current_status_and_explicit_roles(self):
        s=(ROOT/"README.md").read_text(encoding="utf-8")
        self.assertEqual(re.findall(r"^## Current status$",s,re.M),["## Current status"])
        self.assertNotRegex(s,r"(?im)^\s*(?:\*\*)?Current (?:version|engine)")
        self.assertNotIn("with zero decision weight",s)
        self.assertNotIn("Primary forecasts and approval policy are unchanged",s)
        self.assertIn("is intended to default",s)
        self.assertIn("contingent on verified golden evidence (PR1)",s)
        for token in ("2.0-cognitive","explicit opt-in","contribution_roles","diagnostic_shadow",
                      "cognitive_input","effective_weight","not persisted in the ledger",
                      "CHANGELOG.md","docs/evaluation-protocol.md"):
            self.assertIn(token,s)
        for v in ("V0.7.0","V0.8.0"):
            self.assertNotIn(v,s)
            self.assertIn(v,(ROOT/"CHANGELOG.md").read_text(encoding="utf-8"))

    def test_evaluation_protocol_has_one_prespecified_hypothesis(self):
        s=(ROOT/"docs/evaluation-protocol.md").read_text(encoding="utf-8")
        self.assertEqual(len(re.findall(r"^H0:",s,re.M)),1)
        self.assertEqual(len(re.findall(r"^H1:",s,re.M)),1)
        for token in ("2.0-cognitive","frozen V0.9","window ID","runtime lock",
                      "three exchange sessions","paired date-mean Brier",
                      "252 complete","24-session block bootstrap","10,000 replicates",
                      "fixed seed 42","Familywise alpha 0.05","family size exactly one",
                      "without confirmatory claims","Sealed prospective window",
                      "No tuning","optional stopping","insufficient evidence",
                      "No predictive edge","not activated"):
            self.assertIn(token,s)
