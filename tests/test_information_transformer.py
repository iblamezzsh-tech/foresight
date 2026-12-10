import json
import tempfile
import unittest
from pathlib import Path
from foresight.information_transformer import verify_manifest,sha_file,LABELS

class TransformerContractTests(unittest.TestCase):
    def test_local_checkpoint_manifest_contract(self):
        # Test manifest validation only: bytes below are NOT model weights.
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            (root/"config.json").write_text(json.dumps({"id2label":{str(i):s for i,s in enumerate(LABELS)}}))
            (root/"model.safetensors").write_bytes(b"fixture")
            (root/"tokenizer.json").write_text("{}")
            manifest={"schema":1,"labels":list(LABELS),"training_completed_at":"2024-01-01T00:00:00Z",
                      "files":{p.name:sha_file(p) for p in root.iterdir()}}
            (root/"information-manifest.json").write_text(json.dumps(manifest))
            m=verify_manifest(root,"2025-01-01T00:00:00Z")
            self.assertEqual(m["labels"],list(LABELS))
            with self.assertRaises(ValueError):verify_manifest(root,"2023-01-01T00:00:00Z")
            (root/"model.safetensors").write_bytes(b"changed")
            with self.assertRaises(ValueError):verify_manifest(root,"2025-01-01T00:00:00Z")

if __name__=="__main__":unittest.main()
