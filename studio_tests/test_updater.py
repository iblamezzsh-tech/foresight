import hashlib
import json
from datetime import datetime,timedelta,timezone
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from studio import VERSION
from studio.updater import stage,staged,asset_urls
from studio.persistence import atomic_json


class UpdaterTests(unittest.TestCase):
    def test_no_trust_no_network(self):
        with tempfile.TemporaryDirectory() as tmp:
            with patch("requests.Session") as session:
                self.assertEqual(stage(tmp)["status"],"unconfigured")
                session.assert_not_called()

    def test_only_repo_asset_ids_and_stable_release(self):
        urls=asset_urls({"assets":[{"name":"a","id":1,"url":"https://evil.example"}]})
        self.assertIn("/iblamezzsh-tech/foresight/releases/assets/1",urls["a"])
        with self.assertRaises(ValueError):
            asset_urls({"prerelease":True,"assets":[]})

    def test_staged_is_reverified(self):
        from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
        from cryptography.hazmat.primitives.serialization import Encoding,PublicFormat
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            key=Ed25519PrivateKey.generate()
            (root/"release-trust.pub").write_bytes(key.public_key().public_bytes(Encoding.Raw,PublicFormat.Raw))
            dest=root/"release-2"
            dest.mkdir()
            major,minor,patch_version=map(int,VERSION.split("."))
            newer=f"{major}.{minor}.{patch_version+1}"
            path=dest/f"ForesightStudio-{newer}.exe"
            path.write_bytes(b"candidate")
            m={"schema":1,"channel":"stable","sequence":2,"version":newer,"filename":path.name,
               "expires":(datetime.now(timezone.utc)+timedelta(days=1)).isoformat(),
               "sha256":hashlib.sha256(path.read_bytes()).hexdigest(),"size":path.stat().st_size}
            raw=json.dumps(m).encode()
            (dest/"studio-release.json").write_bytes(raw)
            (dest/"studio-release.sig").write_bytes(key.sign(raw))
            atomic_json(root/"staged.json",{"sequence":2,"filename":path.name})
            self.assertEqual(staged(root)["version"],newer)
            path.write_bytes(b"corrupted")
            with self.assertRaises(ValueError):
                staged(root)


if __name__=="__main__":
    unittest.main()
