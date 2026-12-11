import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from datetime import datetime,timezone,timedelta

from studio.contracts import command,decode,wire
from studio.persistence import Jobs,WorkspaceLock
from studio.resources import admission
from studio.update_verifier import verify_release


class RuntimeTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name)
    def test_contract_roundtrip_and_validation(self):
        self.assertEqual(decode(wire({"action":"submit"}))["action"],"submit")
        with self.assertRaises(ValueError):
            decode(b'{"protocol":9}')
        with self.assertRaises(ValueError):
            command(self.root,"market",{"symbols":["--out"],"start":"2020-01-01","end":"2021-01-01"},self.root)
        with self.assertRaises(ValueError):
            command(self.root,"train",{"prices":"../outside.csv"},self.root)
        with self.assertRaises(ValueError):
            command(self.root,"autonomous",{"config":"x"},self.root)
    def test_native_command_contract(self):
        (self.root/"prices.csv").write_text("date,symbol,close,volume\n")
        cmd=command(self.root,"train",{"prices":"prices.csv"},self.root)
        self.assertIn("run",cmd)
        self.assertEqual(Path(cmd[cmd.index("--registry")+1]).resolve(),(self.root/"models").resolve())
        self.assertIn("3",cmd)
    def test_idempotency_and_recovery(self):
        jobs=Jobs(self.root)
        job=jobs.submit("request","demo",{})
        self.assertEqual(job,jobs.submit("request","demo",{}))
        with self.assertRaises(ValueError):
            jobs.submit("request","market",{})
        jobs.start(job)
        other=jobs.submit("other","demo",{})
        self.assertFalse(jobs.cancel(job))
        restarted=Jobs(self.root)
        states={r["id"]:r["state"] for r in restarted.rows()}
        self.assertEqual(states[job],"interrupted")
        self.assertEqual(states[other],"cancelled")
    def test_lock(self):
        with WorkspaceLock(self.root/"lock"):
            with self.assertRaises(RuntimeError):
                with WorkspaceLock(self.root/"lock"):
                    pass
        with WorkspaceLock(self.root/"lock"):
            pass
    def test_admission(self):
        self.assertIsNotNone(admission("train",{"disk_free":10**10,"ram_available":1024}))
        self.assertIsNone(admission("train",{"disk_free":10**10,"ram_available":4*1024**3}))
    def test_supervisor_handshake(self):
        env=os.environ.copy()
        env["PYTHONPATH"]=str(Path(__file__).resolve().parents[1])
        proc=subprocess.Popen([sys.executable,"-u","-m","studio.supervisor","--workspace",str(self.root)],
                              stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,env=env)
        out,err=proc.communicate(wire({"action":"shutdown","id":"exit"}),timeout=30)
        self.assertEqual(proc.returncode,0,err.decode(errors="replace"))
        self.assertTrue(any(decode(l)["type"]=="ready" for l in out.splitlines()))
    def test_native_worker_real_demo_and_intent(self):
        jobs=Jobs(self.root)
        job=jobs.submit("demo-request","demo",{})
        jobs.start(job)
        directory=self.root/"jobs"/job
        directory.mkdir(parents=True)
        env=os.environ.copy()
        env["PYTHONPATH"]=str(Path(__file__).resolve().parents[1])
        cmd=[sys.executable,"-m","studio.native_worker","--workspace",str(self.root),"--job",job,
             "--","demo","--out",str(directory/"prices.csv")]
        p=subprocess.run(cmd,cwd=self.root,env=env,capture_output=True,timeout=60)
        self.assertEqual(p.returncode,0,p.stderr.decode(errors="replace"))
        self.assertTrue((directory/"prices.csv").is_file())
        jobs.finish(job,"completed","native demo")
        p=subprocess.run(cmd,cwd=self.root,env=env,capture_output=True,timeout=30)
        self.assertNotEqual(p.returncode,0)
    def test_signed_installer_and_rollback(self):
        from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
        from cryptography.hazmat.primitives.serialization import Encoding,PublicFormat
        key=Ed25519PrivateKey.generate()
        pub=key.public_key().public_bytes(Encoding.Raw,PublicFormat.Raw)
        path=self.root/"ForesightStudio-0.1.1.exe"
        path.write_bytes(b"installer")
        manifest={"schema":1,"channel":"stable","sequence":2,"version":"0.1.1",
                  "expires":(datetime.now(timezone.utc)+timedelta(days=1)).isoformat(),
                  "filename":path.name,"sha256":hashlib.sha256(path.read_bytes()).hexdigest(),"size":path.stat().st_size}
        raw=json.dumps(manifest).encode()
        sig=key.sign(raw)
        self.assertEqual(verify_release(raw,sig,pub,path,1)["sequence"],2)
        with self.assertRaises(ValueError):
            verify_release(raw,sig,pub,path,2)
        path.write_bytes(b"malicious")
        with self.assertRaises(ValueError):
            verify_release(raw,sig,pub,path,1)


if __name__=="__main__":
    unittest.main()
