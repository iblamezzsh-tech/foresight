import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from datetime import datetime,timedelta,timezone
from unittest.mock import patch,Mock

from studio import VERSION
from studio.launcher import read_state,prepare,runtime,installed_version
from studio.persistence import atomic_json
from studio.contracts import wire,decode


class LauncherTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)
        self.slot("0.1.0")
        self.state=read_state(self.root,"0.1.0")
    def slot(self,slot):
        path=self.root/"versions"/slot
        path.mkdir(parents=True,exist_ok=True)
        (path/"python.exe").write_bytes(b"fixture")
        return path
    def test_interrupted_activation_preserves_active(self):
        self.state["pending"]={"slot":"9.1.0--9--abcdef012345","sequence":9}
        atomic_json(self.root/"active-runtime.json",self.state)
        state=read_state(self.root,"0.1.0")
        self.assertEqual(state["active"],"0.1.0")
        self.assertIsNone(state["pending"])
        self.assertEqual(state["blocked_sequence"],9)
    def test_runtime_path_validation(self):
        with self.assertRaises(ValueError):
            runtime(self.root,"../outside")
        self.assertEqual(installed_version("9.1.0--9--abcdef012345"),"9.1.0")
    def test_failed_install_retains_previous_and_blocks(self):
        data={"version":"9.1.0","sequence":9,"path":str(self.root/"installer.exe")}
        with patch("studio.launcher.staged",return_value=data),patch("studio.launcher.spawn",return_value=Mock(**{"wait.return_value":7})):
            with self.assertRaises(RuntimeError):
                prepare(self.root,self.state)
        state=read_state(self.root,"0.1.0")
        self.assertEqual(state["active"],"0.1.0")
        self.assertEqual(state["blocked_sequence"],9)
        self.assertIsNone(state["pending"])
    def test_successful_preflight_is_not_activation(self):
        data={"version":"9.1.0","sequence":9,"path":str(self.root/"installer.exe")}
        def install(exe,args,**kwargs):
            dest=Path(next(a[5:] for a in args if a.startswith("/DIR=")))
            dest.mkdir(parents=True)
            (dest/"python.exe").write_bytes(b"fixture")
            return Mock(**{"wait.return_value":0})
        with patch("studio.launcher.staged",return_value=data),patch("studio.launcher.spawn",side_effect=install),patch("studio.launcher.probe") as probe:
            slot=prepare(self.root,self.state)
            self.assertEqual(self.state["active"],"0.1.0")
            self.assertEqual(self.state["pending"]["slot"],slot)
            probe.assert_called_once()
    def test_supervisor_update_lease(self):
        workspace=self.root/"workspace"
        env=os.environ.copy()
        env["PYTHONPATH"]=str(Path(__file__).resolve().parents[1])
        cmd=[sys.executable,"-u","-m","studio.supervisor","--workspace",str(workspace)]
        proc=subprocess.Popen(cmd,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,env=env)
        out,err=proc.communicate(wire({"action":"prepare_update","id":"install"}),timeout=30)
        self.assertEqual(proc.returncode,0,err.decode(errors="replace"))
        self.assertTrue(any(decode(line)["type"]=="update_ready" for line in out.splitlines()))
    def test_queued_job_prevents_update(self):
        workspace=self.root/"workspace"
        env=os.environ.copy()
        env["PYTHONPATH"]=str(Path(__file__).resolve().parents[1])
        cmd=[sys.executable,"-u","-m","studio.supervisor","--workspace",str(workspace)]
        proc=subprocess.Popen(cmd,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,env=env)
        out,err=proc.communicate(wire({"action":"submit","id":"demo","kind":"demo","args":{}})+wire({"action":"prepare_update","id":"install"}),timeout=30)
        self.assertEqual(proc.returncode,0,err.decode(errors="replace"))
        self.assertTrue(any(decode(line)["type"]=="update_busy" for line in out.splitlines()))

    @unittest.skipUnless(os.name=="nt","Windows DPAPI")
    def test_dpapi_roundtrip(self):
        from studio.credentials import store_token,load_token,pin_key
        root=self.root/"updates"
        store_token(root,"fixture-not-real-token")
        self.assertNotIn(b"fixture-not-real-token",(root/"github-token.dpapi").read_bytes())
        self.assertEqual(load_token(root),"fixture-not-real-token")
        store_token(root,"")
        self.assertIsNone(load_token(root))
        pin_key(root,"ab"*32)
        with self.assertRaises(ValueError):
            pin_key(root,"cd"*32)


if __name__=="__main__":
    unittest.main()
