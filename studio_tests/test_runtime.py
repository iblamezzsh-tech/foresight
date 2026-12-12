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

    def test_explicit_record_and_settlement_commands(self):
        (self.root/"prices.csv").write_text("date,symbol,close,volume\\n")
        args={"prices":"prices.csv","model":"a"*24}
        preview=command(self.root,"forecast",args,self.root)
        self.assertNotIn("--ledger",preview)
        for confirm in (None,False,1,"true"):
            with self.assertRaises(ValueError):
                command(self.root,"record",{**args,"confirm":confirm},self.root)
        actual=command(self.root,"record",{**args,"confirm":True},self.root)
        self.assertEqual(actual,preview+["--ledger",str(self.root.resolve()/"ledger.sqlite")])
        with self.assertRaises(ValueError):
            command(self.root,"settle",{"prices":"prices.csv"},self.root)
        (self.root/"ledger.sqlite").touch()
        settle=command(self.root,"settle",{"prices":"prices.csv"},self.root)
        self.assertEqual(settle[-2:],["--ledger",str(self.root.resolve()/"ledger.sqlite")])

    def test_projected_contributions_are_native_and_model_scoped(self):
        from studio.supervisor import project_forecast
        mid="b"*24
        row={"symbol":"X","p_up":.65,"contribution_roles":{"model_id":mid,"arms":{
            "reference":{"role":"reference","effective_weight":.6},
            "deep":{"role":"cognitive_input","effective_weight":.4},
            "event":{"role":"diagnostic_shadow","effective_weight":0.}}},
            "cognitive_core":{"policy":"validated"},"abstention_reasons":["research_only"]}
        result=project_forecast(row,mid)
        self.assertEqual(result["p_up"],.65)
        self.assertEqual(result["contributions"],[
            {"expert":"reference","role":"reference","weight":.6},
            {"expert":"deep","role":"cognitive_input","weight":.4},
            {"expert":"event","role":"diagnostic_shadow","weight":0.}])
        self.assertEqual(project_forecast(row,"a"*24)["contributions"],[])
        row["contribution_roles"]["arms"]["event"]["effective_weight"]=.1
        self.assertEqual(project_forecast(row,mid)["contributions"],[])
        row["contribution_roles"]["arms"]["reference"]["effective_weight"]=.1
        self.assertEqual(project_forecast(row,mid)["contributions"],[])

    def test_native_demo_train_forecast_command_center_chain(self):
        from foresight.command_center import snapshot
        from studio.supervisor import publish,project
        jobs=Jobs(self.root)
        env=os.environ.copy()
        env["PYTHONPATH"]=str(Path(__file__).resolve().parents[1])
        env["FORESIGHT_EXPERIMENT_DB"]=str(self.root/"experiment-history.sqlite")
        env.pop("FORESIGHT_RELEASE_TOKEN",None)
        def execute(kind,args,success=True):
            job=jobs.submit(kind,kind,args)
            jobs.start(job)
            directory=self.root/"jobs"/job
            directory.mkdir(parents=True)
            cmd=command(self.root,kind,args,directory)
            native=[sys.executable,"-m","studio.native_worker","--workspace",str(self.root),"--job",job,"--",*cmd[4:]]
            proc=subprocess.run(native,cwd=self.root,env=env,capture_output=True,timeout=300)
            (directory/"stdout.log").write_bytes(proc.stdout)
            (directory/"stderr.log").write_bytes(proc.stderr)
            if success:
                self.assertEqual(proc.returncode,0,proc.stderr.decode(errors="replace"))
                publish(self.root,kind,directory)
                jobs.finish(job,"completed",str(directory))
            else:
                self.assertNotEqual(proc.returncode,0)
                self.assertIn("Synthetic models cannot enter prospective evaluation",proc.stderr.decode(errors="replace"))
                jobs.finish(job,"failed","expected synthetic guard")
            return directory
        demo=execute("demo",{})
        prices=str((demo/"prices.csv").relative_to(self.root))
        execute("train",{"prices":prices})
        report=self.root/"reports/latest.json"
        first=json.loads(report.read_text())
        mid=first["model_id"]
        execute("forecast",{"prices":prices,"model":mid})
        second=json.loads(report.read_text())
        self.assertEqual(second["model_id"],mid)
        self.assertEqual(len(second["forecasts"]),3)
        self.assertFalse((self.root/"ledger.sqlite").exists())
        view=project(snapshot(report,self.root/"models",self.root/"ledger.sqlite"))
        self.assertEqual(view["model"],mid)
        self.assertEqual(view["forecast_count"],3)
        self.assertEqual([r["p_up"] for r in view["forecasts"]],[r["p_up"] for r in second["forecasts"]])
        self.assertTrue(all(r["contributions"] for r in view["forecasts"]))
        before=report.read_bytes()
        execute("record",{"prices":prices,"model":mid,"confirm":True},success=False)
        self.assertEqual(report.read_bytes(),before)

    def test_managed_research_contracts(self):
        directory=self.root/"job"
        directory.mkdir()
        (self.root/"source.csv").write_text("date,symbol,close,volume\\n")
        args={"dataset":"market_us","kind":"prices","file":"source.csv"}
        cmd=command(self.root,"warehouse_import",args,directory)
        self.assertIn("studio_user_csv",cmd)
        self.assertIn(str(self.root/"warehouse.sqlite"),cmd)
        for bad in ({"dataset":"../escape"},{"file":"../outside.csv"},{"kind":"unknown"}):
            with self.assertRaises(ValueError):
                command(self.root,"warehouse_import",{**args,**bad},directory)
        auto={"dataset":"market_us","model":"a"*24,"symbols":["AAPL"],"start":"2023-01-01","confirm":True}
        command(self.root,"autonomous",auto,directory)
        self.assertFalse((directory/"autonomous.json").exists())
        cmd=command(self.root,"autonomous",auto,directory,materialize=True)
        cfg=json.loads((directory/"autonomous.json").read_text())
        self.assertEqual(cmd[-2:],["--cycles","1"])
        self.assertEqual(cfg["jobs"][0]["args"]["end"],"latest_completed")
        self.assertEqual(cfg["ledger"],str(self.root/"ledger.sqlite"))
        self.assertFalse(cfg["continual_research"])
        for bad in ({"confirm":False},{"config":"other.json"},{"symbols":["--bad"]}):
            with self.assertRaises(ValueError):
                command(self.root,"autonomous",{**auto,**bad},directory)
        (self.root/"ledger.sqlite").touch()
        cmp={"champion":"a"*24,"challenger":"b"*24,"start":"2026-01-01","end":"2026-02-01"}
        self.assertIn("compare",command(self.root,"compare",cmp,directory))
        with self.assertRaises(ValueError):
            command(self.root,"compare",{**cmp,"start":"2025-01-01"},directory)

    def test_native_warehouse_import_export_health(self):
        from datetime import datetime,timezone
        from studio.supervisor import publish
        from foresight.sessions import latest_completed
        day=latest_completed().date().isoformat()
        (self.root/"source.csv").write_text("date,symbol,close,volume\\n"+day+",FIXTURE,100,1000\\n")
        env=os.environ.copy()
        env["PYTHONPATH"]=str(Path(__file__).resolve().parents[1])
        jobs=Jobs(self.root)
        def execute(kind,args):
            job=jobs.submit(kind,kind,args)
            jobs.start(job)
            directory=self.root/"jobs"/job
            directory.mkdir(parents=True)
            cmd=command(self.root,kind,args,directory,materialize=True)
            native=[sys.executable,"-m","studio.native_worker","--workspace",str(self.root),"--job",job,"--",*cmd[4:]]
            proc=subprocess.run(native,cwd=self.root,env=env,capture_output=True,timeout=60)
            self.assertEqual(proc.returncode,0,proc.stderr.decode(errors="replace"))
            (directory/"stdout.log").write_bytes(proc.stdout)
            publish(self.root,kind,directory)
            jobs.finish(job,"completed","native receipt")
            return directory,json.loads((directory/"result.json").read_text())
        execute("warehouse_import",{"dataset":"fixture","kind":"prices","file":"source.csv"})
        _,verified=execute("warehouse_verify",{})
        self.assertEqual(verified["integrity"],"ok")
        _,health=execute("warehouse_health",{})
        self.assertEqual(health["snapshot_count"],1)
        self.assertEqual(health["integrity"],"ok")
        directory,_=execute("warehouse_export",{"dataset":"fixture","cutoff":datetime.now(timezone.utc).isoformat()})
        self.assertTrue((directory/"snapshot.csv").is_file())
        self.assertTrue((directory/"snapshot.csv.manifest.json").is_file())
        self.assertFalse((self.root/"ledger.sqlite").exists())
        from foresight.ledger import connect
        db=connect(self.root/"ledger.sqlite")
        db.close()
        _,comparison=execute("compare",{"champion":"a"*24,"challenger":"b"*24,"start":"2026-01-02","end":"2026-01-02"})
        self.assertFalse(comparison["passed"])
        self.assertEqual(comparison["reason"],"no_paired_prospective_outcomes")

    def test_autonomous_receipt_failure_and_noop(self):
        from studio.supervisor import publish
        directory=self.root/"job"
        directory.mkdir()
        log=directory/"stdout.log"
        for status in ("outside_origin_window","already_recorded"):
            log.write_text(json.dumps({"status":status}))
            self.assertIn(status,publish(self.root,"autonomous",directory))
            self.assertFalse((self.root/"reports/latest.json").exists())
        for status in ("collection_failed","cycle_failed","window_closed_after_collection"):
            log.write_text(json.dumps({"status":status}))
            with self.assertRaises(ValueError):
                publish(self.root,"autonomous",directory)
            self.assertEqual(json.loads((directory/"result.json").read_text())["status"],status)


if __name__=="__main__":
    unittest.main()
