"""Qt Quick desktop shell. No AI imports or blocking model work in GUI."""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import sys
import uuid
import re

from PySide6.QtCore import QObject, Property, Signal, Slot, QProcess, QProcessEnvironment, QUrl, QTimer, qInstallMessageHandler
from PySide6.QtGui import QGuiApplication, QDesktopServices
from PySide6.QtQml import QQmlApplicationEngine
from PySide6.QtQuick import QQuickWindow

from . import VERSION
from .contracts import wire,decode,MAX_MESSAGE,interpreter
from .persistence import atomic_json
from .credentials import pin_key,store_token


class Controller(QObject):
    changed=Signal()
    snapshotChanged=Signal()
    runtimeChanged=Signal()
    jobsChanged=Signal()
    updateChanged=Signal()
    connectedChanged=Signal()
    noticeChanged=Signal()
    closed=Signal()
    def __init__(self,workspace):
        super().__init__()
        self.workspace=Path(workspace).resolve()
        self._state={}
        self._status={}
        self._jobs=[]
        self._notice="Connecting to local runtime…"
        try:
            self._launch_message=json.loads((self.workspace.parent/"launch-status.json").read_text()).get("message","")
        except (OSError,ValueError,AttributeError):
            self._launch_message=""
        self._connected=False
        self._closing=False
        self._apply=False
        self._update_request=None
        self._managed=os.environ.get("FORESIGHT_MANAGED_LAUNCH")=="1"
        self._activation_pending=False
        self._buf=b""
        self._update={"status":"unconfigured","message":"Checking release channel configuration"}
        self._update_dir=self.workspace.parent/"updates"
        self._auto_apply=False
        try:
            self._auto_apply=json.loads((self._update_dir/"preferences.json").read_text()).get("auto_apply") is True
        except (OSError,ValueError,AttributeError):
            pass
        self.update_proc=QProcess(self)
        self.update_proc.setProgram(interpreter())
        self.update_proc.finished.connect(self.update_finished)
        self.update_proc.errorOccurred.connect(lambda *args:self.update_error())
        self.update_timer=QTimer(self)
        self.update_timer.setInterval(60*60*1000)
        self.update_timer.timeout.connect(self.check_update)
        if not os.environ.get("FORESIGHT_DISABLE_UPDATES"):
            self.update_timer.start()
            QTimer.singleShot(2500,self.check_update)
        self.process=QProcess(self)
        self.process.setProgram(interpreter())
        self.process.setArguments(["-u","-m","studio.supervisor","--workspace",str(self.workspace)])
        env=QProcessEnvironment.systemEnvironment()
        env.insert("PYTHONPATH",str(Path(__file__).resolve().parent.parent))
        env.insert("PYTHONUTF8","1")
        env.remove("FORESIGHT_RELEASE_TOKEN")
        self.process.setProcessEnvironment(env)
        self.process.readyReadStandardOutput.connect(self.read)
        self.process.readyReadStandardError.connect(self.drain)
        self.process.finished.connect(self.finished)
        self.process.errorOccurred.connect(self.error)
        self.process.start()

    @Property(bool,notify=updateChanged)
    def managed(self): return self._managed
    @Property(bool,notify=updateChanged)
    def updateReady(self):
        return self._managed and bool(self._status) and self._update_request is None and not self._activation_pending and not self._closing and self._update.get("status")=="staged" and self._connected and not self._status.get("active") and not any(j["state"] in ("queued","running") for j in self._jobs)
    @Property("QVariantMap",notify=updateChanged)
    def update(self): return self._update
    @Slot(str,str)
    def configure_update(self,key,token):
        try:
            if key.strip():
                pin_key(self._update_dir,key)
            if token.strip():
                store_token(self._update_dir,token)
            self.notify("Release configuration saved locally")
            self.check_update()
        except Exception as exc:
            self.notify("Release configuration failed: "+type(exc).__name__)
    @Slot()
    def clear_token(self):
        try:
            store_token(self._update_dir,"")
            self.notify("Saved GitHub credential removed")
        except Exception:
            self.notify("Credential removal failed")
    @Slot()
    def apply_update(self):
        if not self.updateReady:
            self.notify("Finish queued and running jobs before applying a verified update")
            return
        self._update_request=uuid.uuid4().hex
        self.process.write(wire({"action":"prepare_update","id":self._update_request}))
        self.updateChanged.emit()
        self.notify("Checking that the workspace is idle…")
    @Slot()
    def maybe_apply(self):
        if self.updateReady and self._auto_apply:
            self.apply_update()
    @Property(bool,notify=updateChanged)
    def autoApply(self): return self._auto_apply
    @Slot(bool)
    def set_auto_apply(self,value):
        try:
            atomic_json(self._update_dir/"preferences.json",{"auto_apply":value})
        except OSError:
            self.notify("Could not save update preference")
            self.updateChanged.emit()
            return
        self._auto_apply=value
        self.updateChanged.emit()
        self.maybe_apply()
    def update_error(self):
        self._update={"status":"error","message":"Update worker unavailable"}
        self.updateChanged.emit()
        self.changed.emit()
    @Slot()
    def check_update(self):
        if self._closing or self._activation_pending or self.update_proc.state()!=QProcess.ProcessState.NotRunning:
            return
        self._update={"status":"checking","message":"Checking trusted release channel…"}
        self.updateChanged.emit()
        self.changed.emit()
        env=QProcessEnvironment.systemEnvironment()
        env.insert("PYTHONPATH",str(Path(__file__).resolve().parent.parent))
        self.update_proc.setProcessEnvironment(env)
        self.update_proc.setArguments(["-m","studio.updater","--directory",str(self._update_dir)])
        self.update_proc.start()
    def update_finished(self,*args):
        raw=bytes(self.update_proc.readAllStandardOutput())
        self.update_proc.readAllStandardError()
        try:
            self._update=json.loads(raw)
        except (ValueError,TypeError):
            self._update={"status":"error","message":"Update response unavailable"}
        self.updateChanged.emit()
        self.changed.emit()
        self.maybe_apply()
    @Property("QVariantMap",notify=snapshotChanged)
    def snapshot(self): return self._state
    @Property("QVariantMap",notify=runtimeChanged)
    def runtime(self): return self._status
    @Property("QVariantList",notify=jobsChanged)
    def jobs(self): return self._jobs
    @Property(bool,notify=connectedChanged)
    def connected(self): return self._connected
    @Property(str,notify=noticeChanged)
    def notice(self): return self._notice
    @Property(str,constant=True)
    def workspacePath(self): return str(self.workspace)
    @Property(str,constant=True)
    def version(self): return VERSION

    def notify(self,message):
        self._notice=message
        self.noticeChanged.emit()
    def error(self,*args):
        self.notify("Runtime connection failed. Reopen Studio and inspect local workspace.")
        self._connected=False
        self.connectedChanged.emit()
        self.changed.emit()
    def drain(self):
        # Retain only bounded, local diagnostic tail; never display environment secrets.
        self.process.readAllStandardError()
    def finished(self,*args):
        self._connected=False
        self.connectedChanged.emit()
        self.changed.emit()
        if self._closing:
            if self._apply and args and args[0]==0:
                QGuiApplication.exit(42)
            else:
                self.closed.emit()
        else:
            self.notify("Runtime disconnected. Reopen Studio; interrupted work requires review.")
    def read(self):
        self._buf+=bytes(self.process.readAllStandardOutput())
        while b"\n" in self._buf:
            raw,self._buf=self._buf.split(b"\n",1)
            try:
                msg=decode(raw)
            except (ValueError,TypeError):
                self.notify("Invalid runtime message")
                continue
            kind=msg.get("type")
            if kind=="ready":
                self._connected=True
                self.connectedChanged.emit()
                self.notify(self._launch_message or "Runtime online · local research only")
            elif kind=="status":
                rows=msg.pop("jobs",[])
                if rows!=self._jobs:
                    self._jobs=rows
                    self.jobsChanged.emit()
                if msg!=self._status:
                    self._status=msg
                    self.runtimeChanged.emit()
            elif kind=="snapshot":
                self._state=msg["data"]
                self.snapshotChanged.emit()
            elif kind=="update_ready" and msg.get("id")==self._update_request:
                self._apply=True
                self._closing=True
                self.update_timer.stop()
                self.notify("Installing verified update after runtime shutdown…")
            elif kind=="update_busy" and msg.get("id")==self._update_request:
                self._update_request=None
                self._status={}
                self.runtimeChanged.emit()
                self.notify("Update deferred until queued and running jobs finish")
            elif kind=="ack":
                self.notify("Job accepted: "+msg["job"][:8])
            elif kind in ("error","monitor_error"):
                if kind=="monitor_error":
                    self._state={**self._state,"monitor_stale":True}
                    self.snapshotChanged.emit()
                self.notify(msg.get("message","Runtime error"))
            self.changed.emit()
            self.updateChanged.emit()
            self.maybe_apply()
        if len(self._buf)>MAX_MESSAGE:
            self._buf=b""
            self.notify("Oversized runtime message")

    def send(self,action,**kw):
        if not self._connected or self._closing or self._activation_pending or self._update_request is not None:
            self.notify("Runtime is not accepting commands")
            return
        self.process.write(wire({"action":action,"id":uuid.uuid4().hex,**kw}))
    @Slot(str,str)
    def submit(self,kind,raw):
        try:
            self.send("submit",kind=kind,args=json.loads(raw))
        except (ValueError,TypeError) as exc:
            self.notify(str(exc))
    @Slot(str)
    def cancel(self,job):
        self.send("cancel",job=job)
    @Slot(str)
    def copy_text(self,text):
        QGuiApplication.clipboard().setText(text)
        self.notify("Copied to clipboard")

    @Slot()
    def open_workspace(self):
        if not self.workspace.is_dir() or not QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.workspace))):
            self.notify("Workspace folder is not available")

    @Slot(str)
    def open_job(self,job):
        if not re.fullmatch(r"[a-f0-9]{32}",job):
            self.notify("Invalid job ID")
            return
        path=(self.workspace/"jobs"/job).resolve()
        if not path.is_relative_to(self.workspace) or not path.is_dir():
            self.notify("Job folder is not available")
            return
        if not QDesktopServices.openUrl(QUrl.fromLocalFile(str(path))):
            self.notify("Could not open job folder")

    @Slot()
    def shutdown(self):
        if self._closing or self._update_request is not None:
            return
        if self._status.get("active"):
            self.notify("A native job is running. Finish it before closing Studio.")
            return
        if self.process.state()==QProcess.ProcessState.NotRunning:
            self.closed.emit()
            return
        self._closing=True
        self.update_timer.stop()
        # EOF is a durable request to stop admitting jobs, even if a job starts
        # between the last status and shutdown. Supervisor drains active work.
        self.process.closeWriteChannel()
        self.notify("Closing runtime safely…")


def main():
    p=argparse.ArgumentParser()
    default=Path(os.environ.get("LOCALAPPDATA",str(Path.home()/".local/share")))/"Foresight Studio"/"workspace"
    p.add_argument("--workspace",default=str(default))
    p.add_argument("--smoke",action="store_true")
    p.add_argument("--smoke-screenshots",type=Path)
    p.add_argument("--launch-health",type=Path)
    args=p.parse_args()
    app=QGuiApplication([sys.argv[0]])
    app.setApplicationName("Foresight Studio")
    controller=Controller(args.workspace)
    controller._activation_pending=bool(args.launch_health)
    if args.launch_health:
        health_timer=QTimer(controller)
        health_timer.setInterval(200)
        marked=False
        def handshake():
            nonlocal marked
            if not marked and controller.connected and controller.snapshot:
                atomic_json(args.launch_health,{"version":VERSION,"ready":True})
                marked=True
            if marked and args.launch_health.with_suffix(".ack").is_file():
                controller._activation_pending=False
                controller.updateChanged.emit()
                health_timer.stop()
                controller.check_update()
        health_timer.timeout.connect(handshake)
        health_timer.start()
    qml_errors=[]
    if args.smoke:
        def log_qt(mode,context,message):
            if re.search(r"ReferenceError|TypeError|Unable to assign|Cannot assign|Binding loop|Cannot override|is not a type",message):
                qml_errors.append(message)
            print(message,file=sys.stderr)
        qInstallMessageHandler(log_qt)
    engine=QQmlApplicationEngine()
    engine.rootContext().setContextProperty("studio",controller)
    engine.load(QUrl.fromLocalFile(str(Path(__file__).parent/"ui"/"Main.qml")))
    if not engine.rootObjects():
        controller.process.closeWriteChannel()
        controller.process.waitForFinished(5000)
        return 1
    if args.smoke:
        from PySide6.QtCore import QTimer
        timeout=QTimer()
        timeout.setSingleShot(True)
        window=engine.rootObjects()[0]
        visiting=False
        pages=["overviewPage","predictionPage","trainingPage","dataPage","researchPage","operationsPage","updatesPage"]
        def visit(index):
            if index==len(pages)*2:
                if qml_errors:
                    print("QML binding failures:",qml_errors,file=sys.stderr)
                    app.exit(4)
                    return
                controller.shutdown()
                return
            compact=index>=len(pages)
            page_index=index%len(pages)
            if index==len(pages):
                window.setWidth(960)
                window.setHeight(660)
            window.setProperty("page",page_index)
            def assert_page():
                stack=window.findChild(QObject,"pageStack")
                page=window.findChild(QObject,pages[page_index])
                if stack is None or page is None or stack.property("currentIndex")!=page_index or not page.property("visible"):
                    print("Desktop navigation smoke failed:",pages[page_index],file=sys.stderr)
                    app.exit(3)
                    return
                if args.smoke_screenshots:
                    args.smoke_screenshots.mkdir(parents=True,exist_ok=True)
                    # Some Qt builds expose a generic QWindow wrapper; visual
                    # capture is diagnostic, not a substitute for navigation tests.
                    try:
                        from shiboken6 import getCppPointer,wrapInstance
                        quick=window if isinstance(window,QQuickWindow) else wrapInstance(getCppPointer(window)[0],QQuickWindow)
                        image=quick.grabWindow()
                        if not image.isNull():
                            image.save(str(args.smoke_screenshots/((("compact-" if compact else "wide-")+pages[page_index])+".png")))
                    except (AttributeError,RuntimeError,TypeError) as exc:
                        print("Screenshot unavailable:",type(exc).__name__,file=sys.stderr)
                QTimer.singleShot(20,lambda:visit(index+1))
            QTimer.singleShot(120,assert_page)
        def check():
            nonlocal visiting
            if controller.connected and controller.snapshot and not visiting:
                visiting=True
                visit(0)
        controller.changed.connect(check)
        controller.closed.connect(app.quit)
        timeout.timeout.connect(lambda:app.exit(2))
        timeout.start(45000)
    result=app.exec()
    if controller.process.state()!=QProcess.ProcessState.NotRunning:
        controller.process.closeWriteChannel()
        controller.process.waitForFinished(5000)
    if controller.update_proc.state()!=QProcess.ProcessState.NotRunning:
        controller.update_proc.kill()
        controller.update_proc.waitForFinished(3000)
    del engine
    return result


if __name__=="__main__":
    raise SystemExit(main())
