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

from . import VERSION
from .contracts import wire,decode,MAX_MESSAGE,interpreter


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
        self._connected=False
        self._closing=False
        self._buf=b""
        self._update={"status":"unconfigured","message":"Checking release channel configuration"}
        self._update_dir=self.workspace.parent/"updates"
        self.update_proc=QProcess(self)
        self.update_proc.setProgram(interpreter())
        self.update_proc.finished.connect(self.update_finished)
        self.update_proc.errorOccurred.connect(lambda *args:self.update_error())
        self.update_timer=QTimer(self)
        self.update_timer.setInterval(60*60*1000)
        self.update_timer.timeout.connect(self.check_update)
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

    @Property("QVariantMap",notify=updateChanged)
    def update(self): return self._update
    def update_error(self):
        self._update={"status":"error","message":"Update worker unavailable"}
        self.updateChanged.emit()
        self.changed.emit()
    @Slot()
    def check_update(self):
        if self._closing or self.update_proc.state()!=QProcess.ProcessState.NotRunning:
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
                self.notify("Runtime online · local research only")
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
            elif kind=="ack":
                self.notify("Job accepted: "+msg["job"][:8])
            elif kind in ("error","monitor_error"):
                self.notify(msg.get("message","Runtime error"))
            self.changed.emit()
        if len(self._buf)>MAX_MESSAGE:
            self._buf=b""
            self.notify("Oversized runtime message")

    def send(self,action,**kw):
        if not self._connected:
            self.notify("Runtime is not connected")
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
        if self._closing:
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
    args=p.parse_args()
    app=QGuiApplication([sys.argv[0]])
    app.setApplicationName("Foresight Studio")
    controller=Controller(args.workspace)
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
                    image=window.grabWindow()
                    if not image.isNull():
                        image.save(str(args.smoke_screenshots/((("compact-" if compact else "wide-")+pages[page_index])+".png")))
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
    return app.exec()


if __name__=="__main__":
    raise SystemExit(main())
