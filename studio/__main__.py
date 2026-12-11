"""Qt Quick desktop shell. No AI imports or blocking model work in GUI."""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import sys
import uuid

from PySide6.QtCore import QObject, Property, Signal, Slot, QProcess, QProcessEnvironment, QUrl, QTimer
from PySide6.QtGui import QGuiApplication
from PySide6.QtQml import QQmlApplicationEngine

from . import VERSION
from .contracts import wire,decode,MAX_MESSAGE,interpreter


class Controller(QObject):
    changed=Signal()
    noticeChanged=Signal()
    closed=Signal()
    def __init__(self,workspace):
        super().__init__()
        self.workspace=Path(workspace).resolve()
        self._state={}
        self._status={}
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

    @Property("QVariantMap",notify=changed)
    def update(self): return self._update
    def update_error(self):
        self._update={"status":"error","message":"Update worker unavailable"}
        self.changed.emit()
    @Slot()
    def check_update(self):
        if self._closing or self.update_proc.state()!=QProcess.ProcessState.NotRunning:
            return
        self._update={"status":"checking","message":"Checking trusted release channel…"}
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
        self.changed.emit()
    @Property("QVariantMap",notify=changed)
    def snapshot(self): return self._state
    @Property("QVariantMap",notify=changed)
    def runtime(self): return self._status
    @Property(bool,notify=changed)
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
        self.changed.emit()
    def drain(self):
        # Retain only bounded, local diagnostic tail; never display environment secrets.
        self.process.readAllStandardError()
    def finished(self,*args):
        self._connected=False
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
                self.notify("Runtime online · local research only")
            elif kind=="status":
                self._status=msg
            elif kind=="snapshot":
                self._state=msg["data"]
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
    args=p.parse_args()
    app=QGuiApplication([sys.argv[0]])
    app.setApplicationName("Foresight Studio")
    controller=Controller(args.workspace)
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
        def check():
            if controller.connected and controller.snapshot:
                controller.shutdown()
        controller.changed.connect(check)
        controller.closed.connect(app.quit)
        timeout.timeout.connect(lambda:app.exit(2))
        timeout.start(45000)
    return app.exec()


if __name__=="__main__":
    raise SystemExit(main())
