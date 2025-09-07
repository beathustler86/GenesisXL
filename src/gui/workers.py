from __future__ import annotations
from PySide6 import QtCore


class TaskSignals(QtCore.QObject):
    progress = QtCore.Signal(str)
    result = QtCore.Signal(object)
    error = QtCore.Signal(Exception)


class Task(QtCore.QRunnable):
    def __init__(self, fn, *args, **kw):
        super().__init__()
        self.fn = fn
        self.args = args
        self.kw = kw
        self.s = TaskSignals()

    @QtCore.Slot()
    def run(self):
        try:
            def progress_cb(m: str):
                try:
                    self.s.progress.emit(m)
                except Exception:
                    pass
            r = self.fn(*self.args, progress_cb=progress_cb, **self.kw)
            self.s.result.emit(r)
        except Exception as e:
            try:
                self.s.error.emit(e)
            except Exception:
                pass
