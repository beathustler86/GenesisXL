from __future__ import annotations
from typing import Optional
from PySide6 import QtGui


def make(owner, text: str, slot, shortcut: Optional[str] = None, tip: Optional[str] = None):
    a = QtGui.QAction(text, owner)
    if shortcut:
        a.setShortcut(QtGui.QKeySequence(shortcut))
    if tip:
        a.setToolTip(tip)
    a.triggered.connect(slot)  # type: ignore
    return a
