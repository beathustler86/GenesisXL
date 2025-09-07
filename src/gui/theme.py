from __future__ import annotations
from PySide6 import QtWidgets as QtW, QtGui, QtCore


class ThemeService:
    @staticmethod
    def apply(dark: bool = True) -> None:
        app = QtW.QApplication.instance()
        if app is None:
            return
        try:
            app.setStyle("Fusion")
        except Exception:
            pass
        if dark:
            p = QtGui.QPalette()
            base = QtGui.QColor(35, 35, 38)
            panel = QtGui.QColor(45, 45, 48)
            text = QtGui.QColor(220, 220, 220)
            disabled = QtGui.QColor(140, 140, 140)
            highlight = QtGui.QColor(80, 80, 80)

            p.setColor(QtGui.QPalette.ColorRole.Window, panel)
            p.setColor(QtGui.QPalette.ColorRole.WindowText, text)
            p.setColor(QtGui.QPalette.ColorRole.Base, base)
            p.setColor(QtGui.QPalette.ColorRole.AlternateBase, panel)
            p.setColor(QtGui.QPalette.ColorRole.ToolTipBase, panel)
            p.setColor(QtGui.QPalette.ColorRole.ToolTipText, text)
            p.setColor(QtGui.QPalette.ColorRole.Text, text)
            p.setColor(QtGui.QPalette.ColorRole.Button, panel)
            p.setColor(QtGui.QPalette.ColorRole.ButtonText, text)
            p.setColor(QtGui.QPalette.ColorRole.BrightText, QtCore.Qt.GlobalColor.red)
            p.setColor(QtGui.QPalette.ColorRole.Highlight, highlight)
            p.setColor(QtGui.QPalette.ColorRole.HighlightedText, text)

            # Disabled variants
            p.setColor(QtGui.QPalette.ColorGroup.Disabled, QtGui.QPalette.ColorRole.ButtonText, disabled)
            p.setColor(QtGui.QPalette.ColorGroup.Disabled, QtGui.QPalette.ColorRole.Text, disabled)
            p.setColor(QtGui.QPalette.ColorGroup.Disabled, QtGui.QPalette.ColorRole.WindowText, disabled)
            p.setColor(QtGui.QPalette.ColorGroup.Disabled, QtGui.QPalette.ColorRole.HighlightedText, disabled)
            p.setColor(QtGui.QPalette.ColorGroup.Disabled, QtGui.QPalette.ColorRole.Highlight, QtGui.QColor(70, 70, 70))

            app.setPalette(p)
            app.setStyleSheet("")
        else:
            try:
                app.setPalette(app.style().standardPalette())
            except Exception:
                pass
            app.setStyleSheet("")
