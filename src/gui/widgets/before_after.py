from __future__ import annotations
from PySide6 import QtWidgets as QtW, QtCore, QtGui


class BeforeAfterDialog(QtW.QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Before ⟷ After")
        self.resize(1200, 700)
        self.left = None
        self.right = None
        self.L = QtW.QLabel(alignment=QtCore.Qt.AlignmentFlag.AlignCenter)
        self.R = QtW.QLabel(alignment=QtCore.Qt.AlignmentFlag.AlignCenter)
        g = QtW.QGridLayout(self)
        g.addWidget(QtW.QLabel("Before"), 0, 0)	
        g.addWidget(QtW.QLabel("After"), 0, 1)
        g.addWidget(self.L, 1, 0)
        g.addWidget(self.R, 1, 1)

    def set_images(self, left: QtGui.QImage, right: QtGui.QImage):
        self.left, self.right = left, right
        self._rescale()

    def resizeEvent(self, e: QtGui.QResizeEvent):
        super().resizeEvent(e)
        self._rescale()

    def _rescale(self):
        if self.left is None or self.right is None:
            return

        def sc(img, tgt):
            return QtGui.QPixmap.fromImage(img).scaled(
                tgt.size(),
                QtCore.Qt.AspectRatioMode.KeepAspectRatio,
                QtCore.Qt.TransformationMode.SmoothTransformation,
            )

        self.L.setPixmap(sc(self.left, self.L))
        self.R.setPixmap(sc(self.right, self.R))
