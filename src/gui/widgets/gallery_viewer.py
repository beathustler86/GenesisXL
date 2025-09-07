from __future__ import annotations
from PySide6 import QtWidgets as QtW, QtCore, QtGui


class GalleryViewer(QtW.QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Gallery Viewer")
        self.resize(900, 700)
        self.items = []
        self.idx = -1
        self._q = None
        self.lbl = QtW.QLabel(alignment=QtCore.Qt.AlignmentFlag.AlignCenter)
        # Meta panel under image
        self.meta_lbl = QtW.QLabel("")
        self.meta_lbl.setAlignment(QtCore.Qt.AlignmentFlag.AlignHCenter)
        self.meta_lbl.setStyleSheet("color:#cfd8dc;")
        nav = QtW.QHBoxLayout()
        p = QtW.QPushButton("◀ Prev")
        n = QtW.QPushButton("Next ▶")
        c = QtW.QPushButton("Close ✕")
        # Favourite star toggle
        self.btn_star = QtW.QToolButton()
        self.btn_star.setText("☆")
        self.btn_star.setToolTip("Add to favourites")
        self.btn_star.setAutoRaise(True)
        self.btn_star.setCheckable(True)
        self.btn_star.clicked.connect(self._toggle_star)  # type: ignore
        for b in (p, n, self.btn_star, c):
            nav.addWidget(b)
        lay = QtW.QVBoxLayout(self)
        lay.addWidget(self.lbl, 1)
        lay.addWidget(self.meta_lbl)
        lay.addLayout(nav)
        p.clicked.connect(self.prev)  # type: ignore
        n.clicked.connect(self.next)  # type: ignore
        c.clicked.connect(self.close)  # type: ignore

    def set_items(self, items, index: int):
        self.items = items
        self.idx = max(0, min(index, len(items) - 1))
        self._update()

    def prev(self):
        if not self.items:
            return
        self.idx = (self.idx - 1) % len(self.items)
        self._update()

    def next(self):
        if not self.items:
            return
        self.idx = (self.idx + 1) % len(self.items)
        self._update()

    def resizeEvent(self, e: QtGui.QResizeEvent):
        super().resizeEvent(e)
        self._rescale()

    def _update(self):
        if not self.items:
            self.lbl.setText("No image")
            return
        cur = self.items[self.idx]
        self._q = cur.get("qimg")
        self._rescale()
        self.setWindowTitle(f"Gallery Viewer ({self.idx + 1}/{len(self.items)})")
        # Update meta text
        meta = cur.get("meta") or {}
        try:
            w = meta.get("width"); h = meta.get("height"); steps = meta.get("steps"); cfg = meta.get("cfg"); sampler = meta.get("sampler"); seed = meta.get("seed")
            parts = []
            if w and h: parts.append(f"{w}x{h}")
            if steps: parts.append(f"steps {steps}")
            if cfg is not None: parts.append(f"cfg {cfg}")
            if sampler: parts.append(str(sampler))
            if seed: parts.append(f"seed {seed}")
            self.meta_lbl.setText("  •  ".join(parts))
        except Exception:
            self.meta_lbl.setText("")
        # Update star button state if service exists
        self._sync_star_button()

    def _rescale(self):
        if self._q is None:
            return
        pix = QtGui.QPixmap.fromImage(self._q).scaled(
            self.lbl.size(),
            QtCore.Qt.AspectRatioMode.KeepAspectRatio,
            QtCore.Qt.TransformationMode.SmoothTransformation,
        )
        self.lbl.setPixmap(pix)

    def _sync_star_button(self):
        try:
            win = self.parent() if isinstance(self.parent(), QtW.QMainWindow) else None
            item = self.items[self.idx]
            if not win or not item:
                return
            pil = item.get("pil")
            is_fav = False
            for it in getattr(win, "gallery", {}).favs:
                if it.get("pil") is pil:
                    is_fav = True; break
            self.btn_star.setText("★" if is_fav else "☆")
            self.btn_star.setChecked(is_fav)
        except Exception:
            pass

    def _toggle_star(self):
        try:
            win = self.parent() if isinstance(self.parent(), QtW.QMainWindow) else None
            if not win:
                return
            current = self.items[self.idx]
            # Create a gallery item dict to pass to add_fav
            item = {"pil": current.get("pil"), "qimg": current.get("qimg")}
            fav = win.gallery.add_fav(item, save_copy=True)  # type: ignore
            self._sync_star_button()
            # Also reflect overlay star if available
            ov = getattr(win, "_ui", {}).get("preview_star_btn")
            if ov:
                ov.setText("★"); ov.setChecked(True)
        except Exception:
            pass
