from __future__ import annotations
from pathlib import Path
from typing import List, Dict, Any, Optional
from PySide6 import QtGui
import json

from .utils import unique_path, ts


class GalleryService:
    def __init__(self, root: Path):
        self.root = root
        self.root.mkdir(parents=True, exist_ok=True)
        self.items: List[Dict[str, Any]] = []
        self.favs: List[Dict[str, Any]] = []
        self._index_path = self.root / "index.json"
        self._load_index()

    def add_pil(self, pil_img, saved_path: Optional[Path] = None, meta: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        q = self.pil_to_qimage(pil_img)
        it: Dict[str, Any] = {"pil": pil_img, "qimg": q}
        if saved_path is not None:
            it["path"] = Path(saved_path)
        if isinstance(meta, dict):
            it["meta"] = dict(meta)
        self.items.append(it)
        self._save_index()
        return it

    def save_to_gallery(
        self, pil_img, subdir: Optional[str] = None, prefix: str = "img_", ext: str = ".png"
    ) -> Path:
        folder = self.root if not subdir else (self.root / subdir)
        folder.mkdir(parents=True, exist_ok=True)
        name = f"{prefix}{ts()}{ext}"
        path = unique_path(folder / name)
        try:
            if ext.lower() in (".jpg", ".jpeg"):
                pil_img.convert("RGB").save(str(path), quality=95)
            else:
                pil_img.save(str(path))
        except Exception:
            # fallback PNG if ext unsupported
            fallback = unique_path(folder / f"{prefix}{ts()}.png")
            pil_img.save(str(fallback))
            path = fallback
        return path

    def add_fav(self, item: Dict[str, Any], save_copy: bool = True) -> Dict[str, Any]:
        if item in self.favs:
            return item
        fav_entry = dict(item)
        if save_copy:
            p = self.save_to_gallery(item["pil"], subdir="favourites", prefix="fav_")
            fav_entry["fav_path"] = p
        fav_entry["is_fav"] = True
        self.favs.append(fav_entry)
        self._save_index()
        return fav_entry

    @staticmethod
    def pil_to_qimage(pil):
        if pil.mode not in ("RGB", "RGBA"):
            pil = pil.convert("RGBA")
        data = pil.tobytes("raw", pil.mode)
        fmt = (
            QtGui.QImage.Format.Format_RGBA8888
            if pil.mode == "RGBA"
            else QtGui.QImage.Format.Format_RGB888
        )
        return QtGui.QImage(data, pil.width, pil.height, fmt).copy()

    # --- Persistence helpers ---
    def _load_index(self) -> None:
        try:
            if not self._index_path.exists():
                return
            data = json.loads(self._index_path.read_text(encoding="utf-8"))
            self.items.clear(); self.favs.clear()
            # Rehydrate items
            for rec in data.get("items", []):
                p = Path(rec.get("path")) if rec.get("path") else None
                if p and p.exists():
                    from PIL import Image
                    with Image.open(str(p)) as im:
                        im = im.convert("RGB")
                        self.add_pil(im, saved_path=p, meta=rec.get("meta") or {})
            # Rehydrate favourites (preserve order)
            for rec in data.get("favs", []):
                p = Path(rec.get("fav_path")) if rec.get("fav_path") else None
                if p and p.exists():
                    from PIL import Image
                    with Image.open(str(p)) as im:
                        im = im.convert("RGB")
                        base = {"pil": im, "qimg": self.pil_to_qimage(im), "fav_path": p, "is_fav": True, "meta": rec.get("meta") or {}}
                        self.favs.append(base)
        except Exception:
            pass

    def _save_index(self) -> None:
        try:
            def _safe_p(rec: Dict[str, Any], key: str) -> Optional[str]:
                p = rec.get(key)
                return str(p) if isinstance(p, (str, Path)) else None
            def _meta_of(rec: Dict[str, Any]) -> Dict[str, Any]:
                m = rec.get("meta")
                return dict(m) if isinstance(m, dict) else {}
            data = {
                "items": [{"path": _safe_p(it, "path"), "meta": _meta_of(it)} for it in self.items if it.get("path")],
                "favs": [{"fav_path": _safe_p(f, "fav_path"), "meta": _meta_of(f)} for f in self.favs if f.get("fav_path")],
            }
            self._index_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
        except Exception:
            pass
