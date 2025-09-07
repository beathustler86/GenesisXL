from __future__ import annotations
from typing import Optional, Any, List, Set
import os, sys, threading, contextlib
from pathlib import Path
import time
import datetime

try:
    from PySide6 import QtWidgets as QtW, QtCore, QtGui
except ImportError:  # pragma: no cover
    from PyQt5 import QtWidgets as QtW, QtCore, QtGui  # type: ignore

from .ui_setup import apply_ui, Services
from src.modules.utils.telemetry import log_event, log_exception, init_telemetry
from src.modules import generation as gen_mod
try:
    from src.modules.config_store import load_gui_config, save_gui_config
except Exception:
    load_gui_config = lambda: {}
    def save_gui_config(cfg): pass

# --- New modular imports ---
from .state import AppState
from .workers import Task
from .gallery_service import GalleryService
from .widgets.gallery_viewer import GalleryViewer
from .widgets.before_after import BeforeAfterDialog
from src.modules.widgets.inpaint_editor import InpaintEditorWidget
from .theme import ThemeService
from .utils import unique_path, ts
from src.modules.refiner_module import ensure_loaded_async as refiner_ensure_loaded_async  # preload refiner

print("Loaded generation.py from:", gen_mod.__file__)
print("Generation ready sentinel:", getattr(gen_mod, "GENERATION_MODULE_READY", False))


class MainWindow(QtW.QMainWindow):
    def __init__(self, services: Optional[Services] = None, parent: Optional[QtW.QWidget] = None):
        super().__init__(parent)
        init_telemetry()
        self.services = services or Services()
        self.setWindowTitle("SDXL Cockpit")
        apply_ui(self, self.services)

        # --- Central app state and services ---
        self.state = AppState()
        self._cfg = load_gui_config()
        self.cfg = self._cfg  # alias to keep old code working
        self.gallery = GalleryService(Path(self._cfg.get("gallery_dir") or Path.cwd() / "gallery"))
        self.viewer: Optional[GalleryViewer] = None
        self.before_after: Optional[BeforeAfterDialog] = None
        self.pool = QtCore.QThreadPool.globalInstance()

        # State (legacy fields kept for compatibility during refactor)
        self._dark_mode = bool(self._cfg.get("dark_mode", True))
        self._busy = False
        self._cancel_event: Optional[threading.Event] = None
        self._workers: Set[QtCore.QRunnable] = set()
        self._current_model_kind = "image"
        self._model_ready: bool = False  # gate Generate until model fully loaded
        self._refine_cancelled: bool = False
        self._refine_timed_out: bool = False
        self._refine_worker_task: Optional[Task] = None  # task-based refine handle

        # Capture BEFORE/AFTER for refiner popup
        self._refine_before_pil = None
        self._refine_before_qimg: Optional[QtGui.QImage] = None

        self._last_batch_pil: List[Any] = []
        self._last_image_pil = None
        self._last_image_qt: Optional[QtGui.QImage] = None
        self._last_video_frames_qt: List[QtGui.QImage] = []
        self._last_video_frames_pil: List[Any] = []
        self._video_timer: Optional[QtCore.QTimer] = None
        self._video_frame_index = 0

        self._output_dir = Path("outputs/images"); self._output_dir.mkdir(parents=True, exist_ok=True)
        self._last_saved_path: Optional[Path] = None

        # Config flags
        remember_flag = bool(self._cfg.get("remember_output_dir", True))
        cache_flag = bool(self._cfg.get("use_pipeline_disk_cache", True))
        if "remember_save_chk" in self._ui: self._ui["remember_save_chk"].setChecked(remember_flag)
        if "pipeline_cache_chk" in self._ui: self._ui["pipeline_cache_chk"].setChecked(cache_flag)

        # Restore last-used UI values
        self._apply_cfg_to_ui()

        # Apply saved theme preference once
        try:
            ThemeService.apply(bool(self._cfg.get("dark_mode", True)))
        except Exception as e:
            log_exception(e, context="apply_saved_theme")

        if hasattr(gen_mod, "set_disk_cache_enabled") and hasattr(gen_mod, "is_disk_cache_enabled"):
            try:
                if gen_mod.is_disk_cache_enabled() != cache_flag:
                    gen_mod.set_disk_cache_enabled(cache_flag)
            except Exception as e:
                log_exception(e, context="disk_cache_toggle_init")
        else:
            print("[Diagnostics] generation.set_disk_cache_enabled missing (partial import?).", flush=True)
            log_event({"event": "generation_partial_import", "missing": "set_disk_cache_enabled"})

        if remember_flag:
            cfg_dir = self._cfg.get("last_output_dir")
            if cfg_dir:
                with contextlib.suppress(Exception):
                    self._output_dir = Path(cfg_dir); self._output_dir.mkdir(parents=True, exist_ok=True)

        last_model = self._cfg.get("last_model_path")
        if last_model: os.environ["MODEL_ID_OR_PATH"] = last_model

        # Restore window geometry/state
        with contextlib.suppress(Exception):
            geo = self._cfg.get("window_geometry")
            state = self._cfg.get("window_state")
            if isinstance(geo, list): self.restoreGeometry(bytes(geo))
            if isinstance(state, list): self.restoreState(bytes(state))

        # Gallery storage
        self._gallery_items: List[dict] = []
        self._favorites_items: List[dict] = []
        self._gallery_dir = Path(
            self._cfg.get("gallery_dir")
            or os.environ.get("GALLERY_DIR")
            or str(Path.cwd() / "gallery")
        )
        self._gallery_dir.mkdir(parents=True, exist_ok=True)
        auto_g = bool(self._cfg.get("auto_save_to_gallery", True))
        if "auto_gallery_chk" in self._ui: self._ui["auto_gallery_chk"].setChecked(auto_g)
        self._gallery_viewer: Optional[GalleryViewer] = None

        # Populate models
        # Ensure fallback exists if method missing (older builds)
        self._update_model_kind_enable = getattr(self, "_update_model_kind_enable", lambda: None)
        self._populate_model_combo()
        self._set_buttons_idle()
        # Apply default button styles (ensure after initial idle state)
        self._apply_default_button_styles()
        log_event({"event": "ui_init"})

        # Do not preload the refiner at startup; load it after the user loads a model.

        # Init CUDA/XFormers badges hidden/visible
        try:
            import importlib
            torch = importlib.import_module("torch")
            has_cuda = bool(getattr(torch.cuda, "is_available", lambda: False)())
        except Exception:
            has_cuda = False
        try:
            from src.modules import generation as _gm
            has_xf = bool(getattr(_gm, "_XFORMERS_AVAILABLE", False))
        except Exception:
            has_xf = False
        if "badge_cuda" in self._ui:
            self._ui["badge_cuda"].setVisible(has_cuda)
        if "badge_xformers" in self._ui:
            self._ui["badge_xformers"].setVisible(has_xf)

        # Re-evaluate once the window has fully shown (some styles can hide widgets before show)
        def _refresh_badges():
            try:
                import importlib
                torch = importlib.import_module("torch")
                has_cuda2 = bool(getattr(torch.cuda, "is_available", lambda: False)())
            except Exception:
                has_cuda2 = False
            try:
                from src.modules import generation as _gm
                has_xf2 = bool(getattr(_gm, "_XFORMERS_AVAILABLE", False))
            except Exception:
                has_xf2 = False
            try:
                if "badge_cuda" in self._ui: self._ui["badge_cuda"].setVisible(has_cuda2)
                if "badge_xformers" in self._ui: self._ui["badge_xformers"].setVisible(has_xf2)
            except Exception:
                pass
        QtCore.QTimer.singleShot(0, _refresh_badges)

        # Prompt styling callbacks
        if "prompt_edit" in self._ui:
            self._ui["prompt_edit"].textChanged.connect(self._update_generate_action_style)  # type: ignore
        if "negative_edit" in self._ui:
            self._ui["negative_edit"].textChanged.connect(self._update_generate_action_style)  # type: ignore
        QtCore.QTimer.singleShot(0, self._update_generate_action_style)
        QtCore.QTimer.singleShot(250, self._initial_gallery_scan)

        # VRAM telemetry timer (non-blocking tick; paused during heavy jobs)
        self._vram_timer = QtCore.QTimer(self)
        self._vram_timer.timeout.connect(self._vram_telemetry_tick)  # type: ignore
        self._vram_timer.start(20000)
        self._last_vram_tuple = None

        # Populate upscaler models
        self._populate_upscaler_combo()
        self._ui["upscaler_combo"].currentIndexChanged.connect(self._update_upscale_enable)
        self._update_upscale_enable()

        # Initialize Anatomy Guard from checkbox default
        chk = self._ui.get("anatomy_guard_chk")
        if chk:
            os.environ["ANATOMY_GUARD"] = "1" if chk.isChecked() else "0"

        # Wire persistence handlers and optional VRAM auto-show
        self._wire_persistence_handlers()
        os.environ.setdefault("SDXL_REFINER_XFORMERS", "1")
        if bool(self._cfg.get("show_vram_on_start", False)):
            with contextlib.suppress(Exception):
                self.on_show_vram()

        # Wire generate/save actions
        act = self._ui.get("act_generate");      btn = self._ui.get("btn_generate")
        if act: act.triggered.connect(self.on_generate)  # type: ignore
        if btn: btn.clicked.connect(self.on_generate)    # type: ignore

        actv = self._ui.get("act_generate_video"); btnv = self._ui.get("btn_generate_video")
        if actv: actv.triggered.connect(self.on_generate_video)  # type: ignore
        if btnv: btnv.clicked.connect(self.on_generate_video)    # type: ignore

        save = self._ui.get("act_save_image"); save_as = self._ui.get("act_save_image_as")
        btn_save = self._ui.get("btn_save_image"); btn_save_as = self._ui.get("btn_save_image_as")
        # Connect only one source to avoid double-calls
        if save is not None:
            save.triggered.connect(self.on_save_image)        # type: ignore
        elif btn_save is not None:
            btn_save.clicked.connect(self.on_save_image)      # type: ignore
        if save_as is not None:
            save_as.triggered.connect(self.on_save_image_as)  # type: ignore
        elif btn_save_as is not None:
            btn_save_as.clicked.connect(self.on_save_image_as)  # type: ignore

        savev = self._ui.get("act_save_video"); savev_as = self._ui.get("act_save_video_as")
        btn_sv = self._ui.get("btn_save_video"); btn_sv_as = self._ui.get("btn_save_video_as")
        if savev is not None:
            savev.triggered.connect(self.on_save_video)        # type: ignore
        elif btn_sv is not None:
            btn_sv.clicked.connect(self.on_save_video)         # type: ignore
        if savev_as is not None:
            savev_as.triggered.connect(self.on_save_video_as)  # type: ignore
        elif btn_sv_as is not None:
            btn_sv_as.clicked.connect(self.on_save_video_as)   # type: ignore

        # Wire cancel + show VRAM
        actc = self._ui.get("act_cancel"); btnc = self._ui.get("btn_cancel")
        if actc: actc.triggered.connect(self.on_cancel_generate)  # type: ignore
        if btnc: btnc.clicked.connect(self.on_cancel_generate)    # type: ignore

        actvram = self._ui.get("act_show_vram"); btnvram = self._ui.get("btn_show_vram")
        if actvram: actvram.triggered.connect(self.on_show_vram)  # type: ignore
        if btnvram: btnvram.clicked.connect(self.on_show_vram)    # type: ignore

        # Wire pipeline cache toggle (toolbar)
        try:
            cache_chk = self._ui.get("pipeline_cache_chk")
            if cache_chk:
                def _set_cache(b: bool):
                    try:
                        self._cfg["use_pipeline_disk_cache"] = bool(b)
                        if hasattr(gen_mod, "set_disk_cache_enabled"):
                            gen_mod.set_disk_cache_enabled(bool(b))
                        with contextlib.suppress(Exception):
                            save_gui_config(self._cfg)
                    except Exception:
                        pass
                cache_chk.toggled.connect(_set_cache)  # type: ignore
        except Exception:
            pass

        # --- Inpaint editor wiring (stack + fullscreen) ---
        self._ensure_central_stack()
        self._install_inpaint_action()

        # --- Star button (favourites) wiring ---
        self._ensure_star_button()
        # Wire fast refiner toggle if present
        try:
            fast_chk = self._ui.get("fast_refine_chk")
            if fast_chk:
                def _fast_toggled(b: bool):
                    os.environ["FAST_REFINER"] = "1" if b else "0"
                fast_chk.toggled.connect(_fast_toggled)  # type: ignore
        except Exception:
            pass

        # Apply default button styles (grey, disabled)
        self._apply_default_button_styles()

    # -------- Persistence helpers --------
    def _apply_cfg_to_ui(self):
        ui = self._ui
        def set_if(name, val, fn):
            if name in ui:
                fn(ui[name], val)

        set_if("prompt_edit", self._cfg.get("last_prompt",""), lambda w,v: w.setPlainText(v))
        set_if("negative_edit", self._cfg.get("last_negative",""), lambda w,v: w.setPlainText(v))
        set_if("width_spin", int(self._cfg.get("last_width",1280)), lambda w,v: w.setValue(v))
        set_if("height_spin", int(self._cfg.get("last_height",720)), lambda w,v: w.setValue(v))
        set_if("steps_spin", int(self._cfg.get("last_steps",30)), lambda w,v: w.setValue(v))
        set_if("cfg_spin", float(self._cfg.get("last_cfg",7.5)), lambda w,v: w.setValue(v))
        set_if("seed_spin", int(self._cfg.get("last_seed",0)), lambda w,v: w.setValue(v))
        set_if("batch_spin", int(self._cfg.get("last_batch",1)), lambda w,v: w.setValue(v))
        set_if("seed_auto_chk", bool(self._cfg.get("seed_auto_enabled", False)), lambda w,v: w.setChecked(v))
        set_if("anatomy_guard_chk", bool(self._cfg.get("anatomy_guard_enabled", True)), lambda w,v: w.setChecked(v))
        set_if("auto_refine_chk", bool(self._cfg.get("auto_refine_enabled", False)), lambda w,v: w.setChecked(v))

        if "sampler_combo" in ui:
            want = str(self._cfg.get("last_sampler","euler_a"))
            idx = ui["sampler_combo"].findText(want)
            if idx >= 0: ui["sampler_combo"].setCurrentIndex(idx)

        if "precision_dropdown" in ui:
            want = str(self._cfg.get("precision_mode","FP32"))
            idx = ui["precision_dropdown"].findText(want)
            if idx >= 0: ui["precision_dropdown"].setCurrentIndex(idx)

        # Default Turbo decode to FP16 (faster VAE decode for Turbo models)
        if "turbo_decode_dropdown" in ui:
            want = str(self._cfg.get("turbo_decode_mode","FP16"))
            idx = ui["turbo_decode_dropdown"].findText(want)
            if idx >= 0: ui["turbo_decode_dropdown"].setCurrentIndex(idx)
    def _wire_persistence_handlers(self):
        def save():
            with contextlib.suppress(Exception): save_gui_config(self._cfg)

        # Text edits
        if "prompt_edit" in self._ui:
            self._ui["prompt_edit"].textChanged.connect(lambda:
                (self._cfg.__setitem__("last_prompt", self._ui["prompt_edit"].toPlainText()), save()))  # type: ignore
        if "negative_edit" in self._ui:
            self._ui["negative_edit"].textChanged.connect(lambda:
                (self._cfg.__setitem__("last_negative", self._ui["negative_edit"].toPlainText()), save()))  # type: ignore

        # Spin boxes
        def bind_spin(name, key, cast=int):
            if name in self._ui:
                self._ui[name].valueChanged.connect(lambda v:
                    (self._cfg.__setitem__(key, cast(v)), save()))  # type: ignore
        bind_spin("width_spin", "last_width", int)
        bind_spin("height_spin", "last_height", int)
        bind_spin("steps_spin", "last_steps", int)
        bind_spin("seed_spin", "last_seed", int)
        bind_spin("batch_spin", "last_batch", int)
        bind_spin("cfg_spin", "last_cfg", float)

        # Checkboxes
        def bind_chk(name, key):
            if name in self._ui:
                self._ui[name].toggled.connect(lambda b:
                    (self._cfg.__setitem__(key, bool(b)), save()))  # type: ignore
        bind_chk("seed_auto_chk", "seed_auto_enabled")
        bind_chk("anatomy_guard_chk", "anatomy_guard_enabled")
        bind_chk("auto_refine_chk", "auto_refine_enabled")

        # Combos
        if "sampler_combo" in self._ui:
            self._ui["sampler_combo"].currentTextChanged.connect(lambda s:
                (self._cfg.__setitem__("last_sampler", str(s)), save()))  # type: ignore
        if "precision_dropdown" in self._ui:
            self._ui["precision_dropdown"].currentTextChanged.connect(lambda s:
                (self._cfg.__setitem__("precision_mode", str(s)), save()))  # type: ignore
        if "turbo_decode_dropdown" in self._ui:
            self._ui["turbo_decode_dropdown"].currentTextChanged.connect(lambda s:
                (self._cfg.__setitem__("turbo_decode_mode", str(s)), save()))  # type: ignore

    # --- Anatomy Guard handlers (additive) ---
    def on_toggle_anatomy_guard(self, checked: bool):
        os.environ["ANATOMY_GUARD"] = "1" if checked else "0"
        log_event({"event":"anatomy_guard_toggle","enabled":bool(checked)})
        self._status(f"Anatomy Guard {'ON' if checked else 'OFF'}")

    def on_apply_anatomy_guard(self):
        os.environ.update({
            "ANATOMY_GUARD": "1",
            "ANATOMY_GUARD_TURBO_CFG_MAX": "5.5",
            "ANATOMY_GUARD_TURBO_STEPS": "10",
            "ANATOMY_GUARD_SAMPLER": "dpmpp_2m_karras",
            "ANATOMY_GUARD_GUIDANCE_RESCALE": "0.7",
            "ANATOMY_GUARD_POSITIVE_AUG": "1",
        })
        log_event({"event":"anatomy_guard_apply_defaults"})
        self._status("Anatomy Guard defaults applied.")

    # ---------- Model handling ----------
    def _populate_model_combo(self):
        combo = self._ui.get("model_combo")
        if not combo: return
        combo.clear()
        try:
            entries = gen_mod.list_all_models()
        except Exception:
            entries = []
        if os.getenv("REFRESH_MODEL_LIST","0")=="1":
            from importlib import reload
            with contextlib.suppress(Exception):
                reload(gen_mod)
                entries = gen_mod.list_all_models()
        for entry in entries:
            if isinstance(entry, dict) and "label" in entry:
                combo.addItem(entry["label"], entry)
        has_sdxl = any("stable-diffusion-xl-base" in (combo.itemData(i) or {}).get("path","")
                       for i in range(combo.count()))
        if not has_sdxl:
            combo.addItem("HF: SDXL Base (hub)", {
                "label":"HF: SDXL Base (hub)",
                "path":"stabilityai/stable-diffusion-xl-base-1.0",
                "kind":"image"
            });
        current_target = None
        with contextlib.suppress(Exception):
            current_target = gen_mod.current_model_target()

        # Prefer persisted selection first
        selected = False
        if current_target:
            for i in range(combo.count()):
                data = combo.itemData(i)
                if data and data.get("path")==current_target:
                    combo.setCurrentIndex(i); selected = True; break

        # If nothing persisted, default to DreamShaper XL v2 Turbo
        if not selected and not self._cfg.get("last_model_path"):
            dream_key = "dreamshaper-xl-v2-turbo"
            for i in range(combo.count()):
                data = combo.itemData(i) or {}
                path = str(data.get("path", "")).lower()
                if dream_key in path:
                    combo.setCurrentIndex(i)
                    self._current_model_kind = data.get("kind","image")
                    selected = True
                    break

        self._update_model_kind_enable()

    def on_load_model(self):
        if self._busy:
            self._status("Busy... please wait."); return
        combo = self._ui.get("model_combo")
        if not combo:
            self._status("Model combo missing."); return
        data = combo.currentData() or {}
        path = data.get("path"); kind = data.get("kind","image")
        if not path:
            self._status("No model selected."); return
        self._current_model_kind = kind
        self._model_ready = False
        self._update_model_kind_enable()
        self._update_generate_action_style()
        self._status("Scheduling model load...")
        self._busy = True
        self._set_buttons_running()
        # Toolbar cancel becomes active red during model load
        self._style_toolbar_cancel(active=True)
        self.repaint()
        sampler = self._ui.get("sampler_combo").currentText() if "sampler_combo" in self._ui else "euler_a"

        def _run(progress_cb):
            with contextlib.suppress(Exception):
                progress_cb("Releasing pipeline VRAM...")
                gen_mod.release_pipeline(free_ram=False)
            progress_cb("Setting target...")
            gen_mod.set_model_target(path)
            os.environ["MODEL_ID_OR_PATH"] = path
            progress_cb("Loading pipeline (async)...")
            gen_mod.force_load_pipeline(sampler=sampler, device="cuda")
            return True

        t = Task(_run)
        t.s.progress.connect(lambda m: self._status(m))  # type: ignore

        def _done(_: object):
            self._reset_preview()
            log_event({"event":"model_loaded","model":path,"kind":kind})
            label = data.get('label', path)
            self._status(f"Model loaded: {label}")
            self._cfg["last_model_path"] = path
            with contextlib.suppress(Exception): save_gui_config(self._cfg)
            self._model_ready = True
            self._status_highlight(f"{label} READY FOR GENERATION")
            with contextlib.suppress(Exception):
                QtCore.QTimer.singleShot(0, lambda: getattr(gen_mod, "trigger_background_prefetch", lambda: None)())
            self._busy = False
            self._set_buttons_idle()
            self._update_model_kind_enable()
            self._update_generate_action_style()
            self._vram_telemetry_tick()
            # Toolbar cancel back to default grey/disabled
            self._style_toolbar_cancel(active=False)

            # Do not preload refiner automatically; load on first refine use to avoid interfering with generation.

            # Update badges from generation runtime (after model load)
            try:
                import importlib
                torch = importlib.import_module("torch")
                has_cuda = bool(getattr(torch.cuda, "is_available", lambda: False)())
            except Exception:
                has_cuda = False
            try:
                from src.modules import generation as _gm
                has_xf = bool(getattr(_gm, "_XFORMERS_AVAILABLE", False))
            except Exception:
                has_xf = False
            lbl_cuda = self._ui.get("badge_cuda")
            lbl_xf = self._ui.get("badge_xformers")
            if lbl_cuda:
                lbl_cuda.setVisible(has_cuda)
            if lbl_xf:
                lbl_xf.setVisible(has_xf)

        def _err(e: Exception):
            log_exception(e, "async_model_load")
            self._status(f"Load failed: {e}")
            self._model_ready = False
            self._busy = False
            self._set_buttons_idle()
            self._style_toolbar_cancel(active=False)
            try:
                btn_load = self._ui.get("btn_load_model")
                if btn_load:
                    btn_load.setText("LOAD MODEL")
                    btn_load.setStyleSheet("QToolButton { background-color: #2e7d32; color: black; font-weight: bold; }")
            except Exception:
                pass

        t.s.result.connect(_done)   # type: ignore
        t.s.error.connect(_err)     # type: ignore
        self.pool.start(t)
        # Stop flashing while actively loading
        try:
            if getattr(self, "_load_flash_timer", None):
                self._load_flash_timer.stop()
        except Exception:
            pass

    # ---------- Refine ----------
    def on_refine(self):
        if self._current_model_kind == "video":
            self._status("Refine not supported for video."); return
        if self._last_image_pil is None:
            self._status("No image to refine."); return
        if self._busy:
            self._status("Busy... please wait."); return
        if hasattr(self, "_stop_refine_attention"):
            self._stop_refine_attention(disable=False)
        self._refine_before_pil = self._last_image_pil
        self._refine_before_qimg = self._last_image_qt

        self._busy = True
        self._refine_cancelled = False
        self._set_buttons_running()
        # Stop flashing and set refine cancel active red
        self._stop_refine_flash()
        self._set_refine_cancel_active(True)
        self._pause_vram_timer()
        self._start_busy_indicator("Refining")
        log_event({"event": "refine_start"})

        t = Task(self._do_refine)
        self._refine_worker_task = t
        t.s.progress.connect(self._on_busy_progress)               # type: ignore
        t.s.result.connect(self._on_refine_done)      # type: ignore
        t.s.error.connect(self._on_refine_error)      # type: ignore
        self.pool.start(t)

        # Disable Generate while refining and change button label
        try:
            btn_gen = self._ui.get("btn_generate")
            if btn_gen:
                btn_gen.setEnabled(False)
                btn_gen.setStyleSheet(self._BTN_STYLE_GREY)
            btn_ref = self._ui.get("btn_refine")
            if btn_ref:
                btn_ref.setText("REFINING")
                btn_ref.setStyleSheet(self._BTN_STYLE_GREEN)
        except Exception:
            pass

        # Flash refine cancel button slowly red while refining
        try:
            btn_rc = self._ui.get("btn_refine_cancel")
            if btn_rc:
                if getattr(self, "_refine_cancel_flash", None) is None:
                    self._refine_cancel_flash = QtCore.QTimer(self)
                    def _tick():
                        try:
                            cur = btn_rc.styleSheet()
                            btn_rc.setStyleSheet(self._BTN_STYLE_RED if cur != self._BTN_STYLE_RED else self._BTN_STYLE_GREY)
                        except Exception:
                            pass
                    self._refine_cancel_flash.timeout.connect(_tick)  # type: ignore
                self._refine_cancel_flash.start(600)
        except Exception:
            pass

    def _on_refine_timeout(self):
        if getattr(self, "_busy_label", None) == "Refining" and not getattr(self, "_refine_cancelled", False):
            self._refine_timed_out = True
            try:
                if self._refine_worker_task is not None:
                    self._refine_worker_task.s.progress.disconnect(self._on_busy_progress)  # type: ignore
            except Exception:
                pass
            self._stop_busy_indicator()
            self._status("Refine timed out. Waiting for worker to finish...")

    def _on_refine_done(self, refined):
        try:
            if refined is None:
                self._status("Refine failed.")
                return
            self._last_image_pil = refined
            self._last_image_qt = self._pil_to_qimage(refined)
            self._display_qimage(self._last_image_qt)
            self._status("Refine done.")
            # Keep refine button enabled and green
            btn_ref = self._ui.get("btn_refine")
            if btn_ref:
                btn_ref.setEnabled(True)
                btn_ref.setText("REFINE")
                btn_ref.setStyleSheet(self._BTN_STYLE_GREEN)
        finally:
            self._busy = False
            self._set_buttons_idle()
            self._set_refine_cancel_active(False)
            try:
                if getattr(self, "_refine_cancel_flash", None):
                    self._refine_cancel_flash.stop()
            except Exception:
                pass
            self._vram_telemetry_tick()
            self._resume_vram_timer()
            self._stop_busy_indicator()

    def _on_refine_error(self, err: Exception):
        log_exception(err, context="refine")
        self._status(f"Refine error: {err}")
        self._busy = False
        self._set_buttons_idle()
        self._set_refine_cancel_active(False)
        try:
            if getattr(self, "_refine_cancel_flash", None):
                self._refine_cancel_flash.stop()
        except Exception:
            pass
        self._resume_vram_timer()

    def _do_refine(self, progress_cb):
        # Background worker for refiner. Uses last generated image and current prompts.
        progress_cb("Preparing refiner...")
        try:
            from src.modules import refiner_module as ref_mod
        except Exception as e:
            raise e

        # Gather inputs
        img = self._last_image_pil
        if img is None:
            return None
        prompt = ""
        negative = None
        try:
            prompt = self._ui.get("prompt_edit").toPlainText().strip() if "prompt_edit" in self._ui else ""
            negative = self._ui.get("negative_edit").toPlainText().strip() if "negative_edit" in self._ui else None
            if negative == "":
                negative = None
        except Exception:
            pass

        # Resolve preset
        preset_name = str(self._cfg.get("refine_preset", "balanced"))
        try:
            preset = ref_mod.get_refiner_preset(preset_name)
        except Exception:
            preset = {"steps": 10, "strength": 0.35, "guidance_scale": 3.5}
        steps = int(preset.get("steps", 10))
        strength = float(preset.get("strength", 0.35))
        guidance = float(preset.get("guidance_scale", 3.5))

        # Load refiner lazily
        progress_cb("Loading refiner...")
        try:
            ref_mod.load_refiner()
        except Exception:
            # Continue; refine_image_from_rgb will try fallbacks
            pass

        # Run
        # Prefer latent handoff if available and we have latents
        latents = None
        try:
            from src.modules.generation import get_last_latents
            latents = get_last_latents()
        except Exception:
            latents = None

        if latents is not None and getattr(ref_mod, "available", lambda: False)():
            progress_cb(f"Refining from latents ({steps} steps)...")
            out = ref_mod.refine_from_latents(
                latents=latents,
                prompt=prompt or "",
                negative_prompt=negative,
                guidance_scale=guidance,
                split=None,
                steps=steps,
            )
            if out is None:
                progress_cb("Latent refine failed; falling back to RGB...")
                out = ref_mod.refine_image_from_rgb(
                    img, prompt=prompt or "", negative_prompt=negative,
                    steps=steps, strength=strength, guidance_scale=guidance
                )
        else:
            # Fallback to RGB refine
            progress_cb(f"Refining ({steps} steps)...")
            out = ref_mod.refine_image_from_rgb(
                img, prompt=prompt or "", negative_prompt=negative,
                steps=steps, strength=strength, guidance_scale=guidance
            )
        return out

    def on_cancel_refine(self):
        # Best-effort cancel: underlying refiner call is blocking; reflect intent in UI
        try:
            self._refine_cancelled = True
            self._status("Cancel requested...")
            self._set_refine_cancel_active(False)
        except Exception:
            pass

    # ---------- Image generation ----------
    def on_generate(self):
        if not getattr(self, "_model_ready", False):
            self._status("Model not ready yet. Please wait for the READY message.")
            return
        if self._busy or self._current_model_kind != "image":
            return
        if hasattr(self, "_stop_refine_attention"):
            self._stop_refine_attention(disable=True)
        ui = self._ui
        prompt = ui["prompt_edit"].toPlainText().strip()
        if not prompt:
            self._status_highlight("PLEASE ENTER A PROMPT AND NEGATIVE PROMPT\nHint (negative): blurry, low quality, watermark, extra fingers, extra limbs, text")
            return
        negative = ui["negative_edit"].toPlainText().strip()
        steps = ui["steps_spin"].value()
        cfg = ui["cfg_spin"].value()
        w = ui["width_spin"].value()
        h = ui["height_spin"].value()
        seed = ui["seed_spin"].value()
        batch = ui["batch_spin"].value() if "batch_spin" in ui else 1
        sampler = ui["sampler_combo"].currentText() if "sampler_combo" in ui else "euler_a"
        try:
            auto_chk = ui.get("seed_auto_chk")
            if auto_chk and auto_chk.isChecked():
                import secrets
                new_seed = int(secrets.randbits(31)) or 1
                seed = new_seed
                if "seed_spin" in ui:
                    ui["seed_spin"].setValue(new_seed)
                self._cfg["last_seed"] = int(new_seed)
                with contextlib.suppress(Exception):
                    save_gui_config(self._cfg)
        except Exception:
            pass
        self._busy = True
        self._cancel_event = threading.Event()
        self._set_buttons_running()
        # Cancel turns red and enabled while generating
        self._set_image_cancel_active(True)
        self._pause_vram_timer()
        self._status("Generating...")
        args = dict(prompt=prompt, negative=negative, steps=steps, cfg=cfg,
                    w=w, h=h, seed=seed, batch=batch, sampler=sampler)

        def _run(progress_cb):
            return self._do_generate_image(args, progress_cb)

        t = Task(_run)
        t.s.progress.connect(self._on_generate_progress)  # type: ignore
        t.s.result.connect(self._on_generate_done)        # type: ignore
        t.s.error.connect(self._on_generate_error)        # type: ignore
        self.pool.start(t)
        # Ensure refine flash is off during image generation
        try:
            self._stop_refine_flash()
        except Exception:
            pass

    def _do_generate_image(self, args: dict, progress_cb):
        prompt = args["prompt"]; negative = args["negative"]; steps = args["steps"]; cfg = args["cfg"]
        w = args["w"]; h = args["h"]; seed = args["seed"]; batch = args["batch"]; sampler = args["sampler"]
        cancel = self._cancel_event
        progress_cb("Loading pipeline...")
        if os.environ.get("SHOW_CACHE_STATUS", "1") == "1":
            with contextlib.suppress(Exception):
                from src.modules.generation import disk_cache_root
                cache_root = disk_cache_root()
                cur = gen_mod.current_model_target() or ""
                if cache_root.replace("\\", "/") in str(cur).replace("\\", "/"):
                    self._status("Using disk-cached pipeline.")
        try:
            imgs_pil = gen_mod.generate_images(
                prompt=prompt, negative=negative, steps=steps, cfg=cfg,
                width=w, height=h, seed=seed, batch=batch, sampler=sampler,
                device="cuda", progress_cb=progress_cb, cancel_event=cancel
            )
        except RuntimeError as e:
            if str(e).lower() == "cancelled":
                return ([], [])
            if "cuda" in str(e).lower():
                progress_cb("Retrying on CPU...")
                imgs_pil = gen_mod.generate_images(
                    prompt=prompt, negative=negative, steps=steps, cfg=cfg,
                    width=w, height=h, seed=seed, batch=batch, sampler=sampler,
                    device="cpu", progress_cb=progress_cb, cancel_event=cancel
                )
            else:
                raise
        qimg_list = []
        for im in imgs_pil:
            with contextlib.suppress(Exception):
                qimg_list.append(gen_mod.pil_to_qimage(im))
        log_event({"event": "generation", "count": len(qimg_list), "steps": steps, "cfg": cfg, "w": w, "h": h, "sampler": sampler})
        progress_cb("Finalizing")
        return (imgs_pil, qimg_list)

    def _on_generate_progress(self, msg: str):
        if os.environ.get("VERBOSE_TELEMETRY") == "1":
            log_event({"event": "progress", "message": msg})
        self._status(msg)

    def _on_generate_done(self, result):
        try:
            pil_list, qimg_list = result if isinstance(result, tuple) else ([], result or [])
            if not qimg_list:
                if self._cancel_event and self._cancel_event.is_set():
                    self._status("Generation cancelled.")
                else:
                    self._status("No images generated.")
            else:
                self._last_batch_pil = pil_list
                self._last_image_pil = pil_list[0] if pil_list else None
                self._last_image_qt = qimg_list[0]
                self._display_qimage(self._last_image_qt)
                with contextlib.suppress(Exception):
                    # Build meta once per run
                    meta = {
                        "steps": int(self._ui.get("steps_spin").value()) if "steps_spin" in self._ui else None,
                        "cfg": float(self._ui.get("cfg_spin").value()) if "cfg_spin" in self._ui else None,
                        "width": int(self._ui.get("width_spin").value()) if "width_spin" in self._ui else None,
                        "height": int(self._ui.get("height_spin").value()) if "height_spin" in self._ui else None,
                        "sampler": str(self._ui.get("sampler_combo").currentText()) if "sampler_combo" in self._ui else None,
                        "seed": int(self._ui.get("seed_spin").value()) if "seed_spin" in self._ui else None,
                    }
                    for im in pil_list:
                        self._add_to_gallery(im, meta=meta)
                    if "gallery_dock" in self._ui:
                        self._ui["gallery_dock"].show()
                # Refine ready -> flash green
                self._start_refine_flash()
                self._status(f"Generated {len(qimg_list)} image(s).")
                self._maybe_auto_save_images(pil_list)
                with contextlib.suppress(Exception):
                    log_event({"event": "refiner_preload_skipped"})
                if bool(self._cfg.get("auto_refine_enabled", False)):
                    QtCore.QTimer.singleShot(0, self.on_refine)
        finally:
            self._busy = False
            self._set_buttons_idle()
            self._set_image_cancel_active(False)
            self._update_model_kind_enable()
            self._update_upscaler_combo()
            self._maybe_auto_release_after_job()
            self._vram_telemetry_tick()
            self._resume_vram_timer()

    def _on_generate_error(self, err: Exception):
        if str(err).lower() == "cancelled":
            log_event({"event": ("video_cancelled" if self._current_model_kind == "video" else "image_cancelled")})
            self._status("Cancelled.")
        else:
            log_exception(err, "generate_worker")
            self._status(f"Error: {err}")
        self._busy = False
        self._set_buttons_idle()
        self._update_model_kind_enable()
        self._resume_vram_timer()

    # ---------- Video generation ----------
    def on_generate_video(self):
        if self._busy or self._current_model_kind != "video":
            return
        if hasattr(self, "_stop_refine_attention"):
            self._stop_refine_attention(disable=True)
        self._busy = True
        self._cancel_event = threading.Event()
        self._set_buttons_running()
        self._pause_vram_timer()
        ui = self._ui
        prompt = ui["prompt_edit"].toPlainText().strip()
        negative = ui["negative_edit"].toPlainText().strip()
        frames = ui["video_frames_spin"].value()
        fps = ui["video_fps_spin"].value()
        w = ui["width_spin"].value()
        h = ui["height_spin"].value()
        steps = ui["steps_spin"].value()
        cfg = ui["cfg_spin"].value()
        seed = ui["seed_spin"].value()

        try:
            auto_chk = ui.get("seed_auto_chk")
            if auto_chk and auto_chk.isChecked():
                import secrets
                new_seed = int(secrets.randbits(31)) or 1
                seed = new_seed
                if "seed_spin" in ui:
                    ui["seed_spin"].setValue(new_seed)
                self._cfg["last_seed"] = int(new_seed)
                with contextlib.suppress(Exception):
                    save_gui_config(self._cfg)
        except Exception:
            pass

        self._status("Preparing video...")
        log_event({"event": "video_generation_start", "frames": frames, "fps": fps, "w": w, "h": h, "steps": steps, "cfg": cfg})

        def _run(progress_cb):
            return self._do_generate_video(prompt, negative, frames, w, h, fps, steps, cfg, seed, self._cancel_event, progress_cb)

        t = Task(_run)
        t.s.progress.connect(self._on_generate_progress)  # type: ignore
        t.s.result.connect(self._on_video_done)           # type: ignore
        t.s.error.connect(self._on_generate_error)        # type: ignore
        self.pool.start(t)

    def _do_generate_video(self, prompt: str, negative: str, frames: int, w: int, h: int,
                           fps: int, steps: int, cfg: float, seed: int, cancel_event, progress_cb):
        frames_pil = gen_mod.generate_video(
            prompt=prompt, negative=negative, frames=frames,
            width=w, height=h, fps=fps, steps=steps, cfg=cfg, seed=seed,
            progress_cb=progress_cb, cancel_event=cancel_event
        )
        qframes = [gen_mod.pil_to_qimage(f) for f in frames_pil]
        progress_cb("Finalizing")
        log_event({"event": "video_generation", "frames": len(qframes), "steps": steps, "cfg": cfg, "w": w, "h": h})
        return (frames_pil, qframes)

    def _on_video_done(self, result):
        pil_frames, q_frames = result if isinstance(result, tuple) else ([], result)
        if not q_frames:
            self._status("Video generation failed.")
        else:
            self._last_video_frames_pil = pil_frames
            self._last_video_frames_qt = q_frames
            self._start_video_preview()
            self._status(f"Generated video ({len(q_frames)} frames).")
            log_event({"event": "video_generation_complete", "frames": len(q_frames)})
            self._maybe_auto_save_video(pil_frames)
        self._busy = False
        self._set_buttons_idle()
        self._update_model_kind_enable()
        self._maybe_auto_release_after_job()
        self._vram_telemetry_tick()
        self._resume_vram_timer()

    # ---------- Gallery (UI hookup) ----------
    def _init_gallery(self):
        if "gallery_widget" in self._ui and "fav_widget" in self._ui:
            return
        dock = self._ui.get("gallery_dock")
        tabs = self._ui.get("gallery_tabs")
        if not dock:
            dock = QtW.QDockWidget("Gallery", self)
            self._ui["gallery_dock"] = dock
        if not tabs:
            tabs = QtW.QTabWidget()
            self._ui["gallery_tabs"] = tabs

        if "gallery_widget" not in self._ui:
            lst = QtW.QListWidget()
            lst.setIconSize(QtCore.QSize(96,96))
            lst.itemClicked.connect(self._on_gallery_item_clicked)                # type: ignore
            lst.itemDoubleClicked.connect(self._on_gallery_item_double_clicked)   # type: ignore
            self._ui["gallery_widget"] = lst
            tabs.addTab(lst, "Gallery")

        if "fav_widget" not in self._ui:
            fav = QtW.QListWidget()
            fav.setIconSize(QtCore.QSize(96,96))
            fav.itemClicked.connect(self._on_fav_item_clicked)                    # type: ignore
            fav.itemDoubleClicked.connect(self._on_fav_item_double_clicked)       # type: ignore
            self._ui["fav_widget"] = fav
            tabs.addTab(fav, "Favourites")

        dock.setWidget(tabs)
        self.addDockWidget(QtCore.Qt.DockWidgetArea.RightDockWidgetArea, dock)
        self._gallery_viewer = None

    def _on_gallery_item_clicked(self, item):
        try:
            lst=self._ui.get("gallery_widget")
            if not lst: return
            idx = lst.row(item)
            if 0<=idx<len(self._gallery_items):
                entry = self._gallery_items[idx]
                self._last_image_pil=entry["pil"]
                self._last_image_qt=entry["qimg"]
                paired = entry.get("paired_qimg")
                if paired is not None:
                    with contextlib.suppress(Exception):
                        comp = self._make_side_by_side_qimage(entry["qimg"], paired)
                        self._display_qimage(comp)
                        return
                self._display_qimage(self._last_image_qt)
                if "btn_refine" in self._ui: self._ui["btn_refine"].setEnabled(True)
        except Exception as e:
            log_exception(e,"gallery_click")

    def _on_gallery_item_double_clicked(self, item):
        try:
            lst=self._ui.get("gallery_widget")
            if not lst: return
            idx = lst.row(item)
            if 0 <= idx < len(self._gallery_items):
                self._open_gallery_viewer(idx)
        except Exception as e:
            log_exception(e, context="gallery_double_click")

    def _open_gallery_viewer(self, index: int):
        if not self._gallery_items:
            return
        if self._gallery_viewer is None:
            self._gallery_viewer = GalleryViewer(self)
        self._gallery_viewer.set_items(self._gallery_items, index)
        self._gallery_viewer.show()
        self._gallery_viewer.raise_()
        self._gallery_viewer.activateWindow()

    def _add_to_gallery(self, pil_img, meta: Optional[dict] = None):
        try:
            self._init_gallery()
            qimg = self._pil_to_qimage(pil_img)
            icon = QtGui.QIcon(QtGui.QPixmap.fromImage(
                qimg.scaled(96,96,
                            QtCore.Qt.AspectRatioMode.KeepAspectRatio,
                            QtCore.Qt.TransformationMode.SmoothTransformation)))
            item = QtW.QListWidgetItem(icon, f"{len(self._gallery_items)+1}")
            self._ui["gallery_widget"].addItem(item)
            self._gallery_items.append({"pil": pil_img, "qimg": qimg, "item": item, "meta": dict(meta) if isinstance(meta, dict) else {}})
            # Persist via service
            try:
                self.gallery.add_pil(pil_img, meta=meta)
            except Exception:
                pass
        except Exception as e:
            log_exception(e, context="gallery_add")

    # ---------- UI helpers (status/preview/etc) ----------
    def _status(self, msg: str):
        if "status_msg" in self._ui: self._ui["status_msg"].setText(msg)
        log_edit = self._ui.get("log_edit")
        if log_edit and msg and not msg.startswith(("Sampling step","Frame ")):
            log_edit.appendPlainText(msg)
        with contextlib.suppress(Exception):
            if msg:
                log_event({"event":"status","message":msg})

    def _status_highlight(self, msg: str, color: str = "#2e7d32", ms: int = 2000):
        try:
            log_edit = self._ui.get("log_edit")
            if log_edit and msg:
                log_edit.appendPlainText(msg)
            lbl = self._ui.get("status_msg")
            if lbl:
                old = lbl.styleSheet()
                lbl.setStyleSheet(f"color:{color}; font-weight:bold;")
                lbl.setText(msg)
                QtCore.QTimer.singleShot(ms, lambda: lbl.setStyleSheet(old or ""))
            with contextlib.suppress(Exception):
                log_event({"event": "status_highlight", "message": msg})
        except Exception:
            self._status(msg)

    def _reset_preview(self):
        self._last_image_pil = None
        self._last_image_qt = None
        self._last_video_frames_qt.clear()
        self._last_video_frames_pil.clear()
        if "preview_label" in self._ui: self._ui["preview_label"].setText("Preview")

    def _display_qimage(self, qimage: QtGui.QImage):
        if not qimage or "preview_label" not in self._ui: return
        lbl = self._ui["preview_label"]
        pix = QtGui.QPixmap.fromImage(qimage)
        lbl.setPixmap(pix.scaled(
            lbl.size(),
            QtCore.Qt.AspectRatioMode.KeepAspectRatio,
            QtCore.Qt.TransformationMode.SmoothTransformation
        ))
        try:
            self._ensure_star_button()
            self._update_star_button_state()
            # Reflect overlay star state
            star = self._ui.get("preview_star_btn")
            if star and hasattr(self, "gallery"):
                is_fav = False
                if self._last_image_pil is not None:
                    for it in self.gallery.favs:
                        if it.get("pil") is self._last_image_pil:
                            is_fav = True; break
                star.setText("★" if is_fav else "☆")
                star.setChecked(is_fav)
        except Exception:
            pass

    def _pil_to_qimage(self, pil_img):
        from PIL import Image  # noqa
        if pil_img.mode not in ("RGB","RGBA"):
            pil_img = pil_img.convert("RGBA")
        data = pil_img.tobytes("raw", pil_img.mode)
        fmt = (QtGui.QImage.Format.Format_RGBA8888 if pil_img.mode == "RGBA"
               else QtGui.QImage.Format.Format_RGB888)
        return QtGui.QImage(data, pil_img.width, pil_img.height, fmt).copy()

    # ---------- Worker cleanup ----------
    def _cleanup_worker(self, worker: QtCore.QRunnable):
        if worker in self._workers:
            self._workers.discard(worker)
        with contextlib.suppress(Exception):
            worker.deleteLater()

    # ---------- Upscale ----------
    def _populate_upscaler_combo(self):
        combo = self._ui.get("upscaler_combo")
        if not combo:
            return
        combo.blockSignals(True)
        combo.clear()
        combo.addItem("None")
        try:
            from src.modules.upscale_module import list_available_upscalers
            avail = list_available_upscalers()
            for name, path in avail.items():
                try:
                    if Path(path).exists():
                        combo.addItem(name, str(path))
                except Exception:
                    continue
        except Exception:
            pass
        combo.blockSignals(False)

    def _update_upscale_enable(self):
        combo = self._ui.get("upscaler_combo")
        btn = self._ui.get("btn_upscale")
        if not btn:
            return
        sel = combo.currentText() if combo else "None"
        has_image = self._last_image_pil is not None
        btn.setEnabled(sel != "None" and has_image and not self._busy)

    def on_upscale(self):
        combo = self._ui.get("upscaler_combo")
        if not combo or combo.currentText() == "None":
            self._status("Select a Real-ESRGAN model to upscale.")
            return
        if self._last_image_pil is None:
            self._status("No image to upscale.")
            return
        model_path = combo.currentData()
        if not model_path or not Path(model_path).exists():
            self._status("Upscaler model file not found.")
            return
        self._status("Upscaling...")

        def _run(progress_cb):
            try:
                from src.modules.upscale_module import upscale_image_by_path
                img = upscale_image_by_path(self._last_image_pil, str(model_path), scale=4, device="cuda", save=True)
                return img
            except Exception as e:
                raise e

        t = Task(_run)
        t.s.result.connect(self._on_upscale_done)  # type: ignore
        t.s.error.connect(self._on_upscale_error)   # type: ignore
        self.pool.start(t)

    def _on_upscale_done(self, up_img):
        try:
            if up_img is None:
                self._status("Upscale failed.")
                return
            self._last_image_pil = up_img
            self._last_image_qt = self._pil_to_qimage(up_img)
            self._display_qimage(self._last_image_qt)
            self._status("Upscaled (x4).")
            log_event({"event": "upscale_done"})
            with contextlib.suppress(Exception):
                self._add_to_gallery(up_img)
        except Exception as e:
            log_exception(e, context="upscale_done")
            self._status(f"Upscale error: {e}")

    def _on_upscale_error(self, e: Exception):
        log_exception(e, context="upscale")
        self._status(f"Upscale error: {e}")


    def on_show_vram(self):
        try:
            import importlib
            torch = importlib.import_module("torch")
            if not torch.cuda.is_available():
                self._status("CUDA not available.")
                return
            alloc = int(torch.cuda.memory_allocated() // 1024**2)
            reserved = int(torch.cuda.memory_reserved() // 1024**2)
            total = int(torch.cuda.get_device_properties(0).total_memory // 1024**2)
            self._status(f"VRAM: alloc {alloc} MB / reserved {reserved} MB / total {total} MB")
        except Exception as e:
            log_exception(e, context="show_vram")
            self._status(f"VRAM query failed: {e}")

    def _start_video_preview(self):
        frames = getattr(self, "_last_video_frames_qt", [])
        if not frames:
            return
        self._video_frame_index = 0
        self._display_qimage(frames[0])
        try:
            fps = int(self._ui.get("video_fps_spin").value()) if "video_fps_spin" in self._ui else 8
            interval = max(1, int(1000 / max(1, fps)))
        except Exception:
            interval = 125
        try:
            if self._video_timer:
                self._video_timer.stop()
        except Exception:
            pass
        if not self._video_timer:
            self._video_timer = QtCore.QTimer(self)
            def _tick():
                try:
                    if not self._last_video_frames_qt:
                        return
                    self._video_frame_index = (self._video_frame_index + 1) % len(self._last_video_frames_qt)
                    self._display_qimage(self._last_video_frames_qt[self._video_frame_index])
                except Exception:
                    pass
            self._video_timer.timeout.connect(_tick)  # type: ignore
        self._video_timer.start(interval)

    def _maybe_auto_save_images(self, pil_list: List[Any]):
        try:
            if not pil_list:
                return
            if not bool(self._cfg.get("auto_save_to_gallery", True)):
                # mirror checkbox if present
                chk = self._ui.get("auto_gallery_chk")
                if chk and chk.isChecked():
                    self._cfg["auto_save_to_gallery"] = True
                else:
                    return
            # Save all images to gallery dir via service
            saved_paths = []
            for im in pil_list:
                p = self.gallery.save_to_gallery(im, subdir=None, prefix="img_", ext=".png")
                saved_paths.append(p)
                self.gallery.add_pil(im, saved_path=p)
            # ensure dock visible
            if "gallery_dock" in self._ui:
                self._ui["gallery_dock"].show()
            log_event({"event": "auto_saved_gallery", "count": len(saved_paths)})
        except Exception as e:
            log_exception(e, context="auto_save_gallery")

    def _ensure_star_button(self):
        # Map the star to the overlay star on the preview, not the status bar
        try:
            if "btn_star" not in self._ui:
                # Reuse overlay star if available
                ov = self._ui.get("preview_star_btn")
                if ov:
                    self._ui["btn_star"] = ov
        except Exception:
            pass

    def _update_star_button_state(self):
        try:
            btn = self._ui.get("btn_star") or self._ui.get("preview_star_btn")
            if not btn:
                return
            # Simple heuristic: star lit if last image in favourites list
            is_fav = False
            if self._last_image_pil is not None:
                for it in self.gallery.favs:
                    if it.get("pil") is self._last_image_pil:
                        is_fav = True; break
            btn.setText("★" if is_fav else "☆")
            btn.setChecked(is_fav)
        except Exception:
            pass

    def _on_toggle_favourite(self):
        try:
            if self._last_image_pil is None:
                return
            # find corresponding gallery item (by identity)
            item = None
            for it in reversed(self.gallery.items):
                if it.get("pil") is self._last_image_pil:
                    item = it; break
            if item is None:
                # add without saved path
                item = self.gallery.add_pil(self._last_image_pil)
            fav = self.gallery.add_fav(item, save_copy=True)
            self._status("Added to favourites")
            self._update_star_button_state()
            # Update overlay star
            star = self._ui.get("preview_star_btn")
            if star:
                star.setText("★")
                star.setChecked(True)
            # Also reflect visually in Favourites tab list if created by UI
            fav_widget = self._ui.get("fav_widget")
            if fav_widget and fav.get("pil") is not None:
                qimg = item.get("qimg") or self._pil_to_qimage(self._last_image_pil)
                icon = QtGui.QIcon(QtGui.QPixmap.fromImage(qimg).scaled(96,96, QtCore.Qt.AspectRatioMode.KeepAspectRatio, QtCore.Qt.TransformationMode.SmoothTransformation))
                fav_item = QtW.QListWidgetItem(icon, f"{len(self.gallery.favs)}")
                fav_widget.addItem(fav_item)
        except Exception as e:
            log_exception(e, context="toggle_favourite")

    def _update_model_kind_enable(self):
        try:
            is_image = (self._current_model_kind == "image")
            ready = bool(getattr(self, "_model_ready", False))
            # Actions
            act_img = self._ui.get("act_generate"); act_vid = self._ui.get("act_generate_video")
            if act_img: act_img.setEnabled(is_image and ready and not self._busy)
            if act_vid: act_vid.setEnabled((not is_image) and ready and not self._busy)
            # Buttons
            btn_img = self._ui.get("btn_generate"); btn_cancel = self._ui.get("btn_cancel")
            if btn_img: btn_img.setEnabled(is_image and ready and not self._busy)
            if btn_cancel: btn_cancel.setEnabled(self._busy)
            # Video controls visibility
            vid_row = self._ui.get("video_row_container")
            if vid_row: vid_row.setVisible(not is_image)
            # Refine only for image
            btn_ref = self._ui.get("btn_refine")
            if btn_ref: btn_ref.setEnabled(is_image and (self._last_image_pil is not None))
        except Exception:
            pass

    # ---------- Basic UI state helpers ----------
    def _set_buttons_idle(self):
        try:
            self._busy = False
            self._update_model_kind_enable()
            self._update_generate_action_style()
        except Exception:
            pass

    def _set_buttons_running(self):
        try:
            self._busy = True
            act_gen = self._ui.get("act_generate"); act_vid = self._ui.get("act_generate_video")
            btn_gen = self._ui.get("btn_generate"); btn_cancel = self._ui.get("btn_cancel")
            if act_gen: act_gen.setEnabled(False)
            if act_vid: act_vid.setEnabled(False)
            if btn_gen: btn_gen.setEnabled(False)
            if btn_cancel: btn_cancel.setEnabled(True)
        except Exception:
            pass

    def _update_generate_action_style(self):
        try:
            prompt_text = self._ui["prompt_edit"].toPlainText().strip() if "prompt_edit" in self._ui else ""
            negative_text = self._ui["negative_edit"].toPlainText().strip() if "negative_edit" in self._ui else ""
            prompt_ok = bool(prompt_text)
            negative_ok = bool(negative_text)
            ready = bool(getattr(self, "_model_ready", False))
            is_image = (self._current_model_kind == "image")
            can = prompt_ok and negative_ok and ready and not self._busy and is_image

            act = self._ui.get("act_generate")
            btn = self._ui.get("btn_generate")
            if act:
                act.setEnabled(can)
            if btn:
                btn.setEnabled(can)
                # Style: green when ready; grey otherwise (match cancel)
                if can:
                    btn.setStyleSheet(self._BTN_STYLE_GREEN)
                else:
                    btn.setStyleSheet(self._BTN_STYLE_GREY)
        except Exception:
            pass

    def _start_busy_indicator(self, label: str):
        try:
            self._busy_label = label
            self._status(f"{label}...")
            QtW.QApplication.setOverrideCursor(QtCore.Qt.CursorShape.BusyCursor)
        except Exception:
            pass

    def _stop_busy_indicator(self):
        try:
            self._busy_label = None
            QtW.QApplication.restoreOverrideCursor()
        except Exception:
            pass

    def _on_busy_progress(self, msg: str):
        self._status(msg)

    def _pause_vram_timer(self):
        try:
            if getattr(self, "_vram_timer", None):
                self._vram_timer.stop()
        except Exception:
            pass

    def _resume_vram_timer(self):
        try:
            if getattr(self, "_vram_timer", None):
                self._vram_timer.start()
        except Exception:
            pass

    def _vram_telemetry_tick(self):
        try:
            with contextlib.suppress(Exception):
                gen_mod._vram_snapshot("tick")  # type: ignore[attr-defined]
        except Exception:
            pass

    def _initial_gallery_scan(self):
        try:
            self._init_gallery()
            lst = self._ui.get("gallery_widget")
            fav = self._ui.get("fav_widget")
            if not lst or not fav:
                return
            lst.clear(); fav.clear()
            self._gallery_items.clear()
            # Populate gallery from service
            for it in getattr(self, "gallery", {}).items:
                try:
                    qimg = it.get("qimg")
                    pil = it.get("pil")
                    if qimg is None and pil is not None:
                        qimg = self._pil_to_qimage(pil)
                    icon = QtGui.QIcon(QtGui.QPixmap.fromImage(qimg).scaled(96,96, QtCore.Qt.AspectRatioMode.KeepAspectRatio, QtCore.Qt.TransformationMode.SmoothTransformation)) if qimg else QtGui.QIcon()
                    item = QtW.QListWidgetItem(icon, f"{len(self._gallery_items)+1}")
                    lst.addItem(item)
                    self._gallery_items.append({"pil": pil, "qimg": qimg, "item": item, "meta": it.get("meta", {})})
                except Exception:
                    continue
            # Populate favourites
            for fit in getattr(self, "gallery", {}).favs:
                try:
                    qimg = fit.get("qimg")
                    pil = fit.get("pil")
                    if qimg is None and pil is not None:
                        qimg = self._pil_to_qimage(pil)
                    icon = QtGui.QIcon(QtGui.QPixmap.fromImage(qimg).scaled(96,96, QtCore.Qt.AspectRatioMode.KeepAspectRatio, QtCore.Qt.TransformationMode.SmoothTransformation)) if qimg else QtGui.QIcon()
                    fav_item = QtW.QListWidgetItem(icon, f"{fav.count()+1}")
                    fav.addItem(fav_item)
                except Exception:
                    continue
            # Show dock
            if "gallery_dock" in self._ui:
                self._ui["gallery_dock"].show()
        except Exception as e:
            log_exception(e, context="initial_gallery_scan")

    def on_cancel_generate(self):
        try:
            if self._cancel_event is not None:
                self._cancel_event.set()
                self._status("Cancelling...")
        except Exception:
            pass

    # Remove incorrectly defined methods; use module-level helpers below
    # def _unique_path(base: Path) -> Path: ...
    # def _default_timestamp(self) -> str: ...

    def on_save_image(self):
        if self._last_image_pil is None:
            self._status("No image to save.")
            return
        out_dir = Path(self._output_dir or "outputs/images")
        out_dir.mkdir(parents=True, exist_ok=True)
        name = (self._last_saved_path.name if self._last_saved_path
                else f"img_{ts()}.png")
        target = unique_path(out_dir / name)
        try:
            fmt = target.suffix.lower()
            params = {"quality": 95} if fmt in (".jpg", ".jpeg") else {}
            (self._last_image_pil.convert("RGB") if fmt in (".jpg", ".jpeg") else self._last_image_pil).save(str(target), **params)
            self._last_saved_path = target
            self._status(f"Saved: {target}")
            chk = self._ui.get("remember_save_chk")
            if chk and chk.isChecked():
                self._cfg["last_output_dir"] = str(out_dir)
                with contextlib.suppress(Exception):
                    save_gui_config(self._cfg)
        except Exception as e:
            log_exception(e, context="save_image")
            self._status(f"Save failed: {e}")

    def on_save_image_as(self):
        if self._last_image_pil is None:
            self._status("No image to save.")
            return
        out_dir = Path(self._output_dir or "outputs/images")
        out_dir.mkdir(parents=True, exist_ok=True)
        dlg = QtW.QFileDialog(self, "Save Image As", str(out_dir),
                              "PNG (*.png);;JPEG (*.jpg *.jpeg);;WEBP (*.webp)")
        dlg.setAcceptMode(QtW.QFileDialog.AcceptMode.AcceptSave)
        if not dlg.exec():  # cancelled
            return
        path = Path(dlg.selectedFiles()[0])
        if not path.suffix:
            path = path.with_suffix(".png")
        try:
            fmt = path.suffix.lower()
            params = {"quality": 95} if fmt in (".jpg", ".jpeg") else {}
            path.parent.mkdir(parents=True, exist_ok=True)
            (self._last_image_pil.convert("RGB") if fmt in (".jpg", ".jpeg") else self._last_image_pil).save(str(path), **params)
            self._last_saved_path = path
            self._status(f"Saved: {path}")
            chk = self._ui.get("remember_save_chk")
            if chk and chk.isChecked():
                self._cfg["last_output_dir"] = str(path.parent)
                with contextlib.suppress(Exception):
                    save_gui_config(self._cfg)
        except Exception as e:
            log_exception(e, context="save_image_as")
            self._status(f"Save failed: {e}")

    @staticmethod
    def _write_gif(path: Path, frames_pil: list, fps: int):
        import numpy as np
        import imageio
        imgs = [np.array(f.convert("RGB")) for f in frames_pil]
        duration = 1.0 / max(1, int(fps or 8))
        imageio.mimsave(str(path), imgs, duration=duration)

    @staticmethod
    def _write_mp4(path: Path, frames_pil: list, fps: int):
        import numpy as np
        import imageio
        with imageio.get_writer(str(path), fps=max(1, int(fps or 8)), codec="libx264", quality=8) as writer:
            for f in frames_pil:
                writer.append_data(np.array(f.convert("RGB")))
               
    def on_save_video(self):
        if not self._last_video_frames_pil:
            self._status("No video to save.")
            return
        videos_dir = Path("outputs/videos")
        videos_dir.mkdir(parents=True, exist_ok=True)
        path = unique_path(videos_dir / f"vid_{ts()}.gif")
        fps = 8
        try:
            if "video_fps_spin" in self._ui:
                fps = int(self._ui["video_fps_spin"].value())
        except Exception:
            pass
        try:
            try:
                self._write_gif(path, self._last_video_frames_pil, fps)
                self._status(f"Saved: {path}")
            except Exception:
                alt = path.with_suffix(".mp4")
                self._write_mp4(alt, self._last_video_frames_pil, fps)
                self._status(f"Saved: {alt}")
        except Exception as e:
            try:
                frames_dir = unique_path(videos_dir / f"vid_{ts()}_frames")
                frames_dir.mkdir(parents=True, exist_ok=True)
                for i, f in enumerate(self._last_video_frames_pil):
                    f.save(str(frames_dir / f"frame_{i:04d}.png"))
                self._status(f"Saved frames: {frames_dir}")
            except Exception as e2:
                log_exception(e2, context="save_video_frames_fallback")
                log_exception(e, context="save_video")
                self._status(f"Save failed: {e}")

    def on_save_video_as(self):
        if not self._last_video_frames_pil:
            self._status("No video to save.")
            return
        videos_dir = Path("outputs/videos")
        videos_dir.mkdir(parents=True, exist_ok=True)
        dlg = QtW.QFileDialog(self, "Save Video As", str(videos_dir),
                              "GIF (*.gif);;MP4 (*.mp4)")
        dlg.setAcceptMode(QtW.QFileDialog.AcceptMode.AcceptSave)
        if not dlg.exec():
            return
        path = Path(dlg.selectedFiles()[0])
        if path.suffix.lower() not in (".gif", ".mp4"):
            path = path.with_suffix(".gif")
        try:
            fps = 8
            if "video_fps_spin" in self._ui:
                fps = int(self._ui["video_fps_spin"].value())
            if path.suffix.lower() == ".gif":
                self._write_gif(path, self._last_video_frames_pil, fps)
            else:
                self._write_mp4(path, self._last_video_frames_pil, fps)
            self._status(f"Saved: {path}")
        except Exception as e:
            log_exception(e, context="save_video_as")
            self._status(f"Save failed: {e}")


    # --- Inpaint editor stack helpers ---
    def _ensure_central_stack(self):
        try:
            cw = self.centralWidget()
            if isinstance(cw, QtW.QStackedWidget):
                self._central_stack = cw
                return
            stack = QtW.QStackedWidget()
            if cw:
                stack.addWidget(cw)
            self.setCentralWidget(stack)
            self._central_stack = stack
        except Exception:
            pass

    def _install_inpaint_action(self):
        try:
            if not hasattr(self, "_ui"):
                return
            key = "act_open_inpaint"
            if key in self._ui:
                return
            act = QtW.QAction("Open Inpaint Editor", self)
            act.setShortcut(QtGui.QKeySequence("Ctrl+I"))
            act.setToolTip("Open the inpainting editor")
            if hasattr(self, "on_open_inpaint_editor"):
                act.triggered.connect(self.on_open_inpaint_editor)  # type: ignore
            self.addAction(act)
            self._ui[key] = act
            menu = self._ui.get("menu_view")
            if menu:
                menu.addAction(act)
        except Exception:
            pass

    def on_open_inpaint_editor(self):
        try:
            self._ensure_central_stack()
            if not hasattr(self, "_inpaint_editor") or self._inpaint_editor is None:
                self._inpaint_editor = InpaintEditorWidget(self)
                self._inpaint_editor.backRequested.connect(self.on_close_inpaint_editor)  # type: ignore
                self._central_stack.addWidget(self._inpaint_editor)
            self._central_stack.setCurrentWidget(self._inpaint_editor)
            self._was_fullscreen = self.isFullScreen()
            self._was_maximized = self.isMaximized()
            self._hide_chrome_for_editor(True)
            self.showFullScreen()
            self._status("Inpaint editor opened.")
        except Exception as e:
            log_exception(e, context="open_inpaint_editor")

    def on_close_inpaint_editor(self):
        try:
            if hasattr(self, "_central_stack") and hasattr(self, "_inpaint_editor") and self._inpaint_editor:
                self._central_stack.setCurrentIndex(0)
            self._hide_chrome_for_editor(False)
            if getattr(self, "_was_fullscreen", False):
                self.showFullScreen()
            elif getattr(self, "_was_maximized", False):
                self.showMaximized()
            else:
                self.showNormal()
            self._status("Inpaint editor closed.")
        except Exception as e:
            log_exception(e, context="close_inpaint_editor")

    def _hide_chrome_for_editor(self, hide: bool):
        try:
            mb = self.menuBar(); tb = self._ui.get("toolbar_main")
            if mb: mb.setVisible(not hide)
            if tb: tb.setVisible(not hide)
        except Exception:
            pass

    # --- Gallery favourites handlers ---
    def _on_fav_item_clicked(self, item):
        try:
            lst = self._ui.get("fav_widget")
            if not lst:
                return
            idx = lst.row(item)
            if 0 <= idx < len(self.gallery.favs):
                entry = self.gallery.favs[idx]
                self._last_image_pil = entry.get("pil")
                qimg = entry.get("qimg") or self._pil_to_qimage(self._last_image_pil) if self._last_image_pil is not None else None
                if qimg is not None:
                    self._last_image_qt = qimg
                    self._display_qimage(qimg)
                    if "btn_refine" in self._ui:
                        self._ui["btn_refine"].setEnabled(True)
        except Exception as e:
            log_exception(e, context="fav_click")

    def _on_fav_item_double_clicked(self, item):
        try:
            lst = self._ui.get("fav_widget")
            if not lst:
                return
            idx = lst.row(item)
            if 0 <= idx < len(self.gallery.favs):
                # open viewer over gallery items; approximate by finding same pil in gallery items
                pil = self.gallery.favs[idx].get("pil")
                if pil is None:
                    return
                for i, it in enumerate(self._gallery_items):
                    if it.get("pil") is pil:
                        self._open_gallery_viewer(i)
                        break
        except Exception as e:
            log_exception(e, context="fav_double_click")

    # --- Utilities ---
    def _make_side_by_side_qimage(self, left: QtGui.QImage, right: QtGui.QImage) -> QtGui.QImage:
        try:
            w = left.width() + right.width()
            h = max(left.height(), right.height())
            out = QtGui.QImage(w, h, QtGui.QImage.Format.Format_ARGB32)
            out.fill(QtCore.Qt.GlobalColor.black)
            painter = QtGui.QPainter(out)
            try:
                painter.drawImage(0, 0, left)
                painter.drawImage(left.width(), 0, right)
            finally:
                painter.end()
            return out
        except Exception:
            # Fallback to left
            return left

    def _update_upscaler_combo(self):
        try:
            self._populate_upscaler_combo()
            self._update_upscale_enable()
        except Exception:
            pass

    def _maybe_auto_save_video(self, pil_frames: List[Any]):
        # Optional: user can enable later; keep as no-op for now
        return

    def _maybe_auto_release_after_job(self):
        # Optional VRAM release policy can be implemented here
        return

    # ---- Button styling helpers ----
    _BTN_STYLE_GREY = "QPushButton { background-color: #9e9e9e; color: black; font-weight: bold; } QPushButton:disabled { background-color: #bdbdbd; color: black; font-weight: bold; }"
    _BTN_STYLE_RED  = "QPushButton { background-color: #c62828; color: black; font-weight: bold; }"
    _BTN_STYLE_GREEN= "QPushButton { background-color: #2e7d32; color: black; font-weight: bold; }"

    def _apply_default_button_styles(self):
        try:
            # Generate: grey/disabled by default
            btn_gen = self._ui.get("btn_generate")
            if btn_gen:
                btn_gen.setEnabled(False)
                btn_gen.setStyleSheet(self._BTN_STYLE_GREY)
            # Refine: grey/disabled by default
            btn_ref = self._ui.get("btn_refine")
            if btn_ref:
                btn_ref.setEnabled(False)
                btn_ref.setStyleSheet(self._BTN_STYLE_GREY)
            # Cancel (image gen): grey/disabled by default
            btn_cancel = self._ui.get("btn_cancel")
            if btn_cancel:
                btn_cancel.setEnabled(False)
                btn_cancel.setStyleSheet(self._BTN_STYLE_GREY)
            # Refine cancel: grey/disabled by default
            btn_ref_cancel = self._ui.get("btn_refine_cancel")
            if btn_ref_cancel:
                btn_ref_cancel.setEnabled(False)
                btn_ref_cancel.setStyleSheet(self._BTN_STYLE_GREY)
            # Toolbar cancel action -> style its toolbutton if present
            self._style_toolbar_cancel(active=False)
        except Exception:
            pass

    def _style_toolbar_cancel(self, active: bool):
        try:
            tb = self._ui.get("toolbar_main")
            act = self._ui.get("act_cancel")
            if not tb or not act:
                return
            btn = tb.widgetForAction(act)
            if hasattr(btn, "setStyleSheet"):
                btn.setEnabled(active)
                btn.setStyleSheet(self._BTN_STYLE_RED if active else self._BTN_STYLE_GREY)
        except Exception:
            pass

    def _set_image_cancel_active(self, active: bool):
        try:
            btn = self._ui.get("btn_cancel")
            if btn:
                btn.setEnabled(active)
                btn.setStyleSheet(self._BTN_STYLE_RED if active else self._BTN_STYLE_GREY)
            self._style_toolbar_cancel(active)
        except Exception:
            pass

    def _set_refine_cancel_active(self, active: bool):
        try:
            btn = self._ui.get("btn_refine_cancel")
            if btn:
                btn.setEnabled(active)
                btn.setStyleSheet(self._BTN_STYLE_RED if active else self._BTN_STYLE_GREY)
        except Exception:
            pass

    # ---- Refine flash helpers ----
    def _start_refine_flash(self):
        try:
            btn = self._ui.get("btn_refine")
            if not btn:
                return
            btn.setEnabled(True)
            btn.setStyleSheet(self._BTN_STYLE_GREEN)
            if getattr(self, "_refine_flash_timer", None) is None:
                self._refine_flash_timer = QtCore.QTimer(self)
                self._refine_flash_on = True
                def tick():
                    try:
                        self._refine_flash_on = not getattr(self, "_refine_flash_on", False)
                        if self._refine_flash_on:
                            btn.setStyleSheet(self._BTN_STYLE_GREEN)
                        else:
                            btn.setStyleSheet("QPushButton { background-color: #4caf50; color: black; font-weight: bold; }")
                    except Exception:
                        pass
                self._refine_flash_timer.timeout.connect(tick)  # type: ignore
            self._refine_flash_timer.start(550)
        except Exception:
            pass

    def _stop_refine_flash(self):
        try:
            if getattr(self, "_refine_flash_timer", None):
                self._refine_flash_timer.stop()
            btn = self._ui.get("btn_refine")
            if btn:
                # Keep enabled but solid green (or reset later as needed)
                btn.setStyleSheet(self._BTN_STYLE_GREEN)
        except Exception:
            pass
