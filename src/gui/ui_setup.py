from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Dict, Callable, Any
try:
    from PySide6 import QtWidgets as QtW, QtGui, QtCore
except ImportError:
    from PyQt5 import QtWidgets as QtW, QtGui, QtCore  # type: ignore
import torch; torch.cuda.empty_cache()
from src.modules.utils.telemetry import log_event  # type: ignore

@dataclass
class Services:
    logger: Optional[Any] = None
    settings: Optional[Any] = None
    model_manager: Optional[Any] = None

# Helper functions must be defined before apply_ui triggers builders
def _make_action(win, text: str, slot: Callable, shortcut: Optional[str],
                 tip: Optional[str], icon: Optional[str] = None):
    QActionClass = getattr(QtGui, "QAction", None) or getattr(QtW, "QAction")
    act = QActionClass(text, win)
    if icon: act.setIcon(QtGui.QIcon(icon))
    if shortcut: act.setShortcut(QtGui.QKeySequence(shortcut))
    if tip:
        act.setStatusTip(tip)
        act.setToolTip(f"{text} ({shortcut})" if shortcut else text)
    act.triggered.connect(slot)  # type: ignore
    win.addAction(act)
    return act

def _spin_box(value: int, minimum: int, maximum: int, step: int = 1) -> QtW.QSpinBox:
    sb = QtW.QSpinBox(); sb.setRange(minimum, maximum); sb.setValue(value); sb.setSingleStep(step); return sb

def _double_spin_box(value: float, minimum: float, maximum: float, step: float) -> QtW.QDoubleSpinBox:
    dsb = QtW.QDoubleSpinBox()
    dsb.setDecimals(2); dsb.setRange(minimum, maximum); dsb.setValue(value); dsb.setSingleStep(step)
    return dsb

def _hbox(widgets) -> QtW.QHBoxLayout:
    layout = QtW.QHBoxLayout()
    layout.setContentsMargins(0,0,0,0); layout.setSpacing(6)
    for w in widgets: layout.addWidget(w)
    return layout

def _labeled_group(label: str, widget: QtW.QWidget) -> QtW.QWidget:
    box = QtW.QWidget()
    v = QtW.QVBoxLayout(box); v.setContentsMargins(0, 0, 0, 0)
    lab = QtW.QLabel(label); lab.setAlignment(QtCore.Qt.AlignmentFlag.AlignHCenter)
    v.addWidget(lab); v.addWidget(widget)
    return box

# Status bar builder (used by apply_ui)
def _build_statusbar(win, services: Services) -> None:
    sb = QtW.QStatusBar()
    win.setStatusBar(sb)

    win._ui["status_vram"] = QtW.QLabel("VRAM: -")
    btn = QtW.QToolButton(); btn.setText("⟳"); btn.setToolTip("Refresh VRAM (Ctrl+Shift+V)")
    btn.setCursor(QtCore.Qt.CursorShape.PointingHandCursor)
    if hasattr(win, "on_show_vram"):
        btn.clicked.connect(win.on_show_vram)  # type: ignore
    win._ui["btn_vram_refresh"] = btn

    win._ui["status_msg"] = QtW.QLabel("Ready")

    def _mk_badge(text: str) -> QtW.QLabel:
        lab = QtW.QLabel(text)
        lab.setStyleSheet("QLabel { background-color: #000; color: #00e676; padding: 3px 10px; border-radius: 10px; font-weight: bold; }")
        return lab
    badge_cuda = _mk_badge("CUDA ENABLED"); badge_xf = _mk_badge("X-FORMERS ENABLED")
    badge_cuda.setVisible(False); badge_xf.setVisible(False)
    win._ui["badge_cuda"] = badge_cuda; win._ui["badge_xformers"] = badge_xf

    sb.addPermanentWidget(badge_cuda); sb.addPermanentWidget(badge_xf)
    sb.addPermanentWidget(win._ui["status_vram"]); sb.addPermanentWidget(btn)
    sb.addWidget(win._ui["status_msg"], 1)

    # Evaluate availability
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
    badge_cuda.setVisible(has_cuda); badge_xf.setVisible(has_xf)

def _apply_styles(win, qss_path: Optional[str]) -> None:
    if not qss_path:
        return
    try:
        from pathlib import Path
        p = Path(qss_path)
        if p.exists():
            win.setStyleSheet(p.read_text(encoding="utf-8"))
    except Exception:
        pass

# Gallery dock builder (used by docks aggregator)
def _build_gallery_dock(win, services: Services) -> None:
    dock = QtW.QDockWidget("Gallery", win)
    dock.setObjectName("GalleryDock")
    dock.setAllowedAreas(
        QtCore.Qt.DockWidgetArea.LeftDockWidgetArea
        | QtCore.Qt.DockWidgetArea.RightDockWidgetArea
    )
    dock.setMinimumWidth(240); dock.setMaximumWidth(480)

    tabs = QtW.QTabWidget()
    tabs.setTabPosition(QtW.QTabWidget.TabPosition.North)
    gallery = QtW.QListWidget(); gallery.setViewMode(QtW.QListView.ViewMode.IconMode)
    gallery.setIconSize(QtCore.QSize(96, 96)); gallery.setResizeMode(QtW.QListView.ResizeMode.Adjust)
    gallery.setMovement(QtW.QListView.Movement.Static); gallery.setUniformItemSizes(True); gallery.setSpacing(8)
    gallery.setWordWrap(False); gallery.setStyleSheet("QListWidget::item { text-align: center; }")
    fav = QtW.QListWidget(); fav.setViewMode(QtW.QListView.ViewMode.IconMode)
    fav.setIconSize(QtCore.QSize(96, 96)); fav.setResizeMode(QtW.QListView.ResizeMode.Adjust)
    fav.setMovement(QtW.QListView.Movement.Static); fav.setUniformItemSizes(True); fav.setSpacing(8)
    fav.setWordWrap(False); fav.setStyleSheet("QListWidget::item { text-align: center; }")

    if hasattr(win, "_on_gallery_item_clicked"): gallery.itemClicked.connect(win._on_gallery_item_clicked)  # type: ignore
    if hasattr(win, "_on_gallery_item_double_clicked"): gallery.itemDoubleClicked.connect(win._on_gallery_item_double_clicked)  # type: ignore
    if hasattr(win, "_on_fav_item_clicked"): fav.itemClicked.connect(win._on_fav_item_clicked)  # type: ignore
    if hasattr(win, "_on_fav_item_double_clicked"): fav.itemDoubleClicked.connect(win._on_fav_item_double_clicked)  # type: ignore

    tabs.addTab(gallery, "Gallery"); tabs.addTab(fav, "Favourites")
    dock.setWidget(tabs)
    win.addDockWidget(QtCore.Qt.DockWidgetArea.RightDockWidgetArea, dock)
    win._ui["gallery_dock"] = dock; win._ui["gallery_tabs"] = tabs
    win._ui["gallery_widget"] = gallery; win._ui["fav_widget"] = fav

# Docks aggregator (Log + Generation + Refine + Gallery)
def _build_docks(win, services: Services) -> None:
    # Log dock
    dock_log = QtW.QDockWidget("Log", win); dock_log.setObjectName("LogDock")
    txt = QtW.QPlainTextEdit(); txt.setReadOnly(True)
    dock_log.setWidget(txt); win.addDockWidget(QtCore.Qt.DockWidgetArea.BottomDockWidgetArea, dock_log)
    win._ui["dock_log"] = dock_log; win._ui["log_edit"] = txt
    # Generation / Refine / Gallery
    _build_generation_dock(win, services)
    _build_refine_dock(win, services)
    _build_gallery_dock(win, services)

def apply_ui(win: QtW.QMainWindow, services: Services) -> None:
    # Avoid attribute type annotation here for compatibility with some Python parsers
    win._ui = {}  # type: Dict[str, Any]
    _build_actions(win, services)
    _build_menus(win, services)
    _build_toolbars(win, services)
    # Build docks before central so Generation controls exist for wiring
    _build_docks(win, services)
    _build_central(win, services)
    _build_statusbar(win, services)
    _apply_styles(win, qss_path="src/gui/resources/app.qss")

    # Defer locked width restore until after MainWindow restores geometry/state
    QtCore.QTimer.singleShot(0, lambda: _restore_left_dock_widths(win))

def _make_action(win, text: str, slot: Callable, shortcut: Optional[str],
                 tip: Optional[str], icon: Optional[str] = None):
    QActionClass = getattr(QtGui, "QAction", None) or getattr(QtW, "QAction")
    act = QActionClass(text, win)
    if icon: act.setIcon(QtGui.QIcon(icon))
    if shortcut: act.setShortcut(QtGui.QKeySequence(shortcut))
    if tip:
        act.setStatusTip(tip)
        act.setToolTip(f"{text} ({shortcut})" if shortcut else text)
    act.triggered.connect(slot)  # type: ignore
    win.addAction(act)
    return act

def _build_actions(win, services: Services) -> None:
    def mk(text, slot, shortcut=None, tip=None, icon=None):
        return _make_action(win, text=text, slot=slot, shortcut=shortcut, tip=tip, icon=icon)

    spec = [
        ("&Open Models Dir", "on_open_models_dir", "act_open_models", "Ctrl+M", "Open base models folder"),
        ("&Generate Image", "on_generate", "act_generate", "Ctrl+G", "Generate image(s)"),
        ("Generate &Video", "on_generate_video", "act_generate_video", None, "Generate video"),
        ("&Randomize Seed", "on_randomize_seed", "act_random_seed", "Ctrl+Shift+R", "Randomize seed value"),
        ("&Refine", "on_refine", "act_refine", "Ctrl+R", "Refine last image"),
        ("Se&ttings", "on_open_settings", "act_settings", "Ctrl+,", "Open application settings"),
        ("&Quit", "close", "act_quit", "Ctrl+Q", "Exit application"),
        ("Clear &Log", "on_clear_log", "act_clear_log", None, "Clear log panel"),
        ("Show &VRAM", "on_show_vram", "act_show_vram", "Ctrl+Shift+V", "Display VRAM usage"),
        ("Toggle &Theme", "on_toggle_theme", "act_toggle_dark", "Ctrl+T", "Toggle light/dark theme"),
        ("&Save Image", "on_save_image", "act_save_image", "Ctrl+S", "Save current image / frame"),
        ("Save Image &As...", "on_save_image_as", "act_save_image_as", "Ctrl+Shift+S", "Save image/frame as"),
        ("Save &Video", "on_save_video", "act_save_video", None, "Quick save video"),
        ("Save Video A&s...", "on_save_video_as", "act_save_video_as", None, "Save video with format selection"),
        ("Set &Output Dir...", "on_set_output_dir", "act_set_output_dir", None, "Choose output folder"),
        ("&Cancel", "on_cancel_generate", "act_cancel", "Esc", "Cancel active generation"),
        ("&Upscale Last Image (x4)", "on_upscale_last", "act_upscale", "Ctrl+U", "Upscale last image via RealESRGAN"),
        ("Release &VRAM (GPU)", "on_release_vram", "act_release_vram", None, "Move pipeline to CPU & free GPU memory"),
        ("Full Release (&RAM)", "on_release_vram_full", "act_release_vram_full", None, "Drop pipeline from RAM + GPU"),
        ("Cache &Info", "on_cache_info", "act_cache_info", None, "Show pipeline disk cache statistics"),
        ("&Purge Cache", "on_cache_purge", "act_cache_purge", None, "Delete all cached pipelines"),
        ("Auto &Release VRAM", "on_toggle_auto_release", "act_toggle_auto_release", None, "Toggle idle auto VRAM release"),
        ("Open &Cache Dir", "on_open_cache_dir", "act_open_cache_dir", None, "Open pipeline disk cache folder"),
        ("Show &Gallery", "on_toggle_gallery", "act_toggle_gallery", None, "Show/Hide gallery dock"),
    ]
    for label, attr, key, shortcut, tip in spec:
        if hasattr(win, attr):
            act = mk(label, getattr(win, attr), shortcut, tip)
            win._ui[key] = act
            if key == "act_upscale":
                act.setEnabled(False)

def _build_menus(win, services: Services) -> None:
    mb = win.menuBar()
    file_menu = mb.addMenu("&File")
    for key in ("act_open_models","act_settings"):
        if key in win._ui:
            file_menu.addAction(win._ui[key])
    file_menu.addSeparator()
    for key in ("act_save_image","act_save_image_as","act_save_video","act_save_video_as","act_set_output_dir"):
        if key in win._ui:
            file_menu.addAction(win._ui[key])
    file_menu.addSeparator()
    if "act_quit" in win._ui:
        file_menu.addAction(win._ui["act_quit"])

    gen_menu = mb.addMenu("&Generation")
    for key in ("act_generate","act_generate_video","act_refine"):
        if key in win._ui:
            gen_menu.addAction(win._ui[key])
    gen_menu.addSeparator()
    if "act_cancel" in win._ui:
        gen_menu.addAction(win._ui["act_cancel"])
    gen_menu.addSeparator()
    if "act_show_vram" in win._ui: gen_menu.addAction(win._ui["act_show_vram"])
    if "act_release_vram" in win._ui: gen_menu.addAction(win._ui["act_release_vram"])
    if "act_release_vram_full" in win._ui: gen_menu.addAction(win._ui["act_release_vram_full"])
    if any(k in win._ui for k in ("act_cache_info","act_cache_purge","act_toggle_auto_release","act_open_cache_dir")):
        gen_menu.addSeparator()
    if "act_cache_info" in win._ui: gen_menu.addAction(win._ui["act_cache_info"])
    if "act_cache_purge" in win._ui: gen_menu.addAction(win._ui["act_cache_purge"])
    if "act_open_cache_dir" in win._ui: gen_menu.addAction(win._ui["act_open_cache_dir"])
    if "act_toggle_auto_release" in win._ui: gen_menu.addAction(win._ui["act_toggle_auto_release"])

    view_menu = mb.addMenu("&View")
    if "act_toggle_dark" in win._ui: view_menu.addAction(win._ui["act_toggle_dark"])
    if "act_clear_log" in win._ui: view_menu.addAction(win._ui["act_clear_log"])
    if "act_toggle_gallery" in win._ui: view_menu.addAction(win._ui["act_toggle_gallery"])
    help_menu = mb.addMenu("&Help")

    win._ui.update(menu_file=file_menu, menu_generation=gen_menu,
                   menu_view=view_menu, menu_help=help_menu)

def _build_toolbars(win, services: Services) -> None:
    tb = win.addToolBar("Main")
    tb.setObjectName("MainToolbar")
    # LOAD MODEL button (green, bold) first
    load_btn = QtW.QToolButton()
    load_btn.setText("LOAD MODEL")
    f = load_btn.font(); f.setBold(True); load_btn.setFont(f)
    load_btn.setStyleSheet(
        "QToolButton { background-color: #2e7d32; color: black; padding: 6px 14px; font-weight: bold; border-radius: 12px; }"
    )
    win._ui["btn_load_model"] = load_btn
    if hasattr(win, "on_load_model"):
        load_btn.clicked.connect(win.on_load_model)  # type: ignore
    else:
        load_btn.setEnabled(False)
        load_btn.setToolTip("Model load handler unavailable")
    tb.addWidget(load_btn)

    # Then model dropdown
    model_combo = QtW.QComboBox()
    model_combo.setMinimumWidth(260)
    model_combo.setStyleSheet(
        "QComboBox { background-color: #111; color: #fff; font-weight: bold; padding: 4px; }"
        "QAbstractItemView { background-color: #111; color: #fff; selection-background-color: #2e7d32; selection-color: black; }"
    )
    win._ui["model_combo"] = model_combo
    tb.addWidget(model_combo)

    # Finally, Cancel action
    if "act_cancel" in win._ui:
        tb.addAction(win._ui["act_cancel"])
    # Pipeline cache checkbox on toolbar (moved from bottom row)
    cache_chk_tb = QtW.QCheckBox("Use pipeline cache")
    cache_chk_tb.setObjectName("chk_pipeline_cache_tb")
    win._ui["pipeline_cache_chk"] = cache_chk_tb
    tb.addWidget(cache_chk_tb)

    win._ui["toolbar_main"] = tb

def _build_central(win: QtW.QMainWindow, services: Services) -> None:
    central = QtW.QWidget()
    layout = QtW.QVBoxLayout(central)
    layout.setContentsMargins(8, 8, 8, 8)
    layout.setSpacing(6)

    form = QtW.QFormLayout()
    form.setLabelAlignment(QtCore.Qt.AlignmentFlag.AlignRight)

    # Prompt/Negative
    win._ui["prompt_edit"] = QtW.QPlainTextEdit()
    win._ui["negative_edit"] = QtW.QPlainTextEdit()
    form.addRow("Prompt:", win._ui["prompt_edit"])
    form.addRow("Negative:", win._ui["negative_edit"])

    # Video row
    win._ui["video_frames_spin"] = _spin_box(16, 4, 1024, 4)
    win._ui["video_fps_spin"] = _spin_box(8, 1, 60, 1)
    win._ui["video_preset_combo"] = QtW.QComboBox()
    win._ui["video_preset_combo"].addItems([
        "Custom","512x512","640x360","768x432","960x540","1024x576","1280x720","1920x1080"
    ])
    video_row_container = QtW.QWidget()
    vlay = QtW.QHBoxLayout(video_row_container)
    vlay.setContentsMargins(0,0,0,0); vlay.setSpacing(6)
    vlay.addWidget(_labeled_group("Frames", win._ui["video_frames_spin"]))
    vlay.addWidget(_labeled_group("FPS", win._ui["video_fps_spin"]))
    vlay.addWidget(_labeled_group("Preset", win._ui["video_preset_combo"]))
    vlay.addStretch(1)
    win._ui["video_row_container"] = video_row_container
    form.addRow("Video:", video_row_container)

    # Upscaler row
    upscaler_row = _hbox([])
    upscaler_label = QtW.QLabel("Upscaler:")
    upscaler_combo = QtW.QComboBox()
    upscaler_combo.setMinimumWidth(220)
    win._ui["upscaler_combo"] = upscaler_combo
    upscaler_combo.addItem("None")
    btn_upscale = QtW.QPushButton("Upscale")
    btn_upscale.setEnabled(False)
    win._ui["btn_upscale"] = btn_upscale
    btn_upload = QtW.QPushButton("Upload Image")
    win._ui["btn_upload"] = btn_upload
    upscaler_row.addWidget(upscaler_label)
    upscaler_row.addWidget(upscaler_combo)
    upscaler_row.addWidget(btn_upscale)
    upscaler_row.addWidget(btn_upload)
    upscaler_row.addStretch(1)
    layout.addLayout(upscaler_row)

    # Add the form (Prompt/Negative/Video)
    layout.addLayout(form)

    # Preview
    win._ui["preview_label"] = QtW.QLabel("Preview")
    win._ui["preview_label"].setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
    win._ui["preview_label"].setMinimumHeight(240)
    win._ui["preview_label"].setFrameShape(QtW.QFrame.Shape.StyledPanel)
    # Container for overlay
    preview_container = QtW.QWidget()
    pv_lay = QtW.QStackedLayout(preview_container)
    pv_lay.setContentsMargins(0,0,0,0)
    pv_lay.addWidget(win._ui["preview_label"])  # base layer
    # Overlay star button (top-right)
    star = QtW.QToolButton(preview_container)
    star.setText("☆")
    star.setToolTip("Add to favourites")
    star.setCheckable(True)
    star.setAutoRaise(True)
    star.setStyleSheet("QToolButton { background: rgba(0,0,0,0.35); color: #ffd54f; border-radius: 10px; padding: 4px 8px; }")
    try:
        if hasattr(win, "_on_toggle_favourite"):
            star.clicked.connect(win._on_toggle_favourite)  # type: ignore
        else:
            star.clicked.connect(getattr(win, "_on_toggle_favourite", lambda: None))  # type: ignore
    except Exception:
        pass
    win._ui["preview_star_btn"] = star
    # add the preview container to central and position star on resize
    layout.addWidget(preview_container, 1)
    def _place_star():
        try:
            r = win._ui["preview_label"].geometry()
            x = r.right() - 32
            y = r.top() + 8
            star.move(max(0, x), max(0, y))
            star.raise_()
        except Exception:
            pass
    preview_container.resizeEvent = lambda e: (_place_star(), QtW.QWidget.resizeEvent(preview_container, e))  # type: ignore
    _place_star()

    # Bottom row: Save/Flags (Refine controls live in the dock)
    btn_row = _hbox([])
    win._ui["btn_save_image"] = QtW.QPushButton("Save")
    win._ui["btn_save_image_as"] = QtW.QPushButton("Save As...")
    win._ui["btn_save_video"] = QtW.QPushButton("Save Video")
    win._ui["btn_save_video_as"] = QtW.QPushButton("Save Video As...")
    btn_row.addWidget(win._ui["btn_save_image"])
    btn_row.addWidget(win._ui["btn_save_image_as"])
    btn_row.addWidget(win._ui["btn_save_video"])
    btn_row.addWidget(win._ui["btn_save_video_as"])
    # Flags
    remember_chk = QtW.QCheckBox("Remember save location"); win._ui["remember_save_chk"] = remember_chk
    btn_row.addWidget(remember_chk)
    auto_gallery_chk = QtW.QCheckBox("Auto save to gallery"); win._ui["auto_gallery_chk"] = auto_gallery_chk
    btn_row.addWidget(auto_gallery_chk)
    btn_row.addStretch(1)
    layout.addLayout(btn_row)

    # Precision/Turbo Decode moved into Generation dock

    win.setCentralWidget(central)

    # Wire core buttons (save buttons; refine wired in dock)
    if hasattr(win, "on_upscale"):
        win._ui["btn_upscale"].clicked.connect(win.on_upscale)  # type: ignore
    else:
        win._ui["btn_upscale"].setEnabled(False)
    if hasattr(win, "on_upload_image"):
        win._ui["btn_upload"].clicked.connect(win.on_upload_image)  # type: ignore
    else:
        win._ui["btn_upload"].setEnabled(True)

    if hasattr(win, "on_save_image"):
        win._ui["btn_save_image"].clicked.connect(win.on_save_image)  # type: ignore
    if hasattr(win, "on_save_image_as"):
        win._ui["btn_save_image_as"].clicked.connect(win.on_save_image_as)  # type: ignore
    if hasattr(win, "on_save_video"):
        win._ui["btn_save_video"].clicked.connect(win.on_save_video)  # type: ignore
    if hasattr(win, "on_save_video_as"):
        win._ui["btn_save_video_as"].clicked.connect(win.on_save_video_as)  # type: ignore
    # Star toggle from overlay
    if hasattr(win, "_on_toggle_favourite") and "preview_star_btn" in win._ui:
        win._ui["preview_star_btn"].clicked.connect(win._on_toggle_favourite)  # type: ignore

    # Anatomy Guard hooks are wired after Generation dock is built to avoid deleted object issues

    # Video handlers (optional; width/height live in dock)
    w_spin = win._ui.get("width_spin")
    h_spin = win._ui.get("height_spin")
    if hasattr(win, "on_video_preset_changed"):
        win._ui["video_preset_combo"].currentTextChanged.connect(win.on_video_preset_changed)  # type: ignore
    if hasattr(win, "on_video_dims_manual_changed") and w_spin and h_spin:
        w_spin.valueChanged.connect(win.on_video_dims_manual_changed)   # type: ignore
        h_spin.valueChanged.connect(win.on_video_dims_manual_changed)   # type: ignore
def _install_headerless_titlebar(dock: QtW.QDockWidget, grip_height: int = 8) -> None:
    """
    Replace the dock's title bar with a thin, transparent grip so the default
    white title text is not shown, while still allowing dragging/re-docking.
    """
    try:
        grip = QtW.QWidget()
        grip.setMinimumHeight(max(1, int(grip_height)))
        grip.setMaximumHeight(max(1, int(grip_height)))
        grip.setStyleSheet("background: transparent; margin:0; padding:0;")
        dock.setTitleBarWidget(grip)
    except Exception:
        # Fallback: hide the title text via stylesheet if replacement fails
        try:
            name = dock.objectName() or ""
            dock.setStyleSheet(f"QDockWidget#{name}::title {{ color: rgba(0,0,0,0); }}")
        except Exception:
            pass

# Lightweight shim so calls earlier in the module can resolve; full implementation is provided below.
def _install_lock_titlebar(dock: QtW.QDockWidget, win: QtW.QMainWindow, key_prefix: str, grip_height: int = 14) -> None:
    try:
        # Fallback to headerless if enhanced titlebar not yet available
        _install_headerless_titlebar(dock, grip_height=max(8, int(grip_height)))
    except Exception:
        pass

def _build_generation_dock(win, services: Services) -> None:
    """
    Dockable 'Generation' panel.
    - Left/Right: compact vertical stack with centered headers and full-width controls.
    - Top/Bottom/Floating: wide grid (four columns).
    """
    # Create controls if missing
    def ensure_controls():
        ui = win._ui
        def need(k, ctor):
            if k not in ui:
                ui[k] = ctor()
        need("width_spin",  lambda: _spin_box(1280, 64, 4096, 8))
        need("height_spin", lambda: _spin_box(720, 64, 4096, 8))
        need("steps_spin",  lambda: _spin_box(30, 1, 200))
        need("cfg_spin",    lambda: _double_spin_box(7.5, 1.0, 30.0, 0.1))
        need("seed_spin",   lambda: _spin_box(0, 0, 2 ** 31 - 1))
        need("batch_spin",  lambda: _spin_box(1, 1, 64))

        def _mk_sampler():
            cb = QtW.QComboBox()
            cb.addItems(["euler_a", "ddim", "dpm++", "dpm-sde"])
            return cb
        need("sampler_combo", _mk_sampler)

        need("seed_auto_chk", lambda: QtW.QCheckBox("Auto Rand"))

        def _mk_anat():
            c = QtW.QCheckBox("Anatomy Guard")
            c.setChecked(True)
            return c
        need("anatomy_guard_chk", _mk_anat)

        need("btn_apply_anatomy_guard", lambda: QtW.QPushButton("Apply Anatomy Guard"))
        need("btn_generate",            lambda: QtW.QPushButton("GENERATE"))
        need("btn_cancel",              lambda: QtW.QPushButton("CANCEL"))

        # Force bold caps for Generate/Cancel buttons
        try:
            for bk in ("btn_generate", "btn_cancel"):
                b = ui[bk]
                b.setText("GENERATE" if bk == "btn_generate" else "CANCEL")
                f = b.font(); f.setBold(True); b.setFont(f)
        except Exception:
            pass

        # NEW: Precision + Turbo Decode combos (moved into dock)
        def _mk_precision():
            cb = QtW.QComboBox()
            cb.addItems(["FP16", "FP32"])
            return cb
        def _mk_turbo_dec():
            cb = QtW.QComboBox()
            cb.addItems(["FP16", "FP32"])
            return cb
        need("precision_dropdown", _mk_precision)
        need("turbo_decode_dropdown", _mk_turbo_dec)

        # Defaults for buttons
        ui["btn_cancel"].setEnabled(False)
        ui["btn_generate"].setVisible(True)

    ensure_controls()

    # Helpers to tune size policies per layout mode
    def _expand_full_width(*widgets: QtW.QWidget):
        for w in widgets:
            sp = w.sizePolicy()
            sp.setHorizontalPolicy(QtW.QSizePolicy.Policy.Expanding)
            w.setSizePolicy(sp)
            w.setMinimumWidth(0)
            w.setMaximumWidth(16777215)  # QWIDGETSIZE_MAX

    def _compact_controls_mode():
        # Full-width controls for compact vertical mode
        ui = win._ui
        _expand_full_width(
            ui["width_spin"], ui["height_spin"], ui["steps_spin"], ui["cfg_spin"],
            ui["seed_spin"], ui["sampler_combo"], ui["batch_spin"],
            ui["precision_dropdown"], ui["turbo_decode_dropdown"],
            ui["btn_generate"], ui["btn_cancel"]
        )

    def _wide_controls_mode():
        # Reasonable caps in wide (grid) mode to avoid gigantic widgets
        ui = win._ui
        def _limit(w: QtW.QWidget, maxw: int):
            w.setMaximumWidth(maxw)
            sp = w.sizePolicy()
            sp.setHorizontalPolicy(QtW.QSizePolicy.Policy.Maximum)
            w.setSizePolicy(sp)
        for key in ("width_spin","height_spin","steps_spin","cfg_spin","seed_spin","batch_spin","sampler_combo","precision_dropdown","turbo_decode_dropdown"):
            _limit(ui[key], 160)
        _limit(ui["btn_generate"], 140)
        _limit(ui["btn_cancel"], 140)

    # Build Image tab content (stacked vertically, centered with side-by-side rows where requested)
    image_page = QtW.QWidget()
    v = QtW.QVBoxLayout(image_page)
    v.setContentsMargins(12, 12, 12, 12)
    v.setSpacing(10)

    def header(text: str) -> QtW.QLabel:
        lab = QtW.QLabel(text)
        f = lab.font(); f.setBold(True); lab.setFont(f)
        lab.setAlignment(QtCore.Qt.AlignmentFlag.AlignHCenter)
        lab.setStyleSheet("color:#2e7d32; font-weight:bold;")
        return lab

    def center_row_pair(left: QtW.QWidget, right: QtW.QWidget) -> QtW.QWidget:
        row = QtW.QWidget(); h = QtW.QHBoxLayout(row)
        h.setContentsMargins(0,0,0,0); h.setSpacing(12)
        h.addStretch(1)
        h.addWidget(left)
        h.addWidget(right)
        h.addStretch(1)
        return row

    def labeled_vertical(label: str, inner: QtW.QWidget) -> QtW.QWidget:
        box = QtW.QWidget(); lay = QtW.QVBoxLayout(box)
        lay.setContentsMargins(0,0,0,0); lay.setSpacing(4)
        cap = QtW.QLabel(label); cap.setAlignment(QtCore.Qt.AlignmentFlag.AlignHCenter)
        lay.addWidget(cap); lay.addWidget(inner)
        return box

    v.addWidget(header("Image Generation Controls"))

    # 1) Width and Height side by side
    w_box = labeled_vertical("Width", win._ui["width_spin"])
    h_box = labeled_vertical("Height", win._ui["height_spin"])
    v.addWidget(center_row_pair(w_box, h_box))

    # 2) Steps and CFG side by side with sliders
    # Steps
    steps_wrap = QtW.QWidget(); sw_lay = QtW.QVBoxLayout(steps_wrap)
    sw_lay.setContentsMargins(0,0,0,0); sw_lay.setSpacing(4)
    steps_spin = win._ui["steps_spin"]
    steps_slider = QtW.QSlider(QtCore.Qt.Orientation.Horizontal)
    steps_slider.setRange(steps_spin.minimum(), steps_spin.maximum())
    steps_slider.setSingleStep(1); steps_slider.setPageStep(5); steps_slider.setValue(steps_spin.value())
    steps_spin.valueChanged.connect(steps_slider.setValue)  # type: ignore
    steps_slider.valueChanged.connect(steps_spin.setValue)  # type: ignore
    sw_lay.addWidget(steps_spin)
    sw_lay.addWidget(steps_slider)
    steps_box = labeled_vertical("Steps", steps_wrap)

    # CFG (map 1.0-30.0 step 0.1 to slider 10-300)
    cfg_wrap = QtW.QWidget(); cw_lay = QtW.QVBoxLayout(cfg_wrap)
    cw_lay.setContentsMargins(0,0,0,0); cw_lay.setSpacing(4)
    cfg_spin = win._ui["cfg_spin"]
    cfg_slider = QtW.QSlider(QtCore.Qt.Orientation.Horizontal)
    cfg_slider.setRange(int(cfg_spin.minimum()*10), int(cfg_spin.maximum()*10))
    cfg_slider.setSingleStep(1); cfg_slider.setPageStep(5); cfg_slider.setValue(int(cfg_spin.value()*10))
    def _cfg_spin_to_slider(v: float): cfg_slider.setValue(int(round(float(v)*10)))
    def _cfg_slider_to_spin(iv: int): cfg_spin.setValue(float(iv)/10.0)
    cfg_spin.valueChanged.connect(_cfg_spin_to_slider)     # type: ignore
    cfg_slider.valueChanged.connect(_cfg_slider_to_spin)   # type: ignore
    cw_lay.addWidget(cfg_spin)
    cw_lay.addWidget(cfg_slider)
    cfg_box = labeled_vertical("CFG Scale", cfg_wrap)

    v.addWidget(center_row_pair(steps_box, cfg_box))

    # 3) Seed and Batch side by side (with Auto Rand next to Seed)
    seed_inner = QtW.QWidget(); si_lay = QtW.QHBoxLayout(seed_inner)
    si_lay.setContentsMargins(0,0,0,0); si_lay.setSpacing(6)
    si_lay.addWidget(win._ui["seed_spin"]); si_lay.addWidget(win._ui["seed_auto_chk"])
    seed_box = labeled_vertical("Seed", seed_inner)
    batch_box = labeled_vertical("Batch", win._ui["batch_spin"]) 
    v.addWidget(center_row_pair(seed_box, batch_box))

    # 4) Sampler (full width centered)
    v.addWidget(header("Sampler"))
    samp_row = QtW.QWidget(); sr = QtW.QHBoxLayout(samp_row); sr.setContentsMargins(0,0,0,0); sr.setSpacing(8)
    sr.addStretch(1); sr.addWidget(win._ui["sampler_combo"]); sr.addStretch(1)
    v.addWidget(samp_row)

    # 5) Anatomy Guard (checkbox centered; keep Apply button if present)
    v.addWidget(header("Anatomy Guard"))
    anat_row = QtW.QWidget(); a_h = QtW.QHBoxLayout(anat_row); a_h.setContentsMargins(0,0,0,0); a_h.setSpacing(8)
    a_h.addStretch(1); a_h.addWidget(win._ui["anatomy_guard_chk"])
    if "btn_apply_anatomy_guard" in win._ui:
        a_h.addWidget(win._ui["btn_apply_anatomy_guard"])
    a_h.addStretch(1)
    v.addWidget(anat_row)

    # 6) Precision and Turbo Decode side by side
    prec_box = labeled_vertical("Precision", win._ui["precision_dropdown"])
    turbo_box = labeled_vertical("Turbo Decode", win._ui["turbo_decode_dropdown"])
    v.addWidget(center_row_pair(prec_box, turbo_box))

    # 7) Generate and Cancel side by side
    btns = QtW.QWidget(); b_h = QtW.QHBoxLayout(btns)
    b_h.setContentsMargins(0,0,0,0); b_h.setSpacing(8)
    b_h.addStretch(1); b_h.addWidget(win._ui["btn_generate"]); b_h.addWidget(win._ui["btn_cancel"]); b_h.addStretch(1)
    v.addWidget(btns)
    v.addStretch(1)

    # Build tabs and generation dock
    video_page = QtW.QWidget()
    vlay = QtW.QVBoxLayout(video_page)
    vcap = QtW.QLabel("Video Controls (Coming soon)")
    vf = vcap.font(); vf.setBold(True); vcap.setFont(vf)
    vcap.setAlignment(QtCore.Qt.AlignmentFlag.AlignHCenter)
    vlay.addWidget(vcap); vlay.addStretch(1)

    tabs = QtW.QTabWidget()
    tabs.addTab(image_page, "Image")
    tabs.addTab(video_page, "Video")

    dock = QtW.QDockWidget("Image Generation Controls", win)
    dock.setObjectName("GenerationDock")
    dock.setWidget(tabs)
    dock.setAllowedAreas(
        QtCore.Qt.DockWidgetArea.LeftDockWidgetArea
        | QtCore.Qt.DockWidgetArea.RightDockWidgetArea
        | QtCore.Qt.DockWidgetArea.TopDockWidgetArea
        | QtCore.Qt.DockWidgetArea.BottomDockWidgetArea
    )
    dock.setMinimumWidth(240)
    dock.setMaximumWidth(480)
    _install_lock_titlebar(dock, win, "gen_dock", grip_height=14)

    win.addDockWidget(QtCore.Qt.DockWidgetArea.LeftDockWidgetArea, dock)
    win._ui["dock_generation"] = dock

    # No dynamic reflow; tabs manage layout consistently

    # Safe wiring for Anatomy Guard controls (after widgets are parented inside dock)
    try:
        btn_apply_anat = win._ui.get("btn_apply_anatomy_guard")
        if hasattr(win, "on_apply_anatomy_guard") and isinstance(btn_apply_anat, QtW.QPushButton):
            btn_apply_anat.clicked.connect(win.on_apply_anatomy_guard)  # type: ignore
        elif isinstance(btn_apply_anat, QtW.QPushButton):
            btn_apply_anat.setEnabled(False)
        anat_chk = win._ui.get("anatomy_guard_chk")
        if hasattr(win, "on_toggle_anatomy_guard") and isinstance(anat_chk, QtW.QCheckBox):
            anat_chk.toggled.connect(win.on_toggle_anatomy_guard)  # type: ignore
    except Exception:
        pass

def _build_refine_dock(win, services: Services) -> None:
    """
    Dockable 'Refine' panel on the left, stacked below Generation.
    Controls: Refine Preset (combo), Auto refine (checkbox), Refine button.
    Layout: centered headers, full-width controls stacked vertically.
    """
    # Ensure controls exist once
    ui = win._ui
    if "btn_refine" not in ui:
        ui["btn_refine"] = QtW.QPushButton("REFINE")
    else:
        try:
            ui["btn_refine"].setText("REFINE"); f = ui["btn_refine"].font(); f.setBold(True); ui["btn_refine"].setFont(f)
        except Exception:
            pass
    # NEW: dedicated Cancel button for refine
    if "btn_refine_cancel" not in ui:
        ui["btn_refine_cancel"] = QtW.QPushButton("CANCEL")
    else:
        try:
            ui["btn_refine_cancel"].setText("CANCEL"); f = ui["btn_refine_cancel"].font(); f.setBold(True); ui["btn_refine_cancel"].setFont(f)
        except Exception:
            pass

    # Ensure bold/caps even if newly created
    try:
        for bk in ("btn_refine", "btn_refine_cancel"):
            b = ui[bk]
            b.setText("REFINE" if bk == "btn_refine" else "CANCEL")
            f = b.font(); f.setBold(True); b.setFont(f)
    except Exception:
        pass

    if "auto_refine_chk" not in ui:
        ui["auto_refine_chk"] = QtW.QCheckBox("Auto refine")
    if "refine_preset_combo" not in ui:
        ui["refine_preset_combo"] = QtW.QComboBox()

    # Populate presets from refiner module (refresh)
    names = ["balanced"]
    try:
        from src.modules.refiner_module import SDXL_REFINER_PRESETS
        if isinstance(SDXL_REFINER_PRESETS, dict) and SDXL_REFINER_PRESETS:
            names = list(SDXL_REFINER_PRESETS.keys())
    except Exception:
        pass
    combo: QtW.QComboBox = ui["refine_preset_combo"]  # type: ignore
    try:
        sel_text = combo.currentText() if combo.count() > 0 else ""
        combo.clear()
        combo.addItems(names)
        # Restore selection if possible
        if sel_text in names:
            combo.setCurrentText(sel_text)
    except Exception:
        pass

    # Build content container for the dock
    cont = QtW.QWidget()
    cont.setObjectName("RefineDockBody")
    cont.setStyleSheet("QWidget#RefineDockBody { border: 1px solid #424242; }")
    layout = QtW.QVBoxLayout(cont)
    layout.setContentsMargins(8, 8, 8, 8)
    layout.setSpacing(8)
    win._ui["refine_dock_body"] = cont

    def header(text: str) -> QtW.QLabel:
        lab = QtW.QLabel(text)
        f = lab.font(); f.setBold(True); lab.setFont(f)
        lab.setAlignment(QtCore.Qt.AlignmentFlag.AlignHCenter)
        lab.setStyleSheet("color:#2e7d32; font-weight:bold;")
        return lab

    # Layout (centered headers, full-width controls)
    layout.addWidget(header("Refinement Controls"))
    layout.addWidget(header("Refine Preset"))
    layout.addWidget(ui["refine_preset_combo"])

    # Auto Refine
    layout.addWidget(header("Auto Refine"))
    auto_refine_row = QtW.QWidget()
    ar_layout = QtW.QHBoxLayout(auto_refine_row)
    ar_layout.setContentsMargins(0,0,0,0); ar_layout.setSpacing(8)
    ar_layout.addWidget(ui["auto_refine_chk"])
    ar_layout.addWidget(ui["btn_refine_cancel"])
    ar_layout.addStretch(1)
    layout.addWidget(auto_refine_row)

    # REFINE + CANCEL buttons (side-by-side, centered)
    row_btns = QtW.QWidget(); rb = QtW.QHBoxLayout(row_btns)
    rb.setContentsMargins(0,0,0,0); rb.setSpacing(8)
    rb.addStretch(1); rb.addWidget(ui["btn_refine"]); rb.addWidget(ui["btn_refine_cancel"]); rb.addStretch(1)
    layout.addWidget(row_btns)

    # Comfort spacing (bottom)
    layout.addStretch(1)

    # Create the actual dock and insert into the MainWindow
    dock = QtW.QDockWidget("Refinement Controls", win)
    dock.setObjectName("RefineDock")
    dock.setAllowedAreas(
        QtCore.Qt.DockWidgetArea.LeftDockWidgetArea
        | QtCore.Qt.DockWidgetArea.RightDockWidgetArea
    )
    dock.setMinimumWidth(240)
    dock.setMaximumWidth(480)
    dock.setWidget(cont)
    _install_lock_titlebar(dock, win, "refine_dock", grip_height=14)
    win.addDockWidget(QtCore.Qt.DockWidgetArea.LeftDockWidgetArea, dock)
    win._ui["dock_refine"] = dock

    # Place under Generation dock if present
    gen_dock = win._ui.get("dock_generation")
    if gen_dock:
        with QtCore.QSignalBlocker(win):
            try:
                win.splitDockWidget(gen_dock, dock, QtCore.Qt.Orientation.Vertical)
            except Exception:
                pass

    # Wire buttons
    if hasattr(win, "on_refine"):
        ui["btn_refine"].clicked.connect(win.on_refine)  # type: ignore
    if hasattr(win, "on_cancel_refine"):
        ui["btn_refine_cancel"].clicked.connect(win.on_cancel_refine)  # type: ignore

    # Auto Refine + Fast Refiner checkboxes row
    fast_row = QtW.QWidget(); fr_h = QtW.QHBoxLayout(fast_row)
    fr_h.setContentsMargins(0,0,0,0); fr_h.setSpacing(6)
    fr_h.addStretch(1)
    # Style important checkboxes green/red
    for cb in (ui.get("auto_refine_chk"), ui.get("fast_refine_chk", QtW.QCheckBox("Fast Refiner"))):
        if isinstance(cb, QtW.QCheckBox):
            cb.setStyleSheet(
                "QCheckBox::indicator { width: 18px; height: 18px; border-radius: 3px; border: 1px solid #616161; }"
                "QCheckBox::indicator:unchecked { background-color: #c62828; }"
                "QCheckBox::indicator:checked { background-color: #2e7d32; }"
            )
    if "fast_refine_chk" not in ui:
        ui["fast_refine_chk"] = QtW.QCheckBox("Fast Refiner")
    fr_h.addWidget(ui["auto_refine_chk"]) ; fr_h.addWidget(ui["fast_refine_chk"]) ; fr_h.addStretch(1)
    layout.addWidget(fast_row)
    layout.addStretch(1)

    # Enable refine button if a preset exists
    try:
        ui["btn_refine"].setEnabled(combo.currentText() != "")
    except Exception:
        pass

def _restore_left_dock_widths(win: QtW.QMainWindow) -> None:
    # Restore widths for generation/refine docks if saved
    try:
        from src.modules.config_store import load_gui_config
        cfg = load_gui_config() or {}
        for key in ("gen_dock", "refine_dock"):
            width = cfg.get(f"{key}_width")
            locked = cfg.get(f"{key}_locked", False)
            dock = win._ui.get("dock_generation" if key=="gen_dock" else "dock_refine")
            if isinstance(dock, QtW.QDockWidget) and isinstance(width, int) and width>0 and locked and not dock.isFloating():
                dock.setMinimumWidth(width)
                dock.setMaximumWidth(width)
                dock.resize(width, dock.height())
    except Exception:
        pass

# Basic lock titlebar with persistence
class _DockWidthWatcher(QtCore.QObject):
    def __init__(self, win: QtW.QMainWindow, dock: QtW.QDockWidget, key: str):
        super().__init__(dock)
        self.win = win; self.dock = dock; self.key = key
        dock.installEventFilter(self)
    def eventFilter(self, obj, ev):
        if obj is self.dock and ev.type() == QtCore.QEvent.Type.Resize:
            try:
                from src.modules.config_store import load_gui_config, save_gui_config
                cfg = load_gui_config() or {}
                if cfg.get(f"{self.key}_locked", False) and not self.dock.isFloating():
                    cfg[f"{self.key}_width"] = int(max(1, self.dock.width()))
                    save_gui_config(cfg)
            except Exception:
                pass
        return False

def _install_lock_titlebar(dock: QtW.QDockWidget, win: QtW.QMainWindow, key_prefix: str, grip_height: int = 14) -> None:
    try:
        title = QtW.QWidget()
        title.setMinimumHeight(max(12, int(grip_height)))
        title.setMaximumHeight(max(12, int(grip_height)))
        title.setStyleSheet("background: transparent; margin:0; padding:0;")
        h = QtW.QHBoxLayout(title); h.setContentsMargins(0,0,0,0)
        h.addStretch(1)
        btn = QtW.QToolButton(title); btn.setAutoRaise(True); btn.setCheckable(True)
        btn.setToolTip("Lock width (persists)")
        # Load state
        locked = False
        try:
            from src.modules.config_store import load_gui_config
            cfg = load_gui_config() or {}
            locked = bool(cfg.get(f"{key_prefix}_locked", False))
        except Exception:
            pass
        btn.setChecked(locked); btn.setText("🔒" if locked else "🔓")
        h.addWidget(btn, 0, QtCore.Qt.AlignmentFlag.AlignRight)
        dock.setTitleBarWidget(title)
        # Watcher to persist width
        _DockWidthWatcher(win, dock, key_prefix)
        def on_toggle(b: bool):
            try:
                from src.modules.config_store import load_gui_config, save_gui_config
                cfg = load_gui_config() or {}
                cfg[f"{key_prefix}_locked"] = bool(b)
                if b and not dock.isFloating():
                    cfg[f"{key_prefix}_width"] = int(max(1, dock.width()))
                save_gui_config(cfg)
            except Exception:
                pass
            btn.setText("🔒" if b else "🔓")
            if b and not dock.isFloating():
                w = int(max(1, dock.width()))
                dock.setMinimumWidth(w); dock.setMaximumWidth(w)
            else:
                dock.setMinimumWidth(240); dock.setMaximumWidth(480)
        btn.toggled.connect(on_toggle)  # type: ignore
    except Exception:
        _install_headerless_titlebar(dock, grip_height)
