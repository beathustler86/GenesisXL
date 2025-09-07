from __future__ import annotations
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, List, Literal, Any

ModelKind = Literal["image", "video"]


@dataclass
class AppState:
    dark_mode: bool = True
    busy: bool = False
    model_ready: bool = False
    model_kind: ModelKind = "image"
    output_dir: Path = Path("outputs/images")
    last_saved: Optional[Path] = None
    last_image_pil: Any = None
    last_image_qimg: Any = None
    last_video_frames_pil: List[Any] = field(default_factory=list)
    last_video_frames_qt: List[Any] = field(default_factory=list)
