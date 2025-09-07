from __future__ import annotations
from pathlib import Path
import datetime


def unique_path(p: Path) -> Path:
    if not p.exists():
        return p
    s, suf = p.stem, p.suffix
    for i in range(1, 10000):
        c = p.with_name(f"{s}_{i}{suf}")
        if not c.exists():
            return c
    return p


ess_ts = datetime.datetime.now


def ts() -> str:
    return ess_ts().strftime("%Y%m%d_%H%M%S")
