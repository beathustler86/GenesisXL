"""
sitecustomize:
- Ensures legacy torchvision.transforms.functional_tensor shim (torchvision>=0.19)
- Optionally enables TF32 (for Ampere/Ada+ GPUs) unless disabled via ENABLE_TF32=0
"""

import os
import sys

# 1. Shim registration (torchvision functional_tensor)
try:
    from src.compat.tv_functional_tensor_shim import ensure_installed as _shim_install
    _shim_install()
except Exception as e:
    print(f"[Compat] Shim install failed: {e}", flush=True)

# 2. TF32 enable/disable logic
def _maybe_enable_tf32():
    want = os.getenv("ENABLE_TF32", "1")  # default ON
    if want not in ("1", "true", "TRUE", "on", "On"):
        return "[TF32] disabled by env"
    try:
        import torch
        if not torch.cuda.is_available():
            return "[TF32] skipped (no CUDA)"
        # Enable for matmul + cudnn
        torch.backends.cuda.matmul.allow_tf32 = True
        if hasattr(torch.backends, "cudnn"):
            torch.backends.cudnn.allow_tf32 = True
        # Optional: can tighten / relax precision decisions later
        return f"[TF32] enabled (device={torch.cuda.get_device_name(0)})"
    except Exception as e:
        return f"[TF32] enable failed: {e}"

try:
    msg = _maybe_enable_tf32()
    print(msg, flush=True)
except Exception:
    pass

# Avoid importing heavy libs (e.g. basicsr) here; they should load after shim.
