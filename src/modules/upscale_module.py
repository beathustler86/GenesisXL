import os
import torch
import numpy as np
from pathlib import Path
import importlib.util
from datetime import datetime
from PIL import Image

# Telemetry import (fix path if needed)
try:
    from src.modules.utils.telemetry import confirm_launch, confirm_close, log_event
except ImportError:
    confirm_launch = confirm_close = log_event = lambda *a, **k: None

# --- Weights dir resolution ---
_DEF_WEIGHTS = Path(r"F:\SoftwareDevelopment\AI Models Image\AIGenerator\models\upscaler\Real-ESRGAN\weights")


def _repo_root() -> Path:
    # src/modules/upscale_module.py -> repo root is parent of 'src'
    here = Path(__file__).resolve()
    for p in here.parents:
        if p.name.lower() == "src":
            return p.parent
    return here.parent.parent


def _resolve_weights_dir() -> Path:
    # 1) Env var override
    env = os.environ.get("UPSCALE_WEIGHTS_DIR")
    if env:
        p = Path(env)
        if p.exists():
            return p
    # 2) Default absolute fallback
    if _DEF_WEIGHTS.exists():
        return _DEF_WEIGHTS
    # 3) Repo-relative fallbacks
    root = _repo_root()
    candidates = [
        root / "models" / "upscaler" / "Real-ESRGAN" / "weights",
        root / "models" / "upscaler" / "Real-ESRGAN",
        root / "models" / "upscaler",
    ]
    for c in candidates:
        if c.exists():
            return c
    # 4) Last resort: current working directory
    cwd = Path.cwd() / "models" / "upscaler"
    return cwd if cwd.exists() else _DEF_WEIGHTS


# --- Model weights directory (resolved) ---
UPSCALE_WEIGHTS_DIR = _resolve_weights_dir()

# Supported models (friendly names -> file names we commonly see)
KNOWN_FILES = {
    "UltraSharp": "4x-UltraSharp.pth",
    "Remacri": "4x_foolhardy_Remacri.pth",
    "Anime6B": "RealESRGAN_x4plus_anime_6B.pth",
    "RealESRGAN_x4plus": "RealESRGAN_x4plus.pth",
}

# Build initial map using known files in resolved dir
UPSCALE_MODEL_PATHS = {
    name: UPSCALE_WEIGHTS_DIR / fname for name, fname in KNOWN_FILES.items()
}

MODEL_INTERNAL = {
    "RealESRGAN_x4plus": "RealESRGAN_x4plus",
    "RealESRGAN_x4plus_anime_6B": "RealESRGAN_x4plus_anime_6B",
    "RealESRGAN_x2plus": "RealESRGAN_x2plus",
    "Remacri": "RealESRGAN_x4plus",
}

# --- RRDBNet dynamic import helpers ---

def _import_rrdbnet(repo_root: Path):
    # Try candidate files
    candidates = [
        repo_root / "realesrgan" / "archs" / "rrdbnet_arch.py",
        repo_root / "basicsr" / "archs" / "rrdbnet_arch.py",
    ]
    for rr in candidates:
        try:
            if rr.exists():
                spec = importlib.util.spec_from_file_location("rrdbnet", str(rr))
                mod = importlib.util.module_from_spec(spec)
                assert spec and spec.loader
                spec.loader.exec_module(mod)
                RRDBNet = getattr(mod, "RRDBNet")
                # Some repos don’t have remap; keep identity
                remap = getattr(mod, "remap_checkpoint_keys", lambda x, y: x)
                return RRDBNet, remap
        except Exception:
            continue
    # Fallback: installed basicsr
    try:
        from basicsr.archs.rrdbnet_arch import RRDBNet as _RRDBNet  # type: ignore
        try:
            from basicsr.archs.rrdbnet_arch import remap_checkpoint_keys as _remap  # type: ignore
        except Exception:
            _remap = lambda x, y: x
        return _RRDBNet, _remap
    except Exception as e:
        raise FileNotFoundError(
            f"RRDBNet arch not found in repo ({repo_root}) and basicsr not installed: {e}"
        )


class ESRGANUpscaler:
    def __init__(self, model_path, scale, device, model_name="Unknown"):
        self.model_path = model_path
        self.device = device
        self.scale = scale
        self.model_name = model_name

        print(f"[Init] 🔍 Preparing model '{self.model_name}' from {self.model_path}")
        print(f"[Init] 🎯 Target device: {self.device}")

        # Dynamic import of RRDBNet from the Real-ESRGAN repo near weights
        RRDBNet, remap_fn = _import_rrdbnet(UPSCALE_WEIGHTS_DIR.parent)

        # Pick architecture params based on known model names
        stem_lower = str(Path(self.model_path).stem).lower()
        name_lower = str(self.model_name).lower()
        num_block = 23
        arch_scale = self.scale
        # Anime 6B uses 6 residual-in-residual dense blocks
        if ("anime" in stem_lower and "6b" in stem_lower) or ("anime" in name_lower and "6b" in name_lower):
            num_block = 6
        # x2 models use scale 2 regardless of requested
        if "x2" in stem_lower or "x2" in name_lower:
            arch_scale = 2

        self.model = RRDBNet(
            num_in_ch=3,
            num_out_ch=3,
            num_feat=64,
            num_block=num_block,
            scale=arch_scale
        )

        loadnet = torch.load(self.model_path, map_location="cpu")

        import hashlib
        model_hash = hashlib.md5(open(self.model_path, 'rb').read()).hexdigest()
        print(f"[Audit] 🔐 Model hash: {model_hash}")

        # Unwrap common containers (Real-ESRGAN uses params_ema / state_dict)
        if isinstance(loadnet, dict):
            if "params_ema" in loadnet and isinstance(loadnet["params_ema"], dict):
                loadnet = loadnet["params_ema"]
            elif "state_dict" in loadnet and isinstance(loadnet["state_dict"], dict):
                loadnet = loadnet["state_dict"]
            elif "params" in loadnet and isinstance(loadnet["params"], dict):
                loadnet = loadnet["params"]

        # Optional remapping hook (no-op in many repos)
        try:
            loadnet = remap_fn(loadnet, self.model_path)
        except TypeError:
            loadnet = remap_fn(loadnet)

        print("[Debug] Sample checkpoint keys:")
        for i, k in enumerate(loadnet.keys()):
            if i < 10:
                print(f"  • {k}")

        try:
            self.model.load_state_dict(loadnet, strict=True)
            print("[Loader] ✅ State dict loaded successfully")
        except RuntimeError as e:
            print(f"[Loader ⚠️] Strict load failed: {e}")
            print("[Telemetry ⚠️] Fallback load may cause visual distortion")
            self.model.load_state_dict(loadnet, strict=False)

        self.model.eval()
        self.model.to(self.device)
        print(f"[Inject ✅] RRDBNet '{self.model_name}' ready on {self.device}")

    def enhance(self, img_np, outscale=4):
        def balance_channels(img_np, strength=0.95):
            mean = img_np.mean(axis=(0, 1))
            scale = mean.max() / (mean + 1e-5)
            return np.clip(img_np * scale * strength, 0, 255).astype(np.uint8)

        with torch.inference_mode():
            img_tensor = torch.from_numpy(img_np).float().div(255).permute(2, 0, 1).unsqueeze(0).to(self.device, non_blocking=True)
            output = self.model(img_tensor)
            output = torch.nan_to_num(output, nan=0.0, posinf=1.0, neginf=0.0).clamp(0, 1)
            output_np = output.squeeze(0).permute(1, 2, 0).detach().cpu().numpy()
            output_np = np.clip(output_np, 0, 1) * 255
            output_np = balance_channels(output_np)
            return output_np.astype(np.uint8), None


def upscale_image_pass(image, model_name="RealESRGAN_x4plus", scale=4, device="cuda", save=True):
    if model_name not in UPSCALE_MODEL_PATHS:
        raise ValueError(f"Unknown model: {model_name}")

    model_path = UPSCALE_MODEL_PATHS[model_name]
    if not model_path.exists():
        raise FileNotFoundError(f"[Audit] Upscale model missing → {model_path}")
    model_path = str(model_path)
    output_dir = str(_repo_root() / "output" / "upscaled")
    os.makedirs(output_dir, exist_ok=True)

    img_np = np.array(image.convert("RGB"))
    print(f"[Upscaler] 🚀 Enhancing with {model_name} | Scale: {scale}x | Device: {device}")
    print(f"[Validator] 🧠 Model selected: {model_name}")
    print(f"[Validator] 📦 Path resolved: {model_path}")

    upscaler = ESRGANUpscaler(
        model_path=model_path,
        scale=scale,
        device=torch.device(device),
        model_name=model_name
    )

    upscaled, _ = upscaler.enhance(img_np, outscale=scale)
    if upscaled is None:
        raise RuntimeError(f"[Upscale ❌] Model '{model_name}' returned None")

    if upscaled.ndim == 2:
        print("[Normalize] 🖼️ Converting grayscale to RGB")
        upscaled = np.stack([upscaled]*3, axis=-1)

    try:
        upscaled_pil = Image.fromarray(upscaled)
    except Exception as e:
        raise RuntimeError(f"[Upscale ❌] Failed to convert output to PIL: {e}")

    filename = f"upscaled_{model_name}_{scale}x_{int(torch.randint(1000, (1,)).item())}.png"
    save_path = os.path.join(output_dir, filename)

    if save:
        upscaled_pil.save(save_path)
        log_event({
            "event": "UpscalePass",
            "model": model_name,
            "path": str(save_path),
            "timestamp": datetime.now().isoformat()
        })

    return {
        "image": upscaled_pil,
        "filename": filename,
        "path": save_path
    }


def upscale_image_by_path(image, model_path: str, scale=4, device="cuda", save=True):
    """
    Upscale using a direct checkpoint path (.pth). Returns PIL.Image.
    Saves to output/upscaled by default.
    """
    output_dir = str(_repo_root() / "output" / "upscaled")
    os.makedirs(output_dir, exist_ok=True)

    img_np = np.array(image.convert("RGB"))
    if not Path(model_path).exists():
        raise FileNotFoundError(f"Upscaler weights not found: {model_path}")
    print(f"[Upscale] Loading upscaler from {model_path}")
    try:
        upscaler = ESRGANUpscaler(
            model_path=model_path,
            scale=scale,
            device=torch.device(device),
            model_name=Path(model_path).stem
        )
    except Exception as e:
        raise RuntimeError(f"[Upscale ❌] Failed to initialize model: {e}")
    upscaled, _ = upscaler.enhance(img_np, outscale=scale)
    if upscaled is None:
        raise RuntimeError(f"[Upscale ❌] Failed on '{model_path}'")

    if upscaled.ndim == 2:
        upscaled = np.stack([upscaled]*3, axis=-1)

    upscaled_pil = Image.fromarray(upscaled)
    if save:
        from datetime import datetime as _dt
        filename = f"upscaled_{Path(model_path).stem}_{scale}x_{_dt.utcnow().strftime('%Y%m%d_%H%M%S')}.png"
        save_path = os.path.join(output_dir, filename)
        upscaled_pil.save(save_path)
        log_event({
            "event": "UpscalePass",
            "model": Path(model_path).name,
            "path": str(save_path),
            "timestamp": _dt.utcnow().isoformat()
        })
    return upscaled_pil


# --- Discovery helpers for UI ---

def list_available_upscalers() -> dict:
    """
    Return mapping of display name -> absolute checkpoint path for available ESRGAN models.
    - Honors UPSCALE_WEIGHTS_DIR env.
    - Includes known friendly names when present.
    - Recursively scans for *.pth and *.pt files.
    """
    out: dict[str, str] = {}
    base = UPSCALE_WEIGHTS_DIR
    # Known mappings first
    try:
        for name, p in UPSCALE_MODEL_PATHS.items():
            try:
                if Path(p).exists():
                    out[str(name)] = str(Path(p).resolve())
            except Exception:
                continue
    except Exception:
        pass
    # Recursive scan for .pth/.pt
    try:
        patterns = ("*.pth", "*.pt")
        seen_paths = set(map(Path, out.values()))
        for pat in patterns:
            for f in base.rglob(pat):
                try:
                    rf = f.resolve()
                    if rf in seen_paths:
                        continue
                    # Derive display name from stem; prettify common names
                    stem = f.stem
                    disp = stem
                    for friendly, fname in KNOWN_FILES.items():
                        if fname.startswith(stem) or stem in fname:
                            disp = friendly
                            break
                    out.setdefault(disp, str(rf))
                    seen_paths.add(rf)
                except Exception:
                    continue
    except Exception:
        pass
    return out


if __name__ == "__main__":
    print("[Main] Starting test upscale...")

    try:
        # Try to pick a test image relative to repo
        root = _repo_root()
        test_image_path = str((root / "inputs" / "0014.jpg").resolve())
        image = Image.open(test_image_path)

        result = upscale_image_pass(
            image,
            model_name="RealESRGAN_x4plus",
            scale=4,
            device="cuda",
            save=True
        )

        print(f"[Test ✅] Output saved → {result['path']}")
    except Exception as e:
        print(f"[Main ❌] Upscale test failed: {e}")
