"""Device selection, Intel Arc XPU memory utilities, and image I/O helpers."""

from __future__ import annotations

import gc
from pathlib import Path

import cv2
import numpy as np
import psutil
import torch
from PIL import Image, ImageOps

_BYTES_PER_MB = 1024.0 * 1024.0


def _has_xpu() -> bool:
    return hasattr(torch, "xpu") and bool(torch.xpu.is_available())


def _has_cuda() -> bool:
    return bool(torch.cuda.is_available())


def _normalize_device(device: str | torch.device | None) -> torch.device:
    if device is None:
        return select_device(None)
    if isinstance(device, torch.device):
        return device
    return torch.device(device)


def select_device(preferred: str | torch.device | None = None) -> torch.device:
    """Select the compute device, prioritizing Intel Arc XPU when available.

    Args:
        preferred: Optional requested device (e.g. ``"xpu"``, ``"cuda"``, ``"cpu"``).
            Falls back to the best available device if the requested backend is
            unavailable on this machine.
    """
    if preferred is not None:
        req = torch.device(preferred) if isinstance(preferred, str) else preferred
        if req.type == "xpu":
            if _has_xpu():
                return req
        elif req.type == "cuda":
            if _has_cuda():
                return req
        elif req.type == "mps":
            if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                return req
        elif req.type == "cpu":
            return torch.device("cpu")

    if _has_xpu():
        return torch.device("xpu:0")
    if _has_cuda():
        return torch.device("cuda:0")
    return torch.device("cpu")


def preferred_dtype(device: str | torch.device) -> torch.dtype:
    """Return the recommended inference dtype for ``device`` (fp16 on XPU/CUDA)."""
    dev = _normalize_device(device)
    if dev.type == "xpu":
        if _has_xpu():
            idx = dev.index if dev.index is not None else 0
            try:
                props = torch.xpu.get_device_properties(idx)
                if getattr(props, "has_fp16", True):
                    return torch.float16
            except Exception:
                return torch.float16
            return torch.float32
        return torch.float32
    if dev.type == "cuda":
        return torch.float16
    return torch.float32


def clear_device_cache(device: str | torch.device | None = None) -> None:
    """Run Python GC and release cached accelerator memory on XPU/CUDA."""
    gc.collect()
    dev_type = (
        _normalize_device(device).type
        if device is not None
        else ("xpu" if _has_xpu() else ("cuda" if _has_cuda() else "cpu"))
    )

    if dev_type == "xpu" and _has_xpu():
        try:
            torch.xpu.synchronize()
        except Exception:
            pass
        try:
            torch.xpu.empty_cache()
        except Exception:
            pass
    elif dev_type == "cuda" and _has_cuda():
        try:
            torch.cuda.synchronize()
        except Exception:
            pass
        try:
            torch.cuda.empty_cache()
        except Exception:
            pass


def reset_peak_memory_stats(device: str | torch.device | None = None) -> None:
    """Reset peak device memory counters when supported by the backend."""
    dev = _normalize_device(device)
    if dev.type == "xpu" and _has_xpu():
        try:
            torch.xpu.reset_peak_memory_stats(dev.index or 0)
        except Exception:
            pass
    elif dev.type == "cuda" and _has_cuda():
        try:
            torch.cuda.reset_peak_memory_stats(dev.index or 0)
        except Exception:
            pass


def get_memory_stats_mb(device: str | torch.device | None = None) -> dict[str, float]:
    """Return process, system, and accelerator memory statistics in megabytes."""
    proc = psutil.Process()
    rss_mb = proc.memory_info().rss / _BYTES_PER_MB
    vm = psutil.virtual_memory()

    stats: dict[str, float] = {
        "process_rss_mb": float(rss_mb),
        "system_used_mb": float(vm.used / _BYTES_PER_MB),
        "system_available_mb": float(vm.available / _BYTES_PER_MB),
        "system_total_mb": float(vm.total / _BYTES_PER_MB),
        "device_allocated_mb": 0.0,
        "device_max_allocated_mb": 0.0,
        "device_reserved_mb": 0.0,
        "device_total_mb": 0.0,
    }

    dev = _normalize_device(device)
    idx = dev.index if dev.index is not None else 0

    if dev.type == "xpu" and _has_xpu():
        try:
            stats["device_allocated_mb"] = float(
                torch.xpu.memory_allocated(idx) / _BYTES_PER_MB
            )
            stats["device_max_allocated_mb"] = float(
                torch.xpu.max_memory_allocated(idx) / _BYTES_PER_MB
            )
            stats["device_reserved_mb"] = float(
                torch.xpu.memory_reserved(idx) / _BYTES_PER_MB
            )
            props = torch.xpu.get_device_properties(idx)
            stats["device_total_mb"] = float(
                getattr(props, "total_memory", 0) / _BYTES_PER_MB
            )
        except Exception:
            pass
    elif dev.type == "cuda" and _has_cuda():
        try:
            stats["device_allocated_mb"] = float(
                torch.cuda.memory_allocated(idx) / _BYTES_PER_MB
            )
            stats["device_max_allocated_mb"] = float(
                torch.cuda.max_memory_allocated(idx) / _BYTES_PER_MB
            )
            stats["device_reserved_mb"] = float(
                torch.cuda.memory_reserved(idx) / _BYTES_PER_MB
            )
            props = torch.cuda.get_device_properties(idx)
            stats["device_total_mb"] = float(
                getattr(props, "total_memory", 0) / _BYTES_PER_MB
            )
        except Exception:
            pass

    stats["peak_memory_mb"] = float(
        max(stats["process_rss_mb"], stats["device_max_allocated_mb"])
    )
    return stats


def load_rgb_image(path: str | Path) -> np.ndarray:
    """Load an image file (PNG/JPG/WEBP/AVIF) as a contiguous uint8 RGB array.

    Applies EXIF orientation transposition when present so phone photographs
    keep upright coordinates.
    """
    img_path = Path(path)
    if not img_path.is_file():
        raise FileNotFoundError(f"Image file not found: {img_path}")

    try:
        with Image.open(img_path) as img:
            img = ImageOps.exif_transpose(img)
            if img.mode != "RGB":
                img = img.convert("RGB")
            return np.ascontiguousarray(np.asarray(img, dtype=np.uint8))
    except Exception as pil_err:
        bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError(f"Failed to decode image {img_path}: {pil_err}") from pil_err
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        return np.ascontiguousarray(rgb, dtype=np.uint8)
