"""Core schemas, device/memory utilities, tiling, and config loading."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from experiments.core.device import (
    clear_device_cache,
    get_memory_stats_mb,
    load_rgb_image,
    preferred_dtype,
    reset_peak_memory_stats,
    select_device,
)
from experiments.core.schema import (
    DefectProposal,
    HideSegmentationResult,
    InspectionResult,
    RefinedDefect,
)
from experiments.core.tiling import (
    TileBox,
    compute_box_containment,
    compute_box_iou,
    compute_mask_containment,
    compute_mask_iou,
    generate_hide_tiles,
    merge_tile_proposals,
)

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent.parent / "configs" / "default.yaml"


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    """Load YAML configuration for the experimental inspection pipeline."""
    cfg_path = Path(path) if path is not None else DEFAULT_CONFIG_PATH
    with cfg_path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    return data if isinstance(data, dict) else {}


__all__ = [
    "DEFAULT_CONFIG_PATH",
    "DefectProposal",
    "HideSegmentationResult",
    "InspectionResult",
    "RefinedDefect",
    "TileBox",
    "clear_device_cache",
    "compute_box_containment",
    "compute_box_iou",
    "compute_mask_containment",
    "compute_mask_iou",
    "generate_hide_tiles",
    "get_memory_stats_mb",
    "load_config",
    "load_rgb_image",
    "merge_tile_proposals",
    "preferred_dtype",
    "reset_peak_memory_stats",
    "select_device",
]
