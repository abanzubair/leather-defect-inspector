"""Training, pre-labeling, and dataset tiling utilities for leather defect models."""

from __future__ import annotations

from typing import Any

FACTORY_CLASSES: tuple[str, ...] = (
    "hole",
    "cut_tear",
    "scratch_crack",
    "peeling_flaking",
    "pinhole",
    "scuff_abrasion",
    "wrinkle_crazing",
    "stain",
)

FACTORY_CATEGORIES: list[dict[str, Any]] = [
    {"id": idx, "name": name, "supercategory": "defect"}
    for idx, name in enumerate(FACTORY_CLASSES, start=1)
]

CATEGORY_NAME_TO_ID: dict[str, int] = {
    cat["name"]: int(cat["id"]) for cat in FACTORY_CATEGORIES
}

CATEGORY_ID_TO_NAME: dict[int, str] = {
    int(cat["id"]): cat["name"] for cat in FACTORY_CATEGORIES
}

__all__ = [
    "CATEGORY_ID_TO_NAME",
    "CATEGORY_NAME_TO_ID",
    "FACTORY_CATEGORIES",
    "FACTORY_CLASSES",
]
