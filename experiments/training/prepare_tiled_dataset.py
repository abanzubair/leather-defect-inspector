"""Leakage-free image-first splitter and overlapping tile dataset builder.

Splits full-hide COCO datasets into train/valid at the SOURCE IMAGE level first
(stratified by present defect classes) so zero tiles from the same hide ever
cross between train and valid, then standardizes oversized hides (>2500 px long
edge -> 2048 px) to match inference scale, slices overlapping 640x640 tiles,
clips polygon segmentations accurately to each tile window, and samples clean
hard-negative tiles up to ``--neg-ratio``.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import random
from typing import Any

import numpy as np
from PIL import Image

from experiments.core.device import load_rgb_image
from experiments.core.tiling import TileBox, generate_hide_tiles


def compute_standardized_size(
    width: int,
    height: int,
    *,
    trigger_long_edge: int = 2500,
    target_long_edge: int = 2048,
) -> tuple[int, int, bool]:
    """Compute standardized ``(new_w, new_h, was_resized)`` matching Layer-1 inference."""
    if width <= 0 or height <= 0:
        raise ValueError(f"Invalid image dimensions: {(width, height)}")
    long_edge = max(width, height)
    if long_edge <= trigger_long_edge or target_long_edge <= 0:
        return int(width), int(height), False

    scale = float(target_long_edge) / float(long_edge)
    new_w = max(1, int(round(width * scale)))
    new_h = max(1, int(round(height * scale)))
    return new_w, new_h, (new_w != width or new_h != height)


def polygon_area(points: list[tuple[float, float]]) -> float:
    """Compute unsigned polygon area via the shoelace formula."""
    n = len(points)
    if n < 3:
        return 0.0
    acc = 0.0
    for i in range(n):
        x1, y1 = points[i]
        x2, y2 = points[(i + 1) % n]
        acc += x1 * y2 - x2 * y1
    return 0.5 * abs(acc)


def _flatten_to_points(poly: list[float]) -> list[tuple[float, float]]:
    if len(poly) < 6 or len(poly) % 2 != 0:
        return []
    return [(float(poly[i]), float(poly[i + 1])) for i in range(0, len(poly), 2)]


def _points_to_flat(points: list[tuple[float, float]]) -> list[float]:
    flat: list[float] = []
    for x, y in points:
        flat.append(round(float(x), 2))
        flat.append(round(float(y), 2))
    return flat


def _dedup_consecutive_points(
    points: list[tuple[float, float]],
    eps: float = 1e-5,
) -> list[tuple[float, float]]:
    if not points:
        return []
    out: list[tuple[float, float]] = [points[0]]
    for pt in points[1:]:
        if abs(pt[0] - out[-1][0]) > eps or abs(pt[1] - out[-1][1]) > eps:
            out.append(pt)
    if len(out) > 1 and abs(out[0][0] - out[-1][0]) <= eps and abs(out[0][1] - out[-1][1]) <= eps:
        out.pop()
    return out


def clip_polygon_to_rect(
    points: list[tuple[float, float]],
    rect_w: float,
    rect_h: float,
) -> list[tuple[float, float]]:
    """Clip a 2D polygon to ``[0, rect_w] x [0, rect_h]`` using Sutherland-Hodgman."""
    if len(points) < 3 or rect_w <= 0.0 or rect_h <= 0.0:
        return []

    def clip_edge(
        poly: list[tuple[float, float]],
        inside_fn: Any,
        intersect_fn: Any,
    ) -> list[tuple[float, float]]:
        if not poly:
            return []
        out: list[tuple[float, float]] = []
        prev = poly[-1]
        prev_in = inside_fn(prev)
        for cur in poly:
            cur_in = inside_fn(cur)
            if cur_in:
                if not prev_in:
                    out.append(intersect_fn(prev, cur))
                out.append(cur)
            elif prev_in:
                out.append(intersect_fn(prev, cur))
            prev, prev_in = cur, cur_in
        return out

    def lerp_x(a: tuple[float, float], b: tuple[float, float], x: float) -> tuple[float, float]:
        dx = b[0] - a[0]
        t = 0.0 if abs(dx) < 1e-12 else (x - a[0]) / dx
        return (x, a[1] + t * (b[1] - a[1]))

    def lerp_y(a: tuple[float, float], b: tuple[float, float], y: float) -> tuple[float, float]:
        dy = b[1] - a[1]
        t = 0.0 if abs(dy) < 1e-12 else (y - a[1]) / dy
        return (a[0] + t * (b[0] - a[0]), y)

    clipped = list(points)
    clipped = clip_edge(clipped, lambda p: p[0] >= 0.0, lambda a, b: lerp_x(a, b, 0.0))
    clipped = clip_edge(clipped, lambda p: p[0] <= rect_w, lambda a, b: lerp_x(a, b, rect_w))
    clipped = clip_edge(clipped, lambda p: p[1] >= 0.0, lambda a, b: lerp_y(a, b, 0.0))
    clipped = clip_edge(clipped, lambda p: p[1] <= rect_h, lambda a, b: lerp_y(a, b, rect_h))

    clamped = [
        (
            min(max(float(x), 0.0), float(rect_w)),
            min(max(float(y), 0.0), float(rect_h)),
        )
        for x, y in clipped
    ]
    return _dedup_consecutive_points(clamped)


def _extract_scaled_polygons(
    ann: dict[str, Any],
    sx: float,
    sy: float,
) -> tuple[list[list[tuple[float, float]]], tuple[float, float, float, float], float]:
    """Return scaled polygon rings, tight ``xyxy`` bounds, and total polygon area."""
    seg = ann.get("segmentation")
    polys: list[list[tuple[float, float]]] = []
    if isinstance(seg, list):
        for raw_poly in seg:
            if not isinstance(raw_poly, list):
                continue
            pts = _flatten_to_points(raw_poly)
            if len(pts) < 3:
                continue
            scaled = [(x * sx, y * sy) for x, y in pts]
            if polygon_area(scaled) > 0.0:
                polys.append(scaled)

    if not polys:
        return [], (0.0, 0.0, 0.0, 0.0), 0.0

    xs = [pt[0] for ring in polys for pt in ring]
    ys = [pt[1] for ring in polys for pt in ring]
    bbox_xyxy = (min(xs), min(ys), max(xs), max(ys))
    total_area = sum(polygon_area(ring) for ring in polys)
    return polys, bbox_xyxy, total_area


def _boxes_intersect(
    box_a: tuple[float, float, float, float],
    box_b: tuple[float, float, float, float],
) -> bool:
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    return not (ax2 <= bx1 or ax1 >= bx2 or ay2 <= by1 or ay1 >= by2)


def clip_annotation_to_tile(
    scaled_polys: list[list[tuple[float, float]]],
    orig_bbox_xyxy: tuple[float, float, float, float],
    orig_area: float,
    tile: TileBox,
    *,
    category_id: int,
    min_area_px: float = 16.0,
    min_vis_ratio: float = 0.15,
) -> tuple[dict[str, Any] | None, bool]:
    """Clip a scaled instance's polygons to ``tile`` and return ``(coco_ann_or_None, had_raw_overlap)``."""
    tile_box_f = (float(tile.x1), float(tile.y1), float(tile.x2), float(tile.y2))
    if not scaled_polys or orig_area <= 0.0 or not _boxes_intersect(orig_bbox_xyxy, tile_box_f):
        return None, False

    tile_w = float(tile.width)
    tile_h = float(tile.height)
    clipped_rings: list[list[float]] = []
    all_pts: list[tuple[float, float]] = []
    clipped_area = 0.0

    for ring in scaled_polys:
        local_ring = [(x - float(tile.x1), y - float(tile.y1)) for x, y in ring]
        clipped = clip_polygon_to_rect(local_ring, tile_w, tile_h)
        if len(clipped) < 3:
            continue
        ring_area = polygon_area(clipped)
        if ring_area <= 0.0:
            continue
        clipped_area += ring_area
        all_pts.extend(clipped)
        clipped_rings.append(_points_to_flat(clipped))

    if not clipped_rings or not all_pts:
        return None, False

    # Instance genuinely intersected the tile window (so tile is not a clean negative).
    had_raw_overlap = clipped_area > 0.0

    if clipped_area < min_area_px:
        return None, had_raw_overlap
    if (clipped_area / orig_area) < min_vis_ratio:
        return None, had_raw_overlap

    xs = [p[0] for p in all_pts]
    ys = [p[1] for p in all_pts]
    bx1 = max(0.0, min(xs))
    by1 = max(0.0, min(ys))
    bx2 = min(tile_w, max(xs))
    by2 = min(tile_h, max(ys))
    bw = bx2 - bx1
    bh = by2 - by1
    if bw < 2.0 or bh < 2.0:
        return None, had_raw_overlap

    ann_dict = {
        "category_id": int(category_id),
        "segmentation": clipped_rings,
        "bbox": [round(bx1, 2), round(by1, 2), round(bw, 2), round(bh, 2)],
        "area": round(float(clipped_area), 2),
        "iscrowd": 0,
    }
    return ann_dict, had_raw_overlap


def stratified_image_split(
    images: list[dict[str, Any]],
    annotations: list[dict[str, Any]],
    *,
    val_ratio: float = 0.2,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Split full source images into ``(train_images, valid_images)`` via iterative multi-label stratification.

    Ensures zero source-image overlap between splits and preserves class balance
    (including zero-defect clean images under a synthetic ``"__clean__"`` label).
    """
    if not (0.0 <= val_ratio < 1.0):
        raise ValueError(f"val_ratio must be in [0.0, 1.0), got {val_ratio}")
    if len(images) <= 1 or val_ratio == 0.0:
        return list(images), []

    n_total = len(images)
    n_val = max(1, min(n_total - 1, int(round(n_total * val_ratio))))
    n_train = n_total - n_val

    img_by_id = {int(img["id"]): img for img in images}
    labels_by_img: dict[int, set[Any]] = {int(img["id"]): set() for img in images}
    for ann in annotations:
        img_id = int(ann["image_id"])
        if img_id in labels_by_img:
            labels_by_img[img_id].add(int(ann["category_id"]))

    for img_id, lbls in labels_by_img.items():
        if not lbls:
            lbls.add("__clean__")

    rng = random.Random(seed)
    unassigned: set[int] = set(img_by_id.keys())

    # Desired counts per label in valid and train.
    label_totals: Counter[Any] = Counter()
    for lbls in labels_by_img.values():
        for lbl in lbls:
            label_totals[lbl] += 1

    desired_val: dict[Any, float] = {
        lbl: float(cnt) * (float(n_val) / float(n_total))
        for lbl, cnt in label_totals.items()
    }
    desired_train: dict[Any, float] = {
        lbl: float(cnt) - desired_val[lbl]
        for lbl, cnt in label_totals.items()
    }

    val_ids: set[int] = set()
    train_ids: set[int] = set()

    while unassigned:
        if len(val_ids) >= n_val:
            train_ids.update(unassigned)
            break
        if len(train_ids) >= n_train:
            val_ids.update(unassigned)
            break

        # Pick the label with the fewest remaining unassigned images.
        rem_by_label: dict[Any, list[int]] = defaultdict(list)
        for img_id in unassigned:
            for lbl in labels_by_img[img_id]:
                rem_by_label[lbl].append(img_id)

        min_lbl = min(
            rem_by_label.keys(),
            key=lambda lbl: (len(rem_by_label[lbl]), str(lbl)),
        )
        candidates = sorted(rem_by_label[min_lbl])
        rng.shuffle(candidates)

        for img_id in candidates:
            if img_id not in unassigned:
                continue
            val_cap_rem = n_val - len(val_ids)
            train_cap_rem = n_train - len(train_ids)
            if val_cap_rem <= 0:
                train_ids.add(img_id)
                unassigned.remove(img_id)
                continue
            if train_cap_rem <= 0:
                val_ids.add(img_id)
                unassigned.remove(img_id)
                continue

            v_need = desired_val[min_lbl]
            t_need = desired_train[min_lbl]
            v_score = v_need / float(val_cap_rem)
            t_score = t_need / float(train_cap_rem)

            if abs(v_score - t_score) > 1e-9:
                go_val = v_score > t_score
            else:
                go_val = rng.random() < (float(val_cap_rem) / float(val_cap_rem + train_cap_rem))

            if go_val:
                val_ids.add(img_id)
                for lbl in labels_by_img[img_id]:
                    desired_val[lbl] -= 1.0
            else:
                train_ids.add(img_id)
                for lbl in labels_by_img[img_id]:
                    desired_train[lbl] -= 1.0
            unassigned.remove(img_id)

    train_images = [img for img in images if int(img["id"]) in train_ids]
    val_images = [img for img in images if int(img["id"]) in val_ids]
    return train_images, val_images


def resolve_image_path(
    file_name: str,
    *,
    images_dir: Path | None,
    coco_json_path: Path,
) -> Path:
    """Resolve a COCO image ``file_name`` across explicit ``images_dir`` or JSON parent."""
    raw = Path(file_name)
    if raw.is_absolute() and raw.is_file():
        return raw

    candidates: list[Path] = []
    if images_dir is not None:
        candidates.append(images_dir / raw)
        candidates.append(images_dir / raw.name)
    candidates.append(coco_json_path.parent / raw)
    candidates.append(coco_json_path.parent / raw.name)

    for cand in candidates:
        if cand.is_file():
            return cand.resolve()

    raise FileNotFoundError(
        f"Could not locate source image '{file_name}' in images_dir={images_dir} "
        f"or relative to {coco_json_path.parent}"
    )


def _save_tile_image(tile_rgb: np.ndarray, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pil_img = Image.fromarray(tile_rgb)
    if out_path.suffix.lower() in {".jpg", ".jpeg"}:
        pil_img.save(out_path, format="JPEG", quality=95)
    else:
        pil_img.save(out_path)


def _process_split(
    split_name: str,
    split_images: list[dict[str, Any]],
    anns_by_img: dict[int, list[dict[str, Any]]],
    categories: list[dict[str, Any]],
    *,
    coco_json_path: Path,
    images_dir: Path | None,
    split_dir: Path,
    tile_size: int,
    overlap: float,
    trigger_long_edge: int,
    max_long_edge: int,
    neg_ratio: float,
    min_area_px: float,
    min_vis_ratio: float,
    tile_ext: str,
    seed: int,
) -> dict[str, Any]:
    split_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed + (101 if split_name == "valid" else 0))

    positive_records: list[dict[str, Any]] = []
    negative_candidates: list[dict[str, Any]] = []
    standardized_count = 0

    for src_img in split_images:
        src_id = int(src_img["id"])
        src_file_name = str(src_img["file_name"])
        img_path = resolve_image_path(
            src_file_name,
            images_dir=images_dir,
            coco_json_path=coco_json_path,
        )
        img_rgb = load_rgb_image(img_path)
        orig_h, orig_w = int(img_rgb.shape[0]), int(img_rgb.shape[1])

        coco_w = int(src_img.get("width") or orig_w)
        coco_h = int(src_img.get("height") or orig_h)
        new_w, new_h, was_resized = compute_standardized_size(
            orig_w,
            orig_h,
            trigger_long_edge=trigger_long_edge,
            target_long_edge=max_long_edge,
        )
        if was_resized:
            standardized_count += 1
            import cv2

            work_rgb = np.ascontiguousarray(
                cv2.resize(img_rgb, (new_w, new_h), interpolation=cv2.INTER_AREA)
            )
        else:
            work_rgb = img_rgb

        # Scale annotations from COCO coordinate space -> standardized image space.
        sx = float(new_w) / float(max(1, coco_w))
        sy = float(new_h) / float(max(1, coco_h))
        prepared_anns: list[tuple[int, list[list[tuple[float, float]]], tuple[float, float, float, float], float]] = []
        for ann in anns_by_img.get(src_id, []):
            if int(ann.get("iscrowd", 0)) != 0:
                continue
            polys, bbox_xyxy, total_area = _extract_scaled_polygons(ann, sx, sy)
            if not polys or total_area <= 0.0:
                continue
            prepared_anns.append((int(ann["category_id"]), polys, bbox_xyxy, total_area))

        tiles = generate_hide_tiles(
            (new_h, new_w),
            hide_mask=None,
            tile_size=tile_size,
            overlap=overlap,
            include_global=False,
        )

        stem = Path(src_file_name).stem
        for t_idx, tile in enumerate(tiles):
            tile_rgb = np.ascontiguousarray(work_rgb[tile.y1 : tile.y2, tile.x1 : tile.x2])
            if tile_rgb.size == 0:
                continue

            tile_anns: list[dict[str, Any]] = []
            any_raw_overlap = False
            for cat_id, polys, bbox_xyxy, total_area in prepared_anns:
                clipped_ann, had_overlap = clip_annotation_to_tile(
                    polys,
                    bbox_xyxy,
                    total_area,
                    tile,
                    category_id=cat_id,
                    min_area_px=min_area_px,
                    min_vis_ratio=min_vis_ratio,
                )
                if had_overlap:
                    any_raw_overlap = True
                if clipped_ann is not None:
                    tile_anns.append(clipped_ann)

            tile_name = f"{stem}_id{src_id}_t{t_idx:03d}_x{tile.x1}_y{tile.y1}{tile_ext}"
            rec = {
                "file_name": tile_name,
                "width": tile.width,
                "height": tile.height,
                "source_image_id": src_id,
                "source_file_name": src_file_name,
                "tile_box": [tile.x1, tile.y1, tile.x2, tile.y2],
                "tile_rgb": tile_rgb,
                "anns": tile_anns,
            }
            if tile_anns:
                positive_records.append(rec)
            elif not any_raw_overlap:
                negative_candidates.append(rec)

    # Sample clean negative tiles up to neg_ratio of the final split tile count.
    n_pos = len(positive_records)
    if neg_ratio <= 0.0 or not negative_candidates:
        kept_negatives: list[dict[str, Any]] = []
    elif neg_ratio >= 1.0:
        kept_negatives = list(negative_candidates)
    elif n_pos == 0:
        max_neg = max(1, int(round(len(negative_candidates) * neg_ratio)))
        kept_negatives = rng.sample(negative_candidates, min(len(negative_candidates), max_neg))
    else:
        max_neg = int(math.floor((neg_ratio / (1.0 - neg_ratio)) * n_pos))
        k = min(len(negative_candidates), max(0, max_neg))
        kept_negatives = rng.sample(negative_candidates, k) if k > 0 else []

    final_records = positive_records + kept_negatives
    final_records.sort(key=lambda r: r["file_name"])

    coco_images: list[dict[str, Any]] = []
    coco_annotations: list[dict[str, Any]] = []
    cat_name_by_id = {int(c["id"]): str(c["name"]) for c in categories}
    instances_per_class: Counter[str] = Counter({str(c["name"]): 0 for c in categories})

    next_img_id = 1
    next_ann_id = 1
    for rec in final_records:
        tile_path = split_dir / rec["file_name"]
        _save_tile_image(rec["tile_rgb"], tile_path)

        is_neg = len(rec["anns"]) == 0
        coco_images.append(
            {
                "id": next_img_id,
                "file_name": rec["file_name"],
                "width": int(rec["width"]),
                "height": int(rec["height"]),
                "source_image_id": int(rec["source_image_id"]),
                "source_file_name": rec["source_file_name"],
                "tile_box": rec["tile_box"],
                "is_negative": is_neg,
            }
        )
        for ann in rec["anns"]:
            ann_entry = {
                "id": next_ann_id,
                "image_id": next_img_id,
                "category_id": int(ann["category_id"]),
                "segmentation": ann["segmentation"],
                "bbox": ann["bbox"],
                "area": ann["area"],
                "iscrowd": 0,
            }
            coco_annotations.append(ann_entry)
            cat_name = cat_name_by_id.get(int(ann["category_id"]), str(ann["category_id"]))
            instances_per_class[cat_name] += 1
            next_ann_id += 1

        next_img_id += 1

    coco_payload = {
        "info": {
            "description": f"Tiled leather defect dataset ({split_name})",
            "version": "1.0",
        },
        "licenses": [],
        "categories": categories,
        "images": coco_images,
        "annotations": coco_annotations,
    }
    ann_out = split_dir / "_annotations.coco.json"
    with open(ann_out, "w", encoding="utf-8") as fh:
        json.dump(coco_payload, fh, indent=2)

    n_total_tiles = len(coco_images)
    n_neg = len(kept_negatives)
    return {
        "source_images": len(split_images),
        "standardized_source_images": standardized_count,
        "total_tiles": n_total_tiles,
        "positive_tiles": n_pos,
        "negative_tiles": n_neg,
        "available_negative_tiles": len(negative_candidates),
        "actual_neg_ratio": round(float(n_neg) / float(n_total_tiles), 4) if n_total_tiles > 0 else 0.0,
        "total_annotations": len(coco_annotations),
        "instances_per_class": dict(instances_per_class),
        "annotations_path": str(ann_out),
    }


def prepare_tiled_dataset(
    coco_json: str | Path,
    output_dir: str | Path,
    *,
    images_dir: str | Path | None = None,
    val_ratio: float = 0.2,
    tile_size: int = 640,
    overlap: float = 0.20,
    trigger_long_edge: int = 2500,
    max_long_edge: int = 2048,
    neg_ratio: float = 0.25,
    min_area_px: float = 16.0,
    min_vis_ratio: float = 0.15,
    tile_ext: str = ".jpg",
    seed: int = 42,
) -> dict[str, Any]:
    """Run leakage-free image-level splitting and 640x640 tiled COCO dataset generation."""
    if not (0.0 <= neg_ratio <= 1.0):
        raise ValueError(f"neg_ratio must be in [0.0, 1.0], got {neg_ratio}")
    if not tile_ext.startswith("."):
        tile_ext = f".{tile_ext}"

    coco_json_path = Path(coco_json).resolve()
    out_root = Path(output_dir).resolve()
    img_root = Path(images_dir).resolve() if images_dir is not None else None

    with open(coco_json_path, encoding="utf-8") as fh:
        coco_data = json.load(fh)

    categories = sorted(
        [
            {
                "id": int(cat["id"]),
                "name": str(cat["name"]),
                "supercategory": str(cat.get("supercategory", "defect")),
            }
            for cat in coco_data.get("categories", [])
        ],
        key=lambda c: c["id"],
    )
    images = list(coco_data.get("images", []))
    annotations = list(coco_data.get("annotations", []))
    if not images:
        raise ValueError(f"No images found in {coco_json_path}")

    anns_by_img: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for ann in annotations:
        anns_by_img[int(ann["image_id"])].append(ann)

    train_images, valid_images = stratified_image_split(
        images,
        annotations,
        val_ratio=val_ratio,
        seed=seed,
    )

    train_ids = {int(img["id"]) for img in train_images}
    valid_ids = {int(img["id"]) for img in valid_images}
    assert train_ids.isdisjoint(valid_ids), "Image-ID leakage detected between train and valid"

    out_root.mkdir(parents=True, exist_ok=True)
    train_stats = _process_split(
        "train",
        train_images,
        anns_by_img,
        categories,
        coco_json_path=coco_json_path,
        images_dir=img_root,
        split_dir=out_root / "train",
        tile_size=tile_size,
        overlap=overlap,
        trigger_long_edge=trigger_long_edge,
        max_long_edge=max_long_edge,
        neg_ratio=neg_ratio,
        min_area_px=min_area_px,
        min_vis_ratio=min_vis_ratio,
        tile_ext=tile_ext,
        seed=seed,
    )
    valid_stats = _process_split(
        "valid",
        valid_images,
        anns_by_img,
        categories,
        coco_json_path=coco_json_path,
        images_dir=img_root,
        split_dir=out_root / "valid",
        tile_size=tile_size,
        overlap=overlap,
        trigger_long_edge=trigger_long_edge,
        max_long_edge=max_long_edge,
        neg_ratio=neg_ratio,
        min_area_px=min_area_px,
        min_vis_ratio=min_vis_ratio,
        tile_ext=tile_ext,
        seed=seed,
    )

    stats = {
        "config": {
            "coco_json": str(coco_json_path),
            "images_dir": str(img_root) if img_root is not None else None,
            "output_dir": str(out_root),
            "val_ratio": val_ratio,
            "tile_size": tile_size,
            "overlap": overlap,
            "trigger_long_edge": trigger_long_edge,
            "max_long_edge": max_long_edge,
            "neg_ratio": neg_ratio,
            "min_area_px": min_area_px,
            "min_vis_ratio": min_vis_ratio,
            "tile_ext": tile_ext,
            "seed": seed,
        },
        "source_images": {
            "total": len(images),
            "train_count": len(train_images),
            "valid_count": len(valid_images),
            "train_image_ids": sorted(train_ids),
            "valid_image_ids": sorted(valid_ids),
            "zero_image_leakage": train_ids.isdisjoint(valid_ids),
        },
        "categories": [{"id": c["id"], "name": c["name"]} for c in categories],
        "splits": {
            "train": train_stats,
            "valid": valid_stats,
        },
    }
    stats_path = out_root / "dataset_stats.json"
    with open(stats_path, "w", encoding="utf-8") as fh:
        json.dump(stats, fh, indent=2)
    return stats


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Leakage-free image-first splitter and 640x640 tiled COCO dataset builder."
    )
    parser.add_argument("--coco-json", required=True, help="Path to source full-hide COCO JSON.")
    parser.add_argument(
        "--images-dir",
        default=None,
        help="Optional directory containing source images (falls back to JSON directory/absolute paths).",
    )
    parser.add_argument("--output-dir", required=True, help="Destination root for train/, valid/, dataset_stats.json.")
    parser.add_argument("--val-ratio", type=float, default=0.2, help="Fraction of full images assigned to valid.")
    parser.add_argument("--tile-size", type=int, default=640, help="Square tile width/height in pixels.")
    parser.add_argument("--overlap", type=float, default=0.20, help="Fractional overlap between adjacent tiles.")
    parser.add_argument(
        "--trigger-long-edge",
        type=int,
        default=2500,
        help="Standardize images whose long edge exceeds this threshold (matching inference).",
    )
    parser.add_argument(
        "--max-long-edge",
        type=int,
        default=2048,
        help="Target long edge when standardizing oversized images.",
    )
    parser.add_argument(
        "--neg-ratio",
        type=float,
        default=0.25,
        help="Target max fraction of clean negative tiles in each split.",
    )
    parser.add_argument("--min-area", type=float, default=16.0, help="Minimum clipped polygon area in tile pixels.")
    parser.add_argument(
        "--min-vis-ratio",
        type=float,
        default=0.15,
        help="Minimum retained fraction of an instance's area after clipping to a tile.",
    )
    parser.add_argument("--tile-ext", default=".jpg", help="Output tile image extension (.jpg or .png).")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for split and negative sampling.")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    stats = prepare_tiled_dataset(
        coco_json=args.coco_json,
        output_dir=args.output_dir,
        images_dir=args.images_dir,
        val_ratio=args.val_ratio,
        tile_size=args.tile_size,
        overlap=args.overlap,
        trigger_long_edge=args.trigger_long_edge,
        max_long_edge=args.max_long_edge,
        neg_ratio=args.neg_ratio,
        min_area_px=args.min_area,
        min_vis_ratio=args.min_vis_ratio,
        tile_ext=args.tile_ext,
        seed=args.seed,
    )
    tr = stats["splits"]["train"]
    va = stats["splits"]["valid"]
    print(
        f"Prepared tiled dataset -> {args.output_dir}\n"
        f"  Source images: {stats['source_images']['train_count']} train / {stats['source_images']['valid_count']} valid "
        f"(zero_leakage={stats['source_images']['zero_image_leakage']})\n"
        f"  Train tiles: {tr['total_tiles']} ({tr['positive_tiles']} pos, {tr['negative_tiles']} neg, "
        f"{tr['total_annotations']} anns)\n"
        f"  Valid tiles: {va['total_tiles']} ({va['positive_tiles']} pos, {va['negative_tiles']} neg, "
        f"{va['total_annotations']} anns)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
