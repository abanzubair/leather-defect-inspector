"""Evaluation metrics aggregation for leather defect inspection benchmarks."""

from __future__ import annotations

import statistics
from typing import Any

import cv2
import numpy as np

from experiments.core.device import load_rgb_image
from experiments.core.schema import InspectionResult
from experiments.eval.manifest import SampleSpec, match_spec_for_path


def canonicalize_label(label: str) -> str:
    """Normalize raw proposer/refiner labels into canonical defect families."""
    norm = str(label).strip().lower().replace("_", " ").replace("-", " ")
    if any(tok in norm for tok in ("hole", "poke", "puncture", "cutout")):
        return "hole"
    if any(tok in norm for tok in ("scratch", "scuff", "scrape", "abrasion")):
        return "scratch"
    if any(tok in norm for tok in ("cut", "tear", "slit", "slash")):
        return "cut"
    if any(tok in norm for tok in ("glue", "adhesive", "resin", "residue")):
        return "glue"
    if any(tok in norm for tok in ("fold", "crease", "wrinkle", "crumple")):
        return "fold"
    if any(tok in norm for tok in ("color", "stain", "discolor", "spot", "blotch")):
        return "color"
    if "anomaly" in norm:
        return "surface_anomaly"
    return norm or "unknown"


def _compute_hide_area_frac(result: InspectionResult) -> float:
    """Return fraction of total image area covered by the hide silhouette mask."""
    h, w = result.image_shape
    total_px = max(1, int(h) * int(w))
    sil = getattr(result.hide, "silhouette_mask", None)
    if sil is None or sil.size == 0:
        sil = getattr(result.hide, "hide_mask", None)
    if sil is None or sil.size == 0:
        return 0.0
    return float(np.count_nonzero(np.asarray(sil) > 0)) / float(total_px)


def _check_greywood_green_tag_excluded(result: InspectionResult) -> dict[str, Any]:
    """Check whether bright green tag pixels in greyWoodBG are excluded from hide mask."""
    sil = getattr(result.hide, "silhouette_mask", None)
    if sil is None or sil.size == 0:
        return {"checked": False, "excluded": False, "green_inside_px": 0, "green_total_px": 0}
    try:
        rgb = load_rgb_image(result.image_path)
    except Exception:
        return {"checked": False, "excluded": False, "green_inside_px": 0, "green_total_px": 0}

    mask_bool = np.asarray(sil) > 0
    if mask_bool.shape != rgb.shape[:2]:
        mask_bool = (
            cv2.resize(
                mask_bool.astype(np.uint8),
                (rgb.shape[1], rgb.shape[0]),
                interpolation=cv2.INTER_NEAREST,
            )
            > 0
        )

    r = rgb[:, :, 0].astype(np.int16)
    g = rgb[:, :, 1].astype(np.int16)
    b = rgb[:, :, 2].astype(np.int16)
    green_tag = (g > 110) & ((g - r) > 30) & ((g - b) > 25)
    total_green = int(np.count_nonzero(green_tag))
    if total_green == 0:
        return {"checked": True, "excluded": True, "green_inside_px": 0, "green_total_px": 0}

    inside_green = int(np.count_nonzero(green_tag & mask_bool))
    inside_frac = inside_green / float(total_green)
    return {
        "checked": True,
        "excluded": inside_frac < 0.15,
        "green_inside_px": inside_green,
        "green_total_px": total_green,
        "green_inside_frac": round(inside_frac, 4),
    }


def _check_test3_black_bag(result: InspectionResult, hide_area_frac: float) -> dict[str, Any]:
    """Verify test3 hide mask isolated the dark quilted bag rather than the brighter desk."""
    base_ok = bool(0.18 <= hide_area_frac <= 0.75 and not result.hide.is_full_frame)
    sil = getattr(result.hide, "silhouette_mask", None)
    if sil is None or sil.size == 0:
        return {"checked": False, "bag_isolated": False}

    try:
        rgb = load_rgb_image(result.image_path)
    except Exception:
        return {"checked": False, "bag_isolated": base_ok}

    mask_bool = np.asarray(sil) > 0
    if mask_bool.shape != rgb.shape[:2]:
        mask_bool = (
            cv2.resize(
                mask_bool.astype(np.uint8),
                (rgb.shape[1], rgb.shape[0]),
                interpolation=cv2.INTER_NEAREST,
            )
            > 0
        )

    if not np.any(mask_bool) or np.all(mask_bool):
        return {"checked": True, "bag_isolated": False}

    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    L_star = lab[:, :, 0] * (100.0 / 255.0)
    mean_L_in = float(L_star[mask_bool].mean())
    mean_L_out = float(L_star[~mask_bool].mean())

    h, w = mask_bool.shape
    bag_core = mask_bool[int(0.25 * h) : int(0.75 * h), int(0.20 * w) : int(0.60 * w)]
    bag_core_cov = float(bag_core.mean()) if bag_core.size > 0 else 0.0

    # Black quilted bag is markedly darker (L* ~ 26) than desk/wood (L* ~ 41+) and fills center-left.
    bag_isolated = bool(
        base_ok
        and mean_L_in < 32.0
        and (mean_L_in + 5.0) < mean_L_out
        and bag_core_cov >= 0.50
    )
    return {
        "checked": True,
        "bag_isolated": bag_isolated,
        "mean_L_inside": round(mean_L_in, 2),
        "mean_L_outside": round(mean_L_out, 2),
        "bag_core_coverage": round(bag_core_cov, 4),
    }


def summarize_results(
    results: list[InspectionResult],
    specs_by_path: dict[str, SampleSpec] | None = None,
    mode: str = "unknown",
) -> dict[str, Any]:
    """Aggregate a list of ``InspectionResult`` objects into a structured scorecard."""
    per_image: list[dict[str, Any]] = []

    clean_total = 0
    clean_pass = 0
    clean_fp_total = 0
    clean_fp_by_image: dict[str, int] = {}

    defective_total = 0
    defective_hits = 0
    defective_detections_total = 0

    full_frame_total = 0
    full_frame_ok = 0

    whatsapp_count = 0
    whatsapp_fp_total = 0
    whatsapp_pass = 0
    belt_holes_fp = 0

    latencies_ms: list[float] = []
    peak_memories_mb: list[float] = []

    mvtec_class_hits: dict[str, dict[str, Any]] = {}
    key_multi_defect: dict[str, Any] = {}
    hide_health: dict[str, Any] = {}

    for res in results:
        spec = (
            specs_by_path.get(res.image_path)
            if specs_by_path is not None
            else None
        ) or match_spec_for_path(res.image_path)

        sample_id = spec.sample_id if spec is not None else res.image_path
        is_clean = spec.is_clean if spec is not None else False
        has_bg = spec.has_background if spec is not None else True
        category = spec.category if spec is not None else "unknown"

        defect_count = len(res.defects)
        raw_labels = [d.label for d in res.defects]
        canonical_classes = sorted({canonicalize_label(lbl) for lbl in raw_labels})
        hide_area_frac = _compute_hide_area_frac(res)
        hole_count = sum(1 for lbl in raw_labels if canonicalize_label(lbl) == "hole")

        latencies_ms.append(float(res.total_latency_ms))
        peak_memories_mb.append(float(res.peak_memory_mb))

        hide_in_range = True
        if spec is not None:
            hide_in_range = (
                spec.expected_min_hide_frac <= hide_area_frac <= spec.expected_max_hide_frac
            )

        if spec is not None:
            if not has_bg:
                full_frame_total += 1
                if res.hide.is_full_frame or hide_area_frac >= 0.90:
                    full_frame_ok += 1

            if is_clean:
                clean_total += 1
                clean_fp_total += defect_count
                if defect_count == 0:
                    clean_pass += 1
                else:
                    clean_fp_by_image[sample_id] = defect_count
            else:
                defective_total += 1
                defective_detections_total += defect_count
                if defect_count >= 1:
                    defective_hits += 1

            if "whatsapp_product" in spec.key_checks:
                whatsapp_count += 1
                whatsapp_fp_total += defect_count
                if defect_count == 0 and hide_in_range:
                    whatsapp_pass += 1
            if "low_fp_belt_holes" in spec.key_checks:
                belt_holes_fp += defect_count

            if "mvtec_class_match" in spec.key_checks and spec.expected_defect_types:
                expected_cls = canonicalize_label(spec.expected_defect_types[0])
                mvtec_class_hits[sample_id] = {
                    "expected_class": expected_cls,
                    "defect_count": defect_count,
                    "detected_classes": canonical_classes,
                    "hit": defect_count >= 1,
                    "exact_class_match": expected_cls in canonical_classes,
                }

            if sample_id == "gptALL":
                expected_set = {canonicalize_label(c) for c in spec.expected_defect_types}
                matched = sorted(expected_set & set(canonical_classes))
                key_multi_defect["gptALL"] = {
                    "defect_count": defect_count,
                    "raw_labels": raw_labels,
                    "canonical_classes": canonical_classes,
                    "expected_classes": sorted(expected_set),
                    "matched_expected_classes": matched,
                    "class_diversity": len(canonical_classes),
                    "expected_class_coverage": round(
                        len(matched) / float(max(1, len(expected_set))), 4
                    ),
                }
            elif sample_id == "test2":
                key_multi_defect["test2"] = {
                    "defect_count": defect_count,
                    "raw_labels": raw_labels,
                    "canonical_classes": canonical_classes,
                    "meets_multi_hit": defect_count >= 2,
                }

            if sample_id == "test3":
                bag_check = _check_test3_black_bag(res, hide_area_frac)
                hide_health["test3_black_bag"] = {
                    "hide_area_frac": round(hide_area_frac, 4),
                    "is_full_frame": bool(res.hide.is_full_frame),
                    "method": res.hide.method,
                    "defect_count": defect_count,
                    "bag_check": bag_check,
                    "passed": bool(bag_check.get("bag_isolated", False)),
                }
            elif sample_id == "test4":
                hide_health["test4_clean_dark"] = {
                    "hide_area_frac": round(hide_area_frac, 4),
                    "is_full_frame": bool(res.hide.is_full_frame),
                    "method": res.hide.method,
                    "defect_count": defect_count,
                    "hole_count": hole_count,
                    "passed": bool(
                        defect_count == 0
                        and hole_count == 0
                        and 0.30 <= hide_area_frac <= 0.85
                    ),
                }
            elif sample_id == "greyWoodBG":
                green_check = _check_greywood_green_tag_excluded(res)
                hide_health["greyWoodBG"] = {
                    "hide_area_frac": round(hide_area_frac, 4),
                    "is_full_frame": bool(res.hide.is_full_frame),
                    "method": res.hide.method,
                    "defect_count": defect_count,
                    "hole_count": hole_count,
                    "green_tag_check": green_check,
                    "passed": bool(
                        0.15 <= hide_area_frac <= 0.80
                        and hole_count >= 1
                        and green_check.get("excluded", False)
                    ),
                }

        if is_clean:
            image_passed = defect_count == 0 and hide_in_range
        else:
            min_req = max(1, spec.expected_min_defects) if spec is not None else 1
            image_passed = defect_count >= min_req and hide_in_range

        if sample_id == "test3" and "test3_black_bag" in hide_health:
            image_passed = image_passed and bool(hide_health["test3_black_bag"]["passed"])
        elif sample_id == "greyWoodBG" and "greyWoodBG" in hide_health:
            image_passed = image_passed and bool(hide_health["greyWoodBG"]["passed"])

        per_image.append(
            {
                "sample_id": sample_id,
                "category": category,
                "image_path": res.image_path,
                "is_clean": is_clean,
                "has_background": has_bg,
                "passed": bool(image_passed),
                "defect_count": defect_count,
                "raw_labels": raw_labels,
                "canonical_classes": canonical_classes,
                "hole_count": hole_count,
                "hide_area_frac": round(hide_area_frac, 4),
                "is_full_frame": bool(res.hide.is_full_frame),
                "hide_method": res.hide.method,
                "usable_leather_pct": round(float(res.usable_leather_pct), 2),
                "total_latency_ms": round(float(res.total_latency_ms), 2),
                "peak_memory_mb": round(float(res.peak_memory_mb), 2),
                "stage_timings_ms": {
                    str(k): round(float(v), 2) for k, v in res.stage_timings_ms.items()
                },
                "inspection": res.to_dict(),
            }
        )

    hide_health["full_frame_accuracy"] = (
        round(full_frame_ok / float(full_frame_total), 4) if full_frame_total > 0 else None
    )
    hide_health["whatsapp_products"] = {
        "count": whatsapp_count,
        "pass_count": whatsapp_pass,
        "fp_total": whatsapp_fp_total,
        "belt_holes_fp": belt_holes_fp,
    }

    mean_lat = statistics.fmean(latencies_ms) if latencies_ms else 0.0
    med_lat = statistics.median(latencies_ms) if latencies_ms else 0.0
    max_lat = max(latencies_ms) if latencies_ms else 0.0
    total_lat = sum(latencies_ms)
    max_mem = max(peak_memories_mb) if peak_memories_mb else 0.0
    mean_mem = statistics.fmean(peak_memories_mb) if peak_memories_mb else 0.0

    return {
        "mode": mode,
        "counts": {
            "total_images": len(results),
            "clean_images": clean_total,
            "defective_images": defective_total,
        },
        "clean_metrics": {
            "clean_pass_count": clean_pass,
            "clean_pass_rate": round(clean_pass / float(clean_total), 4)
            if clean_total > 0
            else None,
            "clean_total_fp": clean_fp_total,
            "clean_fp_by_image": clean_fp_by_image,
        },
        "defective_metrics": {
            "defective_hit_count": defective_hits,
            "defective_recall": round(defective_hits / float(defective_total), 4)
            if defective_total > 0
            else None,
            "defective_total_detections": defective_detections_total,
            "mvtec_class_hits": mvtec_class_hits,
        },
        "key_multi_defect": key_multi_defect,
        "hide_health": hide_health,
        "performance": {
            "mean_latency_ms": round(mean_lat, 2),
            "median_latency_ms": round(med_lat, 2),
            "max_latency_ms": round(max_lat, 2),
            "total_latency_ms": round(total_lat, 2),
            "peak_memory_mb": round(max_mem, 2),
            "mean_peak_memory_mb": round(mean_mem, 2),
        },
        "per_image": per_image,
    }


def build_comparison_summary(scorecards: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Build a compact cross-mode comparison table dictionary."""
    comparison: dict[str, Any] = {}
    for mode, sc in scorecards.items():
        clean_m = sc.get("clean_metrics", {})
        def_m = sc.get("defective_metrics", {})
        multi = sc.get("key_multi_defect", {})
        hide = sc.get("hide_health", {})
        perf = sc.get("performance", {})

        comparison[mode] = {
            "clean_pass_rate": clean_m.get("clean_pass_rate"),
            "clean_total_fp": clean_m.get("clean_total_fp"),
            "defective_recall": def_m.get("defective_recall"),
            "gptALL_defects": multi.get("gptALL", {}).get("defect_count"),
            "gptALL_classes": multi.get("gptALL", {}).get("canonical_classes"),
            "test2_defects": multi.get("test2", {}).get("defect_count"),
            "test3_hide_frac": hide.get("test3_black_bag", {}).get("hide_area_frac"),
            "test3_passed": hide.get("test3_black_bag", {}).get("passed"),
            "test4_fp": hide.get("test4_clean_dark", {}).get("defect_count"),
            "greyWoodBG_passed": hide.get("greyWoodBG", {}).get("passed"),
            "whatsapp_fp": hide.get("whatsapp_products", {}).get("fp_total"),
            "mean_latency_ms": perf.get("mean_latency_ms"),
            "max_latency_ms": perf.get("max_latency_ms"),
            "peak_memory_mb": perf.get("peak_memory_mb"),
        }
    return comparison


def format_scorecard_table(scorecards: dict[str, dict[str, Any]]) -> str:
    """Format one or more mode scorecards as a readable terminal summary table."""
    lines: list[str] = []
    header = (
        f"{'Mode':<14} | {'CleanPass':>9} | {'CleanFP':>7} | {'DefRecall':>9} | "
        f"{'gptALL':>6} | {'test2':>5} | {'test3_ok':>8} | {'test4_FP':>8} | "
        f"{'WA_FP':>5} | {'MeanMs':>8} | {'PeakMB':>8}"
    )
    lines.append(header)
    lines.append("-" * len(header))

    comp = build_comparison_summary(scorecards)
    for mode, row in comp.items():
        cpr = f"{row['clean_pass_rate'] * 100:.1f}%" if row["clean_pass_rate"] is not None else "n/a"
        dr = f"{row['defective_recall'] * 100:.1f}%" if row["defective_recall"] is not None else "n/a"
        t3 = "PASS" if row["test3_passed"] else "FAIL"
        lines.append(
            f"{mode:<14} | {cpr:>9} | {str(row['clean_total_fp']):>7} | {dr:>9} | "
            f"{str(row['gptALL_defects']):>6} | {str(row['test2_defects']):>5} | "
            f"{t3:>8} | {str(row['test4_fp']):>8} | "
            f"{str(row['whatsapp_fp']):>5} | {str(row['mean_latency_ms']):>8} | "
            f"{str(row['peak_memory_mb']):>8}"
        )
    return "\n".join(lines)
