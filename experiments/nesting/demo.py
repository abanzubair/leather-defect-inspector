"""CLI runner for Step 1: 1 hide, 1 cutting pattern, and 2 production order IDs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from PIL import Image

from experiments.core.device import clear_device_cache, load_rgb_image, select_device
from experiments.core.schema import DefectProposal, HideSegmentationResult, RefinedDefect
from experiments.stages.layer0_hide import (
    LabBaselineHideSegmenter,
    Sam2HideSegmenter,
    detect_topological_holes,
)
from experiments.stages.layer1_propose import RFDETRProposer, interior_prompt_point

from .optimizer import CuttingPattern, compare_orders_on_hide, optimize_pattern_placement
from .profiles import OrderProfileStore
from .uncertainty import run_mc_dropout_segmentation
from .visualize import render_nesting_comparison, render_single_order_nesting


def _holes_to_refined(hole_props: list[DefectProposal]) -> list[RefinedDefect]:
    refined: list[RefinedDefect] = []
    for idx, prop in enumerate(hole_props, start=1):
        if prop.mask is None:
            continue
        mask_u8 = (prop.mask > 0).astype("uint8")
        area_px = int(mask_u8.sum())
        cx, cy = prop.prompt_point_xy or interior_prompt_point(mask_u8, prop.box_xyxy)
        refined.append(
            RefinedDefect(
                defect_id=idx,
                label=prop.label,
                confidence=float(prop.score),
                box_xyxy=prop.box_xyxy,
                mask=mask_u8,
                area_px=area_px,
                centroid_px=(float(cx), float(cy)),
                sources=[prop.source],
                waypoints_px=[],
                metadata=dict(prop.metadata),
            )
        )
    return refined


def run_step1_demo(
    image_path: str | Path,
    *,
    single_order_id: str | None = None,
    strict_order_id: str = "ORD-AUTO-001",
    permissive_order_id: str = "ORD-FOOT-004",
    hide_method: str = "sam2",
    n_passes: int = 6,
    dropout_p: float = 0.06,
    pattern_w_px: int | None = None,
    pattern_h_px: int | None = None,
    pattern_shape: str = "rectangle",
    angle_step_deg: float | None = None,
    device: str | None = None,
    output_dir: str | Path = "experiments/eval/results/step1_demo",
) -> dict[str, Any]:
    """Execute the Step 1 uncertainty-propagated nesting demo on one hide."""
    img_path = Path(image_path)
    image_rgb = load_rgb_image(img_path)
    dev = select_device(device)

    # Layer 0: Isolate hide silhouette
    if hide_method == "sam2":
        hide_seg = Sam2HideSegmenter(device=dev)
        try:
            hide: HideSegmentationResult = hide_seg.segment(image_rgb)
        finally:
            hide_seg.unload()
            clear_device_cache(dev)
    else:
        hide = LabBaselineHideSegmenter().segment(image_rgb)

    hole_props = detect_topological_holes(image_rgb, hide)
    hole_defects = _holes_to_refined(hole_props)

    # Layer 1 (MC-Dropout): N stochastic forward passes for predictive variance map
    rf_prop = RFDETRProposer(device=dev, min_conf=0.18, optimize=False)
    try:
        rf_prop.load()
        mc_result = run_mc_dropout_segmentation(
            image_rgb,
            hide,
            rfdetr_model=rf_prop._model,
            n_passes=n_passes,
            dropout_p=dropout_p,
            min_conf=0.18,
            prob_threshold=0.18,
            deterministic_defects=hole_defects,
        )
    finally:
        rf_prop.unload()
        clear_device_cache(dev)

    if pattern_w_px and pattern_h_px:
        pattern = CuttingPattern.from_shape(
            pattern_shape,
            int(pattern_w_px),
            int(pattern_h_px),
            name=f"Cutting Panel ({pattern_shape})",
            angle_step_deg=angle_step_deg,
        )
    else:
        pattern = CuttingPattern.from_hide_fraction(
            hide,
            name=f"Cutting Panel ({pattern_shape})",
            shape=pattern_shape,
            angle_step_deg=angle_step_deg,
        )

    store = OrderProfileStore()
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = img_path.stem

    if single_order_id:
        profile = store.get(single_order_id)
        plan = optimize_pattern_placement(hide, mc_result, profile, pattern)
        vis_rgb = render_single_order_nesting(image_rgb, hide, plan)
        vis_path = out_dir / f"{stem}_{profile.profile_key}_nesting.png"
        Image.fromarray(vis_rgb).save(vis_path)
        report = {
            "mode": "single",
            "image_path": str(img_path),
            "image_shape": [int(image_rgb.shape[0]), int(image_rgb.shape[1])],
            "hide": hide.to_dict(),
            "mc_dropout": mc_result.to_dict(),
            "plan": plan.to_dict(),
            "visualization_path": str(vis_path),
        }
        json_path = out_dir / f"{stem}_{profile.profile_key}_report.json"
        json_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        report["json_path"] = str(json_path)
        return report

    comparison = compare_orders_on_hide(
        hide,
        mc_result,
        strict_order_id=strict_order_id,
        permissive_order_id=permissive_order_id,
        pattern=pattern,
        profile_store=store,
    )

    vis_rgb = render_nesting_comparison(image_rgb, hide, mc_result, comparison)
    vis_path = out_dir / f"{stem}_step1_comparison.png"
    Image.fromarray(vis_rgb).save(vis_path)

    report = {
        "mode": "compare",
        "image_path": str(img_path),
        "image_shape": [int(image_rgb.shape[0]), int(image_rgb.shape[1])],
        "hide": hide.to_dict(),
        "mc_dropout": mc_result.to_dict(),
        "comparison": comparison.to_dict(),
        "visualization_path": str(vis_path),
    }
    json_path = out_dir / f"{stem}_step1_report.json"
    json_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    report["json_path"] = str(json_path)
    return report


def _print_summary(report: dict[str, Any]) -> None:
    mc = report["mc_dropout"]
    print(f"\n=== Step 1 Demo: {report['image_path']} ===")
    print(
        f"MC-Dropout: N={mc['n_passes']}, p={mc['dropout_p']}, "
        f"max_var={mc['max_variance']:.5f}, nonzero_var_px={mc['nonzero_variance_px']:,}, "
        f"OOD={mc['ood_warning']} ({mc['ood_fraction']*100:.2f}%)"
    )

    if report.get("mode") == "single":
        pl = report["plan"]
        print(f"Pattern: {pl['pattern']['name']} ({pl['pattern']['width_px']}x{pl['pattern']['height_px']} px)")
        print(
            f"Order ({pl['profile']['order_id']} — {pl['profile']['grade_name']} | tau={pl['profile']['variance_tolerance']}): "
            f"usable={pl['severity']['usable_pct']:.2f}%, "
            f"best_cost={pl['best_placement']['total_cost'] if pl['best_placement'] else None}, "
            f"panels={pl['packed_count']} ({pl['material_utilization_pct']:.1f}%)"
        )
        print(f"\nSaved visual: {report['visualization_path']}")
        print(f"Saved report: {report['json_path']}")
        return

    comp = report["comparison"]
    sp = comp["strict_plan"]
    pp = comp["permissive_plan"]
    print(
        f"Pattern: {sp['pattern']['name']} ({sp['pattern']['width_px']}x{sp['pattern']['height_px']} px)"
    )
    print(
        f"Strict ({sp['profile']['order_id']} | tau={sp['profile']['variance_tolerance']}): "
        f"usable={sp['severity']['usable_pct']:.2f}%, "
        f"best_cost={sp['best_placement']['total_cost'] if sp['best_placement'] else None}, "
        f"panels={sp['packed_count']}"
    )
    print(
        f"Permissive ({pp['profile']['order_id']} | tau={pp['profile']['variance_tolerance']}): "
        f"usable={pp['severity']['usable_pct']:.2f}%, "
        f"best_cost={pp['best_placement']['total_cost'] if pp['best_placement'] else None}, "
        f"panels={pp['packed_count']}"
    )
    print(
        f"Placement shift between orders: {comp['center_shift_px']:.1f} px | "
        f"Panel delta: {comp['panel_count_delta']:+d}"
    )
    print("\nCandidate Placement Scores (Strict vs. Permissive):")
    hdr = f"{'ID':4s} {'Region':18s} {'Box':21s} {'MeanVar':9s} | {'Strict Total':12s} {'(Unc)':7s} {'OK':4s} | {'Perm Total':12s} {'(Unc)':7s} {'OK':4s}"
    print(hdr)
    print("-" * len(hdr))
    for row in comp["shared_candidate_table"]:
        s = row["strict"]
        p = row["permissive"]
        s_tot = "INF" if s["total_cost"] is None else f"{s['total_cost']:.2f}"
        p_tot = "INF" if p["total_cost"] is None else f"{p['total_cost']:.2f}"
        print(
            f"{row['candidate_id']:4s} {row['label'][:18]:18s} {str(row['box_xyxy']):21s} "
            f"{row['mean_variance']:9.5f} | {s_tot:12s} {s['uncertainty_cost']:7.2f} {str(s['compliant']):4s} | "
            f"{p_tot:12s} {p['uncertainty_cost']:7.2f} {str(p['compliant']):4s}"
        )
    print(f"\nSaved visual: {report['visualization_path']}")
    print(f"Saved report: {report['json_path']}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Step 1 MC-Dropout & Order-Keyed Nesting Demo")
    parser.add_argument("--image", default="sample_images/gptALL.png")
    parser.add_argument("--order", default=None, help="Run a single order ID only (e.g. ORD-AUTO-001)")
    parser.add_argument("--strict-order", default="ORD-AUTO-001")
    parser.add_argument("--permissive-order", default="ORD-FOOT-004")
    parser.add_argument("--hide-method", default="sam2", choices=["sam2", "lab"])
    parser.add_argument("--passes", type=int, default=6)
    parser.add_argument("--dropout-p", type=float, default=0.06)
    parser.add_argument("--pattern-w", type=int, default=None)
    parser.add_argument("--pattern-h", type=int, default=None)
    parser.add_argument(
        "--pattern-shape",
        default="rectangle",
        choices=["rectangle", "shoe_vamp", "seat_bolster", "l_gusset", "trapezoid", "hexagon"],
    )
    parser.add_argument("--angle-step", type=float, default=None, help="Rotation step in degrees (e.g. 30)")
    parser.add_argument("--device", default=None)
    parser.add_argument("--output-dir", default="experiments/eval/results/step1_demo")
    args = parser.parse_args()

    report = run_step1_demo(
        args.image,
        single_order_id=args.order,
        strict_order_id=args.strict_order,
        permissive_order_id=args.permissive_order,
        hide_method=args.hide_method,
        n_passes=args.passes,
        dropout_p=args.dropout_p,
        pattern_w_px=args.pattern_w,
        pattern_h_px=args.pattern_h,
        pattern_shape=args.pattern_shape,
        angle_step_deg=args.angle_step,
        device=args.device,
        output_dir=args.output_dir,
    )
    _print_summary(report)


if __name__ == "__main__":
    main()
