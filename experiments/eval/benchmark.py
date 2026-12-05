"""CLI benchmark harness for leather defect inspection pipelines."""

from __future__ import annotations

import argparse
import importlib
import json
import sys
from pathlib import Path
from typing import Any, Callable

from experiments.core.device import clear_device_cache, load_rgb_image
from experiments.core.schema import InspectionResult
from experiments.eval.manifest import SampleSpec, get_manifest
from experiments.eval.metrics import (
    build_comparison_summary,
    format_scorecard_table,
    summarize_results,
)
from experiments.eval.visualize import (
    render_anomaly_overlay,
    render_comparison_panel,
    render_gallery_sheet,
    render_inspection_hud,
)

ALL_MODES = ("baseline", "ungated", "sam3_hybrid")


def _resolve_runner(
    mode: str,
    device: str | None = None,
    config_path: str | None = None,
) -> Callable[[list[Path]], list[InspectionResult]]:
    """Dynamically resolve ``run_baseline`` or ``run_hybrid`` from ``experiments.pipelines``."""
    if mode == "baseline":
        mod = importlib.import_module("experiments.pipelines.run_baseline")
        for attr in ("run_baseline", "run_baseline_pipeline", "inspect_images"):
            fn = getattr(mod, attr, None)
            if callable(fn):
                def _call_baseline(paths: list[Path], _fn=fn) -> list[InspectionResult]:
                    try:
                        return _fn(paths, device=device)
                    except TypeError:
                        return _fn([str(p) for p in paths])

                return _call_baseline
        runner_cls = getattr(mod, "BaselinePipeline", None) or getattr(mod, "BaselineRunner", None)
        if runner_cls is not None:
            def _call_cls(paths: list[Path], _cls=runner_cls) -> list[InspectionResult]:
                runner = _cls(device=device) if device else _cls()
                try:
                    return [runner.inspect(str(p)) for p in paths]
                finally:
                    if hasattr(runner, "unload"):
                        runner.unload()

            return _call_cls
        raise AttributeError(
            "experiments.pipelines.run_baseline must expose run_baseline(...) or BaselineRunner"
        )

    mod = importlib.import_module("experiments.pipelines.run_hybrid")
    for attr in ("run_hybrid", "run_hybrid_pipeline"):
        fn = getattr(mod, attr, None)
        if callable(fn):
            def _call_hybrid(paths: list[Path], _fn=fn) -> list[InspectionResult]:
                kwargs: dict[str, Any] = {"preset": mode}
                if device is not None:
                    kwargs["device"] = device
                if config_path is not None:
                    kwargs["config_path"] = config_path
                try:
                    return _fn(paths, **kwargs)
                except TypeError:
                    return _fn([str(p) for p in paths], preset=mode)

            return _call_hybrid

    runner_cls = getattr(mod, "HybridPipeline", None) or getattr(mod, "HybridRunner", None)
    if runner_cls is not None:
        def _call_hybrid_cls(paths: list[Path], _cls=runner_cls) -> list[InspectionResult]:
            kwargs: dict[str, Any] = {"preset": mode}
            if device is not None:
                kwargs["device"] = device
            if config_path is not None:
                kwargs["config_path"] = config_path
            runner = _cls(**kwargs)
            try:
                return [runner.inspect(str(p)) for p in paths]
            finally:
                if hasattr(runner, "unload"):
                    runner.unload()

        return _call_hybrid_cls

    raise AttributeError(
        "experiments.pipelines.run_hybrid must expose run_hybrid(...) or HybridPipeline"
    )


def _render_mode_visuals(
    mode: str,
    entries: list[tuple[SampleSpec, Path]],
    results: list[InspectionResult],
    scorecard: dict[str, Any],
    output_dir: Path,
    baseline_results_by_id: dict[str, InspectionResult] | None = None,
) -> None:
    """Save per-image comparison PNGs and a mode gallery contact sheet."""
    mode_dir = output_dir / mode
    mode_dir.mkdir(parents=True, exist_ok=True)
    compare_dir = output_dir / "comparisons"

    pass_map = {
        item["sample_id"]: bool(item["passed"])
        for item in scorecard.get("per_image", [])
    }

    gallery_tiles: list[tuple[str, Any, bool]] = []
    for (spec, img_path), res in zip(entries, results):
        rgb = load_rgb_image(img_path)
        mode_hud = render_inspection_hud(rgb, res, title_prefix=mode)
        panels: list[tuple[str, Any]] = []

        if baseline_results_by_id and spec.sample_id in baseline_results_by_id and mode != "baseline":
            base_res = baseline_results_by_id[spec.sample_id]
            base_hud = render_inspection_hud(rgb, base_res, title_prefix="baseline")
            panels.append(("Baseline", base_hud))

        panels.append((mode, mode_hud))

        if res.anomaly_map is not None:
            sil = getattr(res.hide, "silhouette_mask", None)
            anom_img = render_anomaly_overlay(rgb, res.anomaly_map, hide_mask=sil)
            panels.append(("DINOv2 Anomaly", anom_img))

        render_comparison_panel(rgb, panels, mode_dir / f"{spec.sample_id}.png")

        if baseline_results_by_id and spec.sample_id in baseline_results_by_id and mode != "baseline":
            compare_dir.mkdir(parents=True, exist_ok=True)
            render_comparison_panel(
                rgb,
                panels,
                compare_dir / f"{spec.sample_id}_{mode}_vs_baseline.png",
            )

        caption = f"{spec.sample_id} (d={len(res.defects)})"
        gallery_tiles.append((caption, mode_hud, pass_map.get(spec.sample_id, True)))

    render_gallery_sheet(gallery_tiles, output_dir / f"{mode}_gallery.png")


def run_benchmark(
    modes: list[str],
    sample_dir: str | Path = "sample_images",
    output_dir: str | Path = "experiments/eval/results",
    device: str | None = None,
    config_path: str | None = None,
    only: list[str] | None = None,
    limit: int | None = None,
    visualize: bool = True,
) -> dict[str, dict[str, Any]]:
    """Run one or more inspection modes over ``sample_images/`` and save scorecards."""
    entries = get_manifest(sample_dir=sample_dir, verify_exists=False, only=only)
    if limit is not None and limit > 0:
        entries = entries[:limit]
    if not entries:
        raise RuntimeError(f"No matching sample images found in {sample_dir}.")

    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    paths = [path for _, path in entries]
    specs_by_path = {str(path): spec for spec, path in entries}
    for spec, path in entries:
        specs_by_path[str(path.resolve())] = spec

    scorecards: dict[str, dict[str, Any]] = {}
    results_by_mode: dict[str, dict[str, InspectionResult]] = {}

    for mode in modes:
        print(f"[benchmark] Running mode={mode} on {len(paths)} images...")
        runner = _resolve_runner(mode, device=device, config_path=config_path)
        results = runner(paths)
        clear_device_cache(device)

        if len(results) != len(entries):
            raise RuntimeError(
                f"Mode {mode!r} returned {len(results)} results for {len(entries)} inputs."
            )

        scorecard = summarize_results(results, specs_by_path=specs_by_path, mode=mode)
        scorecard_path = out_root / f"{mode}_scorecard.json"
        with scorecard_path.open("w", encoding="utf-8") as fh:
            json.dump(scorecard, fh, indent=2)
        print(f"[benchmark] Saved scorecard -> {scorecard_path}")

        scorecards[mode] = scorecard
        results_by_mode[mode] = {
            spec.sample_id: res for (spec, _), res in zip(entries, results)
        }

        if visualize:
            _render_mode_visuals(
                mode=mode,
                entries=entries,
                results=results,
                scorecard=scorecard,
                output_dir=out_root,
                baseline_results_by_id=results_by_mode.get("baseline"),
            )
            print(f"[benchmark] Saved gallery -> {out_root / f'{mode}_gallery.png'}")

    if len(scorecards) > 1:
        summary_path = out_root / "comparison_summary.json"
        with summary_path.open("w", encoding="utf-8") as fh:
            json.dump(build_comparison_summary(scorecards), fh, indent=2)
        print(f"[benchmark] Saved cross-mode summary -> {summary_path}")

    print("\n" + format_scorecard_table(scorecards))
    return scorecards


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Benchmark leather defect inspection modes on sample_images/."
    )
    parser.add_argument(
        "--mode",
        choices=["baseline", "ungated", "sam3_hybrid", "fast_anomaly", "all"],
        default="all",
        help="Pipeline mode to evaluate (default: all).",
    )
    parser.add_argument(
        "--sample-dir",
        default="sample_images",
        help="Directory containing sample images (default: sample_images).",
    )
    parser.add_argument(
        "--output-dir",
        default="experiments/eval/results",
        help="Directory to write scorecards and visual comparisons.",
    )
    parser.add_argument(
        "--device",
        default=None,
        help="Optional compute device override (e.g. xpu, cpu).",
    )
    parser.add_argument(
        "--config",
        default=None,
        help="Optional YAML config path override.",
    )
    parser.add_argument(
        "--only",
        default=None,
        help="Comma-separated sample_id or filename substrings to filter.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional limit on number of images to run.",
    )
    parser.add_argument(
        "--no-viz",
        action="store_true",
        help="Skip generating PNG comparison sheets and galleries.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    modes = list(ALL_MODES) if args.mode == "all" else [args.mode]
    only_tokens = args.only.split(",") if args.only else None
    run_benchmark(
        modes=modes,
        sample_dir=args.sample_dir,
        output_dir=args.output_dir,
        device=args.device,
        config_path=args.config,
        only=only_tokens,
        limit=args.limit,
        visualize=not args.no_viz,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
