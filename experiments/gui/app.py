"""FastAPI backend for the Stop-Inspect-Plotter leather defect inspection GUI."""

from __future__ import annotations

import base64
from collections import OrderedDict
from collections.abc import Callable
import inspect
import io
import json
from pathlib import Path
import threading
import time
from typing import Any
import uuid

import cv2
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
import numpy as np
from PIL import Image
from pydantic import BaseModel, Field

from experiments.core.device import (
    clear_device_cache,
    get_memory_stats_mb,
    load_rgb_image,
    select_device,
)
from experiments.core.schema import DefectProposal, HideSegmentationResult, InspectionResult, RefinedDefect
from experiments.eval.visualize import render_anomaly_overlay, render_inspection_hud
from experiments.gcode import (
    DEFAULT_GUI_CALIBRATION_DIR,
    GcodeResult,
    GcodeSettings,
    PlotterCalibration,
    compute_homography_from_points,
    generate_gcode,
    load_plotter_calibration,
    save_plotter_calibration,
)
from experiments.nesting import (
    POLYGON_SHAPE_PRESETS,
    CuttingPattern,
    OrderProfileStore,
    compare_orders_on_hide,
    list_polygon_presets,
    optimize_pattern_placement,
    render_nesting_comparison,
    render_single_order_nesting,
    run_mc_dropout_segmentation,
)
from experiments.pipelines import BaselineRunner
from experiments.pipelines.run_hybrid import VALID_PRESETS, HybridPipeline
from experiments.stages.layer0_hide import (
    LabBaselineHideSegmenter,
    Sam2HideSegmenter,
    Sam3HideSegmenter,
    detect_topological_holes,
)
from experiments.stages.layer1_propose import RFDETRProposer, interior_prompt_point

GUI_DIR = Path(__file__).resolve().parent
TEMPLATES_DIR = GUI_DIR / "templates"
STATIC_DIR = GUI_DIR / "static"
WORKSPACE_ROOT = GUI_DIR.parent.parent
SAMPLE_IMAGES_DIR = WORKSPACE_ROOT / "sample_images"
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".avif", ".webp", ".bmp"}

PRESET_CATALOG = [
    {
        "id": "ungated",
        "label": "Ungated Hybrid (Recommended — 81.8% clean pass, 100% recall)",
        "description": "SAM 2.1 hide + topological holes + DINOv2 anomaly + GroundingDINO + RF-DETR + SAM 2.1 refinement.",
    },
    {
        "id": "sam2_sam3",
        "label": "SAM 2.1 Hide + SAM 3 Defects (Sharpest defect masks)",
        "description": "SAM 2.1 hide isolation paired with SAM 3 concept defect segmentation + DINOv2 + RF-DETR.",
    },
    {
        "id": "sam3_hybrid",
        "label": "Full SAM 3 Hybrid",
        "description": "SAM 3 hide isolation + SAM 3 concept defect segmentation + DINOv2 + RF-DETR + SAM 2.1 refinement.",
    },
    {
        "id": "fast_anomaly",
        "label": "Fast Anomaly (Stop-and-shoot quick pass)",
        "description": "Lab/Calibrated hide + topological holes + DINOv2 anomaly + RF-DETR (no GroundingDINO/SAM 3).",
    },
    {
        "id": "baseline",
        "label": "Baseline (Original RF-DETR)",
        "description": "Original leather_defect_detector baseline for side-by-side comparison.",
    },
]

HIDE_METHOD_OPTIONS = [
    {"id": "auto", "label": "Auto (Preset default)"},
    {"id": "sam2", "label": "SAM 2.1 Universal Hide"},
    {"id": "sam3", "label": "SAM 3 Prompted Hide"},
    {"id": "calibrated", "label": "Calibrated Conveyor / Lab Mask (Fastest)"},
    {"id": "lab", "label": "Classical CIE Lab + GrabCut"},
]


class CalibrationUpdatePayload(BaseModel):
    """Calibration update payload from the Web GUI."""

    px_per_mm: float = Field(default=2.0, gt=0.0)
    belt_travel_mm: list[float] = Field(default_factory=lambda: [0.0, 0.0], min_length=2, max_length=2)
    plotter_offset_mm: list[float] = Field(default_factory=lambda: [0.0, 0.0], min_length=2, max_length=2)
    swap_xy: bool = False
    flip_x: bool = False
    flip_y: bool = False
    bed_width_mm: float = Field(default=600.0, ge=10.0)
    bed_height_mm: float = Field(default=600.0, ge=10.0)
    homography_image_points: list[list[float]] | None = None
    homography_width_mm: float | None = Field(default=None, gt=0.0)
    homography_height_mm: float | None = Field(default=None, gt=0.0)
    clear_homography: bool = False
    belt_roi_points: list[list[float]] | None = None
    clear_belt_roi: bool = False
    bg_color: list[int] | None = None
    clear_bg_color: bool = False
    bg_tol: float = Field(default=30.0, ge=1.0)
    empty_belt_tol: float = Field(default=18.0, ge=1.0)


class GcodeRegeneratePayload(BaseModel):
    """Recompute G-code for an existing inspection job without re-running AI."""

    job_id: str
    gcode_settings: dict[str, Any] = Field(default_factory=dict)
    calibration_override: dict[str, Any] | None = None


def _encode_rgb_data_uri(image_rgb: np.ndarray, fmt: str = "PNG") -> str:
    buf = io.BytesIO()
    Image.fromarray(np.asarray(image_rgb, dtype=np.uint8)).save(buf, format=fmt)
    encoded = base64.b64encode(buf.getvalue()).decode("ascii")
    mime = "image/jpeg" if fmt.upper() == "JPEG" else "image/png"
    return f"data:{mime};base64,{encoded}"


def _decode_upload_rgb(raw_bytes: bytes) -> np.ndarray:
    try:
        with Image.open(io.BytesIO(raw_bytes)) as img:
            return np.array(img.convert("RGB"), dtype=np.uint8)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid image upload: {exc}") from exc


def _list_sample_images() -> list[str]:
    if not SAMPLE_IMAGES_DIR.is_dir():
        return []
    found: list[str] = []
    for p in sorted(SAMPLE_IMAGES_DIR.rglob("*")):
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS:
            found.append(p.relative_to(SAMPLE_IMAGES_DIR).as_posix())
    return found


def _resolve_sample_image(sample_path: str) -> Path:
    cleaned = sample_path.strip().lstrip("/\\")
    if cleaned.startswith("sample_images/"):
        cleaned = cleaned[len("sample_images/") :]
    candidate = (SAMPLE_IMAGES_DIR / cleaned).resolve()
    root = SAMPLE_IMAGES_DIR.resolve()
    if root not in candidate.parents or not candidate.is_file():
        raise HTTPException(status_code=404, detail=f"Sample image not found: {sample_path}")
    return candidate


def _build_calibrated_hide(
    image_rgb: np.ndarray,
    cal: PlotterCalibration,
    empty_belt_rgb: np.ndarray | None,
) -> HideSegmentationResult:
    """Fast calibrated conveyor-belt hide mask using saved ROI/bg_color/empty belt."""
    from experiments.stages.layer0_hide._classical_mask import (
        create_leather_mask,
        fill_outer_contour,
    )

    t0 = time.perf_counter()
    raw_mask = create_leather_mask(
        image_rgb,
        fill_holes=False,
        bg_color=cal.bg_color,
        bg_tol=cal.bg_tol,
        belt_roi_points=cal.belt_roi_points,
        empty_belt_rgb=empty_belt_rgb,
        empty_belt_tol=cal.empty_belt_tol,
        allow_multi_component=True,
    )
    raw_bin = (np.asarray(raw_mask) > 0).astype(np.uint8)
    silhouette = fill_outer_contour(raw_bin)
    holes = np.clip(silhouette.astype(np.int16) - raw_bin.astype(np.int16), 0, 1).astype(
        np.uint8
    )
    h, w = image_rgb.shape[:2]
    is_full = float(np.count_nonzero(silhouette)) >= 0.97 * float(h * w)
    return HideSegmentationResult(
        hide_mask=raw_bin,
        silhouette_mask=silhouette,
        hole_candidates_mask=holes,
        is_full_frame=is_full,
        method="calibrated_belt_mask",
        confidence=1.0,
        latency_ms=(time.perf_counter() - t0) * 1000.0,
        metadata={
            "has_empty_belt": empty_belt_rgb is not None,
            "has_bg_color": cal.bg_color is not None,
            "has_roi": bool(cal.belt_roi_points),
        },
    )


class _PersistentModelSession:
    """Holds loaded models in memory across inspect/nesting runs until explicitly unloaded."""

    def __init__(self) -> None:
        self.preset: str | None = None
        self.hide_method: str | None = None
        self.runner_obj: Any | None = None
        self._ref_key: bytes | None = None
        self._shared_stages: dict[str, Any] = {}
        self._hybrid_runners: dict[tuple[str, str], HybridPipeline] = {}
        self._baseline_runner: BaselineRunner | None = None

    def status_dict(self) -> dict[str, Any]:
        stage_names = set(self._shared_stages.keys())
        if self._baseline_runner is not None:
            stage_names.add("baseline_rfdetr")
        if self.runner_obj is not None and hasattr(self.runner_obj, "loaded_stage_names"):
            stage_names.update(self.runner_obj.loaded_stage_names())
        stages = sorted(stage_names)
        loaded = bool(stages or self.runner_obj is not None or self._baseline_runner is not None)
        mem = get_memory_stats_mb(select_device(None))
        return {
            "loaded": loaded,
            "preset": self.preset or ("nesting" if loaded else None),
            "hide_method": self.hide_method,
            "stages": stages,
            "rss_mb": round(float(mem.get("process_rss_mb", mem.get("rss_mb", 0.0))), 1),
            "device_allocated_mb": round(float(mem.get("device_allocated_mb", 0.0)), 1),
        }

    def unload(self) -> dict[str, Any]:
        seen_ids: set[int] = set()
        for stage_obj in list(self._shared_stages.values()):
            if stage_obj is None or id(stage_obj) in seen_ids:
                continue
            seen_ids.add(id(stage_obj))
            if hasattr(stage_obj, "unload"):
                try:
                    stage_obj.unload()
                except Exception:
                    pass
        self._shared_stages.clear()
        self._hybrid_runners.clear()

        for obj in (self._baseline_runner, self.runner_obj):
            if obj is not None and id(obj) not in seen_ids:
                seen_ids.add(id(obj))
                if hasattr(obj, "unload"):
                    try:
                        obj.unload()
                    except Exception:
                        pass

        self._baseline_runner = None
        self.runner_obj = None
        self.preset = None
        self.hide_method = None
        self._ref_key = None
        clear_device_cache(select_device(None))
        return self.status_dict()

    def get_hide_segmenter(self, method: str, device: Any) -> Any:
        key = f"hide:{method}"
        if key not in self._shared_stages:
            if method == "sam3":
                self._shared_stages[key] = Sam3HideSegmenter(device=device)
            else:
                self._shared_stages[key] = Sam2HideSegmenter(device=device)
        return self._shared_stages[key]

    def get_nesting_rfdetr(self, device: Any) -> RFDETRProposer:
        key = "rfdetr_mc"
        if key not in self._shared_stages:
            rf_prop = RFDETRProposer(device=device, min_conf=0.18, optimize=False)
            rf_prop.load()
            self._shared_stages[key] = rf_prop
        else:
            self._shared_stages[key].load()
        return self._shared_stages[key]

    def run(
        self,
        image_rgb: np.ndarray,
        image_name: str,
        preset: str,
        hide_method: str,
        calibration: PlotterCalibration,
        empty_belt_rgb: np.ndarray | None,
        reference_rgb: np.ndarray | None,
        thresholds: dict[str, float | None],
    ) -> InspectionResult:
        hide_override: HideSegmentationResult | None = None
        effective_hide = hide_method
        if hide_method == "calibrated" and preset != "baseline":
            if empty_belt_rgb is not None or calibration.bg_color is not None or calibration.belt_roi_points:
                hide_override = _build_calibrated_hide(image_rgb, calibration, empty_belt_rgb)
                effective_hide = "calibrated"
            else:
                effective_hide = "lab"

        target_hide_key = "baseline" if preset == "baseline" else effective_hide

        if preset == "baseline":
            if self._baseline_runner is None:
                self._baseline_runner = BaselineRunner()
            self.runner_obj = self._baseline_runner
            self.preset = "baseline"
            self.hide_method = "baseline"
            return self._baseline_runner.inspect_rgb(
                image_rgb,
                source_name=image_name,
                min_conf=thresholds.get("rfdetr_min_conf"),
            )

        ref_key = reference_rgb.tobytes() if reference_rgb is not None else None
        runner_key = (preset, effective_hide)
        hybrid_runner = self._hybrid_runners.get(runner_key)
        if hybrid_runner is None:
            hybrid_runner = HybridPipeline(
                preset=preset,
                hide_method=None if effective_hide in {"auto", "calibrated"} else effective_hide,
                unload_between_stages=False,
                reference_images_rgb=[reference_rgb] if reference_rgb is not None else None,
                rfdetr_min_conf=thresholds.get("rfdetr_min_conf"),
                dinov2_anomaly_thresh=thresholds.get("dinov2_anomaly_thresh"),
                sam3_threshold=thresholds.get("sam3_threshold"),
                single_source_min_conf=thresholds.get("single_source_min_conf"),
                shared_stages=self._shared_stages,
            )
            self._hybrid_runners[runner_key] = hybrid_runner
        else:
            hybrid_runner.update_runtime_options(
                rfdetr_min_conf=thresholds.get("rfdetr_min_conf"),
                dinov2_anomaly_thresh=thresholds.get("dinov2_anomaly_thresh"),
                sam3_threshold=thresholds.get("sam3_threshold"),
                single_source_min_conf=thresholds.get("single_source_min_conf"),
                reference_images_rgb=[reference_rgb] if reference_rgb is not None else None,
                clear_reference=(reference_rgb is None and self._ref_key is not None),
            )

        if reference_rgb is None and self._ref_key is not None:
            hybrid_runner.update_runtime_options(clear_reference=True)

        self.runner_obj = hybrid_runner
        self.preset = preset
        self.hide_method = target_hide_key
        self._ref_key = ref_key

        return hybrid_runner.inspect_rgb(
            image_rgb,
            source_name=image_name,
            hide_override=hide_override,
        )


def _parse_gcode_settings(raw: dict[str, Any] | None) -> GcodeSettings:
    if not raw:
        return GcodeSettings()
    defaults = GcodeSettings()
    return GcodeSettings(
        pen_mode=str(raw.get("pen_mode", defaults.pen_mode)),
        mark_style=str(raw.get("mark_style", defaults.mark_style)),
        margin_mm=float(raw.get("margin_mm", defaults.margin_mm)),
        crosshair_size_mm=float(raw.get("crosshair_size_mm", defaults.crosshair_size_mm)),
        circle_radius_mm=float(raw.get("circle_radius_mm", defaults.circle_radius_mm)),
        travel_feed_mm_min=float(raw.get("travel_feed_mm_min", defaults.travel_feed_mm_min)),
        mark_feed_mm_min=float(raw.get("mark_feed_mm_min", defaults.mark_feed_mm_min)),
        z_up_mm=float(raw.get("z_up_mm", defaults.z_up_mm)),
        z_down_mm=float(raw.get("z_down_mm", defaults.z_down_mm)),
        spindle_up=int(raw.get("spindle_up", defaults.spindle_up)),
        spindle_down=int(raw.get("spindle_down", defaults.spindle_down)),
        dwell_ms=int(raw.get("dwell_ms", defaults.dwell_ms)),
        optimize_order=bool(raw.get("optimize_order", defaults.optimize_order)),
        clamp_to_bed=bool(raw.get("clamp_to_bed", defaults.clamp_to_bed)),
        return_home=bool(raw.get("return_home", defaults.return_home)),
    )


def _calibration_to_public_dict(
    cal: PlotterCalibration,
    has_empty_belt: bool,
) -> dict[str, Any]:
    return {
        "px_per_mm": cal.px_per_mm,
        "homography_px_to_mm": cal.homography_px_to_mm,
        "homography_image_points": cal.homography_image_points,
        "homography_width_mm": cal.homography_width_mm,
        "homography_height_mm": cal.homography_height_mm,
        "belt_travel_mm": list(cal.belt_travel_mm),
        "plotter_offset_mm": list(cal.plotter_offset_mm),
        "swap_xy": cal.swap_xy,
        "flip_x": cal.flip_x,
        "flip_y": cal.flip_y,
        "bed_width_mm": cal.bed_width_mm,
        "bed_height_mm": cal.bed_height_mm,
        "belt_roi_points": cal.belt_roi_points,
        "bg_color": list(cal.bg_color) if cal.bg_color is not None else None,
        "bg_tol": cal.bg_tol,
        "empty_belt_tol": cal.empty_belt_tol,
        "has_empty_belt": has_empty_belt,
    }


def create_app(
    *,
    calibration_dir: str | Path | None = None,
    runner: Callable[..., InspectionResult] | None = None,
    nesting_runner: Callable[..., dict[str, Any]] | None = None,
) -> FastAPI:
    """Create the Stop-Inspect-Plotter FastAPI application."""
    cal_dir = Path(calibration_dir) if calibration_dir is not None else DEFAULT_GUI_CALIBRATION_DIR
    session = _PersistentModelSession()

    app = FastAPI(title="Stop-Inspect-Plotter Leather GUI", version="1.0.0")
    STATIC_DIR.mkdir(parents=True, exist_ok=True)
    TEMPLATES_DIR.mkdir(parents=True, exist_ok=True)
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
    templates = Jinja2Templates(directory=str(TEMPLATES_DIR))

    inference_lock = threading.Lock()
    state_lock = threading.Lock()
    saved_cal, saved_empty_belt = load_plotter_calibration(cal_dir)
    jobs: OrderedDict[str, dict[str, Any]] = OrderedDict()

    app.state.calibration = saved_cal
    app.state.empty_belt_rgb = saved_empty_belt
    app.state.model_session = session

    def _custom_status_dict() -> dict[str, Any]:
        if runner is None:
            return session.status_dict()
        mem = get_memory_stats_mb(select_device(None))
        return {
            "loaded": getattr(app.state, "_mock_loaded_preset", None) is not None,
            "preset": getattr(app.state, "_mock_loaded_preset", None),
            "hide_method": getattr(app.state, "_mock_loaded_hide", None),
            "stages": (
                ["mock_stage"] if getattr(app.state, "_mock_loaded_preset", None) else []
            ),
            "rss_mb": round(float(mem.get("process_rss_mb", mem.get("rss_mb", 0.0))), 1),
            "device_allocated_mb": round(float(mem.get("device_allocated_mb", 0.0)), 1),
        }

    def _store_job(entry: dict[str, Any]) -> str:
        job_id = uuid.uuid4().hex[:12]
        with state_lock:
            jobs[job_id] = entry
            while len(jobs) > 20:
                jobs.popitem(last=False)
        return job_id

    @app.get("/", response_class=HTMLResponse)
    async def index(request: Request) -> HTMLResponse:
        return templates.TemplateResponse(request, "index.html")

    @app.get("/api/health")
    async def health() -> JSONResponse:
        with state_lock:
            cal_dict = _calibration_to_public_dict(
                app.state.calibration,
                app.state.empty_belt_rgb is not None,
            )
            m_status = _custom_status_dict()
        return JSONResponse(
            {
                "status": "ok",
                "device": str(select_device(None)),
                "presets": PRESET_CATALOG,
                "hide_methods": HIDE_METHOD_OPTIONS,
                "samples": _list_sample_images(),
                "calibration": cal_dict,
                "model_status": m_status,
            }
        )

    @app.get("/api/models/status")
    async def models_status() -> JSONResponse:
        with inference_lock:
            return JSONResponse(_custom_status_dict())

    @app.post("/api/models/unload")
    async def unload_models() -> JSONResponse:
        with inference_lock:
            if runner is None:
                status = session.unload()
            else:
                app.state._mock_loaded_preset = None
                app.state._mock_loaded_hide = None
                clear_device_cache(select_device(None))
                status = _custom_status_dict()
            return JSONResponse(status)

    @app.get("/api/sample-preview")
    async def sample_preview(sample: str) -> JSONResponse:
        path = _resolve_sample_image(sample)
        rgb = load_rgb_image(path)
        h, w = rgb.shape[:2]
        return JSONResponse(
            {
                "name": sample,
                "width": w,
                "height": h,
                "image_uri": _encode_rgb_data_uri(rgb, fmt="JPEG"),
            }
        )

    @app.post("/api/camera/snapshot")
    async def camera_snapshot(source: int = Form(0)) -> JSONResponse:
        cap = cv2.VideoCapture(int(source))
        try:
            if not cap.isOpened():
                raise HTTPException(
                    status_code=400,
                    detail=f"Could not open OpenCV camera index {source}. Try browser camera capture instead.",
                )
            ok, frame_bgr = cap.read()
            if not ok or frame_bgr is None:
                raise HTTPException(status_code=500, detail="Camera opened but failed to grab a frame.")
            rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        finally:
            cap.release()
        h, w = rgb.shape[:2]
        return JSONResponse(
            {
                "width": w,
                "height": h,
                "image_uri": _encode_rgb_data_uri(rgb, fmt="PNG"),
            }
        )

    @app.get("/api/calibration")
    async def get_calibration() -> JSONResponse:
        with state_lock:
            return JSONResponse(
                _calibration_to_public_dict(
                    app.state.calibration,
                    app.state.empty_belt_rgb is not None,
                )
            )

    @app.post("/api/calibration")
    async def update_calibration(payload: CalibrationUpdatePayload) -> JSONResponse:
        with state_lock:
            cal = app.state.calibration
            cal.px_per_mm = float(payload.px_per_mm)
            cal.belt_travel_mm = (
                float(payload.belt_travel_mm[0]),
                float(payload.belt_travel_mm[1]),
            )
            cal.plotter_offset_mm = (
                float(payload.plotter_offset_mm[0]),
                float(payload.plotter_offset_mm[1]),
            )
            cal.swap_xy = bool(payload.swap_xy)
            cal.flip_x = bool(payload.flip_x)
            cal.flip_y = bool(payload.flip_y)
            cal.bed_width_mm = float(payload.bed_width_mm)
            cal.bed_height_mm = float(payload.bed_height_mm)
            cal.bg_tol = float(payload.bg_tol)
            cal.empty_belt_tol = float(payload.empty_belt_tol)

            if payload.clear_homography:
                cal.homography_px_to_mm = None
                cal.homography_image_points = None
                cal.homography_width_mm = None
                cal.homography_height_mm = None
            elif payload.homography_image_points is not None:
                if payload.homography_width_mm is None or payload.homography_height_mm is None:
                    raise HTTPException(
                        status_code=400,
                        detail="homography_width_mm and homography_height_mm are required with 4 points.",
                    )
                try:
                    cal.homography_px_to_mm = compute_homography_from_points(
                        payload.homography_image_points,
                        payload.homography_width_mm,
                        payload.homography_height_mm,
                    )
                except ValueError as exc:
                    raise HTTPException(status_code=400, detail=str(exc)) from exc
                cal.homography_image_points = [
                    [float(p[0]), float(p[1])] for p in payload.homography_image_points
                ]
                cal.homography_width_mm = float(payload.homography_width_mm)
                cal.homography_height_mm = float(payload.homography_height_mm)

            if payload.clear_belt_roi:
                cal.belt_roi_points = None
            elif payload.belt_roi_points is not None:
                if len(payload.belt_roi_points) < 3:
                    raise HTTPException(status_code=400, detail="Belt ROI needs at least 3 points.")
                cal.belt_roi_points = [[float(p[0]), float(p[1])] for p in payload.belt_roi_points]

            if payload.clear_bg_color:
                cal.bg_color = None
            elif payload.bg_color is not None:
                if len(payload.bg_color) != 3:
                    raise HTTPException(status_code=400, detail="bg_color must have 3 RGB ints.")
                cal.bg_color = (
                    int(payload.bg_color[0]),
                    int(payload.bg_color[1]),
                    int(payload.bg_color[2]),
                )

            save_plotter_calibration(cal, cal_dir)
            return JSONResponse(
                _calibration_to_public_dict(cal, app.state.empty_belt_rgb is not None)
            )

    @app.post("/api/calibration/empty-belt")
    async def set_empty_belt(image: UploadFile = File(...)) -> JSONResponse:
        rgb = _decode_upload_rgb(await image.read())
        with state_lock:
            app.state.empty_belt_rgb = rgb
            save_plotter_calibration(app.state.calibration, cal_dir, empty_belt_rgb=rgb)
            return JSONResponse(
                _calibration_to_public_dict(app.state.calibration, True)
            )

    @app.post("/api/calibration/reset")
    async def reset_calibration() -> JSONResponse:
        with state_lock:
            cal = PlotterCalibration()
            app.state.calibration = cal
            app.state.empty_belt_rgb = None
            empty_path = cal_dir / "empty_belt.png"
            if empty_path.is_file():
                empty_path.unlink()
            save_plotter_calibration(cal, cal_dir)
            return JSONResponse(_calibration_to_public_dict(cal, False))

    @app.post("/api/inspect")
    async def inspect_endpoint(
        preset: str = Form("ungated"),
        hide_method: str = Form("auto"),
        sample_path: str | None = Form(None),
        image: UploadFile | None = File(None),
        reference_image: UploadFile | None = File(None),
        rfdetr_min_conf: float | None = Form(None),
        dinov2_anomaly_thresh: float | None = Form(None),
        sam3_threshold: float | None = Form(None),
        single_source_min_conf: float | None = Form(None),
        gcode_settings_json: str = Form("{}"),
    ) -> JSONResponse:
        allowed_presets = set(VALID_PRESETS) | {"baseline"}
        if preset not in allowed_presets:
            raise HTTPException(
                status_code=400,
                detail=f"Invalid preset '{preset}'. Expected one of {sorted(allowed_presets)}.",
            )
        if hide_method not in {"auto", "sam2", "sam3", "calibrated", "lab"}:
            raise HTTPException(status_code=400, detail=f"Invalid hide_method '{hide_method}'.")

        if image is not None:
            image_rgb = _decode_upload_rgb(await image.read())
            image_name = image.filename or "camera_frame.png"
        elif sample_path:
            resolved = _resolve_sample_image(sample_path)
            image_rgb = load_rgb_image(resolved)
            image_name = sample_path
        else:
            raise HTTPException(status_code=400, detail="Provide an uploaded image or sample_path.")

        ref_rgb: np.ndarray | None = None
        if reference_image is not None:
            ref_rgb = _decode_upload_rgb(await reference_image.read())

        try:
            gcode_cfg = _parse_gcode_settings(json.loads(gcode_settings_json or "{}"))
        except (json.JSONDecodeError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=f"Invalid gcode_settings_json: {exc}") from exc

        with state_lock:
            cal_snapshot = PlotterCalibration(**app.state.calibration.__dict__)
            empty_belt_snapshot = (
                app.state.empty_belt_rgb.copy() if app.state.empty_belt_rgb is not None else None
            )

        thresholds = {
            "rfdetr_min_conf": rfdetr_min_conf,
            "dinov2_anomaly_thresh": dinov2_anomaly_thresh,
            "sam3_threshold": sam3_threshold,
            "single_source_min_conf": single_source_min_conf,
        }

        with inference_lock:
            if runner is not None:
                result = runner(
                    image_rgb,
                    image_name,
                    preset,
                    hide_method,
                    cal_snapshot,
                    empty_belt_snapshot,
                    ref_rgb,
                    thresholds,
                )
                app.state._mock_loaded_preset = preset
                app.state._mock_loaded_hide = hide_method
            else:
                result = session.run(
                    image_rgb,
                    image_name,
                    preset,
                    hide_method,
                    cal_snapshot,
                    empty_belt_snapshot,
                    ref_rgb,
                    thresholds,
                )
            model_status = _custom_status_dict()

        gcode_res: GcodeResult = generate_gcode(
            result.defects,
            result.image_shape,
            cal_snapshot,
            gcode_cfg,
            preset_name=preset,
            image_name=image_name,
        )

        hud_rgb = render_inspection_hud(image_rgb, result, title_prefix=f"{preset} | {image_name}")
        hud_uri = _encode_rgb_data_uri(hud_rgb, fmt="PNG")
        anom_uri: str | None = None
        if result.anomaly_map is not None:
            anom_rgb = render_anomaly_overlay(
                image_rgb,
                result.anomaly_map,
                hide_mask=result.hide.silhouette_mask,
            )
            anom_uri = _encode_rgb_data_uri(anom_rgb, fmt="PNG")

        job_id = _store_job(
            {
                "image_name": image_name,
                "preset": preset,
                "result": result,
                "gcode_result": gcode_res,
                "calibration": cal_snapshot,
            }
        )

        return JSONResponse(
            {
                "job_id": job_id,
                "image_name": image_name,
                "image_width": int(result.image_shape[1]),
                "image_height": int(result.image_shape[0]),
                "preset": preset,
                "status": "DEFECT_FOUND" if result.defects else "CLEAN",
                "total_defects": len(result.defects),
                "usable_leather_pct": round(float(result.usable_leather_pct), 2),
                "total_latency_ms": round(float(result.total_latency_ms), 1),
                "stage_timings_ms": {
                    k: round(float(v), 1) for k, v in result.stage_timings_ms.items()
                },
                "peak_memory_mb": round(float(result.peak_memory_mb), 1),
                "hide_info": {
                    "method": result.hide.method,
                    "is_full_frame": bool(result.hide.is_full_frame),
                    "hide_area_pct": round(
                        100.0
                        * float(np.count_nonzero(result.hide.silhouette_mask))
                        / max(1, result.hide.silhouette_mask.size),
                        2,
                    ),
                },
                "hud_image": hud_uri,
                "anomaly_image": anom_uri,
                "defects": gcode_res.mapped_defects,
                "gcode_text": gcode_res.gcode_text,
                "toolpath_segments": gcode_res.toolpath_segments,
                "gcode_stats": gcode_res.stats,
                "model_status": model_status,
            }
        )

    @app.post("/api/gcode/regenerate")
    async def regenerate_gcode(payload: GcodeRegeneratePayload) -> JSONResponse:
        with state_lock:
            entry = jobs.get(payload.job_id)
            if entry is None:
                raise HTTPException(status_code=404, detail="Inspection job not found (expired).")
            result: InspectionResult = entry["result"]
            cal = PlotterCalibration(**app.state.calibration.__dict__)

        if payload.calibration_override:
            ov = payload.calibration_override
            if "px_per_mm" in ov and float(ov["px_per_mm"]) > 0:
                cal.px_per_mm = float(ov["px_per_mm"])
            if "belt_travel_mm" in ov and len(ov["belt_travel_mm"]) >= 2:
                cal.belt_travel_mm = (float(ov["belt_travel_mm"][0]), float(ov["belt_travel_mm"][1]))
            if "plotter_offset_mm" in ov and len(ov["plotter_offset_mm"]) >= 2:
                cal.plotter_offset_mm = (
                    float(ov["plotter_offset_mm"][0]),
                    float(ov["plotter_offset_mm"][1]),
                )
            for bool_k in ("swap_xy", "flip_x", "flip_y"):
                if bool_k in ov:
                    setattr(cal, bool_k, bool(ov[bool_k]))
            if "bed_width_mm" in ov and float(ov["bed_width_mm"]) >= 10:
                cal.bed_width_mm = float(ov["bed_width_mm"])
            if "bed_height_mm" in ov and float(ov["bed_height_mm"]) >= 10:
                cal.bed_height_mm = float(ov["bed_height_mm"])

        try:
            gcode_cfg = _parse_gcode_settings(payload.gcode_settings)
            gcode_res = generate_gcode(
                result.defects,
                result.image_shape,
                cal,
                gcode_cfg,
                preset_name=entry["preset"],
                image_name=entry["image_name"],
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        with state_lock:
            if payload.job_id in jobs:
                jobs[payload.job_id]["gcode_result"] = gcode_res
                jobs[payload.job_id]["calibration"] = cal

        return JSONResponse(
            {
                "job_id": payload.job_id,
                "defects": gcode_res.mapped_defects,
                "gcode_text": gcode_res.gcode_text,
                "toolpath_segments": gcode_res.toolpath_segments,
                "gcode_stats": gcode_res.stats,
            }
        )

    @app.get("/api/jobs/{job_id}/export.gcode")
    async def download_gcode(job_id: str) -> Response:
        with state_lock:
            entry = jobs.get(job_id)
        if entry is None:
            raise HTTPException(status_code=404, detail="Inspection job not found.")
        stem = Path(entry["image_name"]).stem or "leather"
        filename = f"{stem}_{entry['preset']}.gcode"
        return Response(
            content=entry["gcode_result"].gcode_text,
            media_type="text/plain; charset=utf-8",
            headers={"Content-Disposition": f'attachment; filename="{filename}"'},
        )

    @app.get("/api/jobs/{job_id}/targets.json")
    async def download_targets_json(job_id: str) -> Response:
        with state_lock:
            entry = jobs.get(job_id)
        if entry is None:
            raise HTTPException(status_code=404, detail="Inspection job not found.")
        res: InspectionResult = entry["result"]
        gres: GcodeResult = entry["gcode_result"]
        payload = {
            "image_name": entry["image_name"],
            "preset": entry["preset"],
            "status": "DEFECT_FOUND" if res.defects else "CLEAN",
            "total_defects": len(res.defects),
            "usable_leather_pct": round(float(res.usable_leather_pct), 2),
            "gcode_stats": gres.stats,
            "marking_targets": gres.mapped_defects,
        }
        stem = Path(entry["image_name"]).stem or "leather"
        return Response(
            content=json.dumps(payload, indent=2),
            media_type="application/json",
            headers={"Content-Disposition": f'attachment; filename="{stem}_targets.json"'},
        )

    @app.get("/api/nesting/profiles")
    async def nesting_profiles() -> JSONResponse:
        store = OrderProfileStore()
        return JSONResponse(
            {
                "profiles": [p.to_dict() for p in store.list_profiles()],
                "pattern_shapes": list_polygon_presets(),
            }
        )

    @app.post("/api/nesting/compare")
    async def nesting_compare(
        sample_path: str | None = Form(None),
        image: UploadFile | None = File(None),
        job_id: str | None = Form(None),
        mode: str = Form("compare"),
        order_id: str | None = Form(None),
        strict_order_id: str = Form("ORD-AUTO-001"),
        permissive_order_id: str = Form("ORD-FOOT-004"),
        hide_method: str = Form("auto"),
        n_passes: int = Form(6),
        dropout_p: float = Form(0.06),
        pattern_w_px: int | None = Form(None),
        pattern_h_px: int | None = Form(None),
        pattern_shape: str = Form("rectangle"),
        angle_step_deg: float | None = Form(None),
    ) -> JSONResponse:
        if mode not in {"compare", "single"}:
            raise HTTPException(status_code=400, detail=f"Invalid nesting mode '{mode}'.")
        if hide_method not in {"auto", "sam2", "sam3", "calibrated", "lab"}:
            raise HTTPException(status_code=400, detail=f"Invalid hide_method '{hide_method}'.")
        if n_passes < 1 or n_passes > 20:
            raise HTTPException(status_code=400, detail="n_passes must be between 1 and 20.")
        if dropout_p < 0.0 or dropout_p >= 0.5:
            raise HTTPException(status_code=400, detail="dropout_p must be in [0.0, 0.5).")
        shape_key = str(pattern_shape or "rectangle").strip().lower()
        if shape_key not in POLYGON_SHAPE_PRESETS:
            valid_shapes = ", ".join(POLYGON_SHAPE_PRESETS.keys())
            raise HTTPException(
                status_code=400,
                detail=f"Invalid pattern_shape '{pattern_shape}'. Available: {valid_shapes}",
            )
        if angle_step_deg is not None and (angle_step_deg < 5.0 or angle_step_deg > 180.0):
            raise HTTPException(
                status_code=400,
                detail="angle_step_deg must be between 5.0 and 180.0 degrees.",
            )

        if image is not None:
            image_rgb = _decode_upload_rgb(await image.read())
            image_name = image.filename or "camera_frame.png"
        elif sample_path:
            resolved = _resolve_sample_image(sample_path)
            image_rgb = load_rgb_image(resolved)
            image_name = sample_path
        else:
            raise HTTPException(status_code=400, detail="Provide an uploaded image or sample_path.")

        store = OrderProfileStore()
        target_single_id = order_id or strict_order_id
        try:
            if mode == "single":
                single_profile = store.get(target_single_id)
            else:
                store.get(strict_order_id)
                store.get(permissive_order_id)
        except KeyError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        with state_lock:
            cal_snapshot = PlotterCalibration(**app.state.calibration.__dict__)
            empty_belt_snapshot = (
                app.state.empty_belt_rgb.copy() if app.state.empty_belt_rgb is not None else None
            )
            inspected_entry = jobs.get(job_id) if job_id else None

        with inference_lock:
            if nesting_runner is not None:
                runner_args: list[Any] = [
                    image_rgb,
                    image_name,
                    strict_order_id if mode == "compare" else target_single_id,
                    permissive_order_id,
                    hide_method,
                    n_passes,
                    dropout_p,
                    pattern_w_px,
                    pattern_h_px,
                ]
                sig = inspect.signature(nesting_runner)
                if "pattern_shape" in sig.parameters or any(
                    p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
                ):
                    return JSONResponse(
                        nesting_runner(
                            *runner_args,
                            pattern_shape=shape_key,
                            angle_step_deg=angle_step_deg,
                        )
                    )
                return JSONResponse(nesting_runner(*runner_args))

            dev = select_device(None)

            upstream_defects: list[RefinedDefect] = []
            if inspected_entry is not None and inspected_entry.get("result") is not None:
                prev_res: InspectionResult = inspected_entry["result"]
                if prev_res.image_shape == image_rgb.shape[:2]:
                    hide_res = prev_res.hide
                    upstream_defects = list(prev_res.defects)
                else:
                    inspected_entry = None

            if inspected_entry is None:
                if hide_method == "calibrated" and (
                    empty_belt_snapshot is not None
                    or cal_snapshot.bg_color is not None
                    or cal_snapshot.belt_roi_points
                ):
                    hide_res = _build_calibrated_hide(image_rgb, cal_snapshot, empty_belt_snapshot)
                elif hide_method == "sam3":
                    hide_seg = session.get_hide_segmenter("sam3", dev)
                    hide_res = hide_seg.segment(image_rgb)
                elif hide_method in {"auto", "sam2"}:
                    hide_seg = session.get_hide_segmenter("sam2", dev)
                    hide_res = hide_seg.segment(image_rgb)
                else:
                    hide_res = LabBaselineHideSegmenter().segment(image_rgb)

                hole_props = detect_topological_holes(image_rgb, hide_res)
                for idx, prop in enumerate(hole_props, start=1):
                    if prop.mask is None:
                        continue
                    mask_u8 = (prop.mask > 0).astype(np.uint8)
                    cx, cy = prop.prompt_point_xy or interior_prompt_point(mask_u8, prop.box_xyxy)
                    upstream_defects.append(
                        RefinedDefect(
                            defect_id=idx,
                            label=prop.label,
                            confidence=float(prop.score),
                            box_xyxy=prop.box_xyxy,
                            mask=mask_u8,
                            area_px=int(np.count_nonzero(mask_u8)),
                            centroid_px=(float(cx), float(cy)),
                            sources=[prop.source],
                            waypoints_px=[],
                            metadata=dict(prop.metadata),
                        )
                    )

            rf_prop = session.get_nesting_rfdetr(dev)
            mc_res = run_mc_dropout_segmentation(
                image_rgb,
                hide_res,
                rfdetr_model=rf_prop._model,
                n_passes=n_passes,
                dropout_p=dropout_p,
                min_conf=0.18,
                prob_threshold=0.18,
                deterministic_defects=upstream_defects,
            )

            pattern = (
                CuttingPattern.from_shape(
                    shape_key,
                    int(pattern_w_px),
                    int(pattern_h_px),
                    name=f"Cutting Panel ({shape_key})",
                    angle_step_deg=angle_step_deg,
                )
                if (pattern_w_px and pattern_h_px)
                else CuttingPattern.from_hide_fraction(
                    hide_res,
                    name=f"Cutting Panel ({shape_key})",
                    shape=shape_key,
                    angle_step_deg=angle_step_deg,
                )
            )

            if mode == "single":
                plan = optimize_pattern_placement(hide_res, mc_res, single_profile, pattern)
                single_rgb = render_single_order_nesting(image_rgb, hide_res, plan)
                return JSONResponse(
                    {
                        "mode": "single",
                        "image_name": image_name,
                        "mc_dropout": mc_res.to_dict(),
                        "plan": plan.to_dict(),
                        "single_image": _encode_rgb_data_uri(single_rgb, fmt="PNG"),
                        "model_status": session.status_dict(),
                    }
                )

            comparison = compare_orders_on_hide(
                hide_res,
                mc_res,
                strict_order_id=strict_order_id,
                permissive_order_id=permissive_order_id,
                pattern=pattern,
                profile_store=store,
            )
            vis_rgb = render_nesting_comparison(image_rgb, hide_res, mc_res, comparison)
            strict_rgb = render_single_order_nesting(image_rgb, hide_res, comparison.strict_plan)
            perm_rgb = render_single_order_nesting(image_rgb, hide_res, comparison.permissive_plan)

            return JSONResponse(
                {
                    "mode": "compare",
                    "image_name": image_name,
                    "mc_dropout": mc_res.to_dict(),
                    "comparison": comparison.to_dict(),
                    "comparison_image": _encode_rgb_data_uri(vis_rgb, fmt="PNG"),
                    "strict_image": _encode_rgb_data_uri(strict_rgb, fmt="PNG"),
                    "permissive_image": _encode_rgb_data_uri(perm_rgb, fmt="PNG"),
                    "model_status": session.status_dict(),
                }
            )

    return app


app = create_app()
