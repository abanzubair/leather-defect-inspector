"""Unit and FastAPI integration tests for experiments.gcode and experiments.gui."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from fastapi.testclient import TestClient
import numpy as np

from experiments.core.schema import (
    HideSegmentationResult,
    InspectionResult,
    RefinedDefect,
)
from experiments.gcode import (
    GcodeSettings,
    PlotterCalibration,
    compute_homography_from_points,
    generate_gcode,
    load_plotter_calibration,
    pixels_to_plotter_mm,
    save_plotter_calibration,
)
from experiments.gui.app import create_app


def _make_dummy_defect(
    defect_id: int = 1,
    label: str = "cut",
    cx: float = 100.0,
    cy: float = 120.0,
) -> RefinedDefect:
    mask = np.zeros((240, 320), dtype=np.uint8)
    mask[int(cy) - 10 : int(cy) + 10, int(cx) - 15 : int(cx) + 15] = 1
    return RefinedDefect(
        defect_id=defect_id,
        label=label,
        confidence=0.91,
        box_xyxy=(cx - 15, cy - 10, cx + 15, cy + 10),
        mask=mask,
        area_px=600,
        centroid_px=(cx, cy),
        sources=["sam3", "rfdetr"],
        waypoints_px=[
            [cx - 15, cy - 10],
            [cx + 15, cy - 10],
            [cx + 15, cy + 10],
            [cx - 15, cy + 10],
        ],
    )


def _mock_runner(
    image_rgb: np.ndarray,
    image_name: str,
    preset: str,
    hide_method: str,
    calibration: PlotterCalibration,
    empty_belt_rgb: np.ndarray | None,
    reference_rgb: np.ndarray | None,
    thresholds: dict,
) -> InspectionResult:
    h, w = image_rgb.shape[:2]
    sil = np.ones((h, w), dtype=np.uint8)
    hide = HideSegmentationResult(
        hide_mask=sil,
        silhouette_mask=sil,
        hole_candidates_mask=np.zeros((h, w), dtype=np.uint8),
        is_full_frame=True,
        method=f"mock_{hide_method}",
    )
    defects = [_make_dummy_defect(1, "cut", 100.0, 120.0), _make_dummy_defect(2, "hole", 220.0, 60.0)]
    amap = np.zeros((h, w), dtype=np.float32)
    amap[110:130, 85:115] = 0.85
    return InspectionResult(
        image_path=image_name,
        image_shape=(h, w),
        hide=hide,
        proposals=[],
        defects=defects,
        usable_leather_pct=96.5,
        total_latency_ms=42.0,
        stage_timings_ms={"layer0_hide": 10.0, "layer2_fusion_gate": 32.0},
        peak_memory_mb=512.0,
        anomaly_map=amap,
    )


class TestGcodeAndCalibration(unittest.TestCase):
    def test_belt_travel_and_axis_transform(self) -> None:
        cal = PlotterCalibration(
            px_per_mm=2.0,
            belt_travel_mm=(400.0, 25.0),
            plotter_offset_mm=(10.0, -5.0),
            swap_xy=False,
            flip_x=False,
            flip_y=False,
        )
        x_p, y_p = pixels_to_plotter_mm(100.0, 200.0, cal)
        # Camera mm: (50, 100) + belt(400, 25) + offset(10, -5) = (460, 120)
        self.assertAlmostEqual(x_p, 460.0, places=3)
        self.assertAlmostEqual(y_p, 120.0, places=3)

        cal_swap = PlotterCalibration(
            px_per_mm=2.0,
            belt_travel_mm=(300.0, 0.0),
            swap_xy=True,
            flip_x=True,
        )
        xs, ys = pixels_to_plotter_mm(100.0, 200.0, cal_swap)
        # Camera mm (50, 100) -> swap -> (100, 50) -> flip_x -> (-100, 50) + (300, 0) = (200, 50)
        self.assertAlmostEqual(xs, 200.0, places=3)
        self.assertAlmostEqual(ys, 50.0, places=3)

    def test_homography_and_persistence(self) -> None:
        pts = [[0, 0], [400, 0], [400, 200], [0, 200]]
        h_mat = compute_homography_from_points(pts, width_mm=200.0, height_mm=100.0)
        cal = PlotterCalibration(
            homography_px_to_mm=h_mat,
            homography_image_points=pts,
            homography_width_mm=200.0,
            homography_height_mm=100.0,
            belt_travel_mm=(100.0, 50.0),
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            belt_img = np.full((60, 80, 3), 128, dtype=np.uint8)
            save_plotter_calibration(cal, tmpdir, empty_belt_rgb=belt_img)
            loaded, loaded_belt = load_plotter_calibration(tmpdir)
            self.assertIsNotNone(loaded.homography_px_to_mm)
            self.assertIsNotNone(loaded_belt)
            xp, yp = pixels_to_plotter_mm(200.0, 100.0, loaded)
            self.assertAlmostEqual(xp, 200.0, places=2)
            self.assertAlmostEqual(yp, 100.0, places=2)

    def test_gcode_dialects_ordering_and_clamping(self) -> None:
        cal = PlotterCalibration(
            px_per_mm=1.0,
            belt_travel_mm=(50.0, 0.0),
            bed_width_mm=300.0,
            bed_height_mm=300.0,
        )
        defects = [
            _make_dummy_defect(1, "cut", 260.0, 260.0),  # Plotter (310, 260) -> OOB clamped to 300!
            _make_dummy_defect(2, "hole", 40.0, 40.0),   # Closer to (0,0) -> marked first
        ]
        res_z = generate_gcode(
            defects,
            (300, 300),
            cal,
            GcodeSettings(pen_mode="z_axis", mark_style="outline_and_centroid", margin_mm=2.0),
        )
        self.assertIn("G21", res_z.gcode_text)
        self.assertIn("G90", res_z.gcode_text)
        self.assertIn("G0 Z5.000", res_z.gcode_text)
        self.assertIn("G1 Z0.000", res_z.gcode_text)
        self.assertEqual(res_z.mapped_defects[0]["defect_id"], 2)  # Nearest neighbor ordered #2 first
        self.assertGreater(res_z.stats["out_of_bounds_points"], 0)
        self.assertGreater(res_z.stats["clamped_points"], 0)

        res_servo = generate_gcode(
            defects,
            (300, 300),
            cal,
            GcodeSettings(pen_mode="servo_m3", mark_style="circle", spindle_down=180),
        )
        self.assertIn("M3 S180", res_servo.gcode_text)
        self.assertIn("M5", res_servo.gcode_text)
        self.assertNotIn("G1 Z", res_servo.gcode_text)


class TestStopInspectPlotterGuiApi(unittest.TestCase):
    def test_gui_routes_inspect_regenerate_and_export(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            app = create_app(calibration_dir=tmpdir, runner=_mock_runner)
            client = TestClient(app)

            r_home = client.get("/")
            self.assertEqual(r_home.status_code, 200)
            self.assertIn("Leather Defect Plotter", r_home.text)
            self.assertIn('id="ui-mode-simple"', r_home.text)
            self.assertIn('id="ui-mode-advanced"', r_home.text)
            self.assertIn('data-ui-mode="simple"', r_home.text)

            r_css = client.get("/static/styles.css")
            self.assertEqual(r_css.status_code, 200)
            self.assertIn('body[data-ui-mode="simple"]', r_css.text)

            r_js = client.get("/static/app.js")
            self.assertEqual(r_js.status_code, 200)
            self.assertIn("setUiMode", r_js.text)

            r_health = client.get("/api/health")
            self.assertEqual(r_health.status_code, 200)
            health = r_health.json()
            preset_ids = {p["id"] for p in health["presets"]}
            self.assertIn("ungated", preset_ids)
            self.assertIn("sam2_sam3", preset_ids)
            self.assertIn("sam3_hybrid", preset_ids)
            self.assertIn("fast_anomaly", preset_ids)
            self.assertIn("baseline", preset_ids)

            r_cal = client.post(
                "/api/calibration",
                json={
                    "px_per_mm": 2.0,
                    "belt_travel_mm": [250.0, 15.0],
                    "plotter_offset_mm": [5.0, 0.0],
                    "bed_width_mm": 600.0,
                    "bed_height_mm": 500.0,
                    "homography_image_points": [[0, 0], [320, 0], [320, 240], [0, 240]],
                    "homography_width_mm": 160.0,
                    "homography_height_mm": 120.0,
                },
            )
            self.assertEqual(r_cal.status_code, 200)
            self.assertIsNotNone(r_cal.json()["homography_px_to_mm"])

            r_insp = client.post(
                "/api/inspect",
                data={
                    "preset": "sam2_sam3",
                    "hide_method": "sam2",
                    "sample_path": "gptALL.png",
                    "gcode_settings_json": json.dumps({"pen_mode": "servo_m3", "mark_style": "outline"}),
                },
            )
            self.assertEqual(r_insp.status_code, 200, r_insp.text)
            insp = r_insp.json()
            self.assertEqual(insp["status"], "DEFECT_FOUND")
            self.assertEqual(insp["total_defects"], 2)
            self.assertTrue(insp["hud_image"].startswith("data:image/png;base64,"))
            self.assertIsNotNone(insp["anomaly_image"])
            self.assertIn("M3 S255", insp["gcode_text"])

            job_id = insp["job_id"]
            r_regen = client.post(
                "/api/gcode/regenerate",
                json={
                    "job_id": job_id,
                    "gcode_settings": {"pen_mode": "z_axis", "mark_style": "crosshair"},
                    "calibration_override": {"belt_travel_mm": [300.0, 0.0]},
                },
            )
            self.assertEqual(r_regen.status_code, 200)
            regen = r_regen.json()
            self.assertIn("G1 Z0.000", regen["gcode_text"])

            r_dl = client.get(f"/api/jobs/{job_id}/export.gcode")
            self.assertEqual(r_dl.status_code, 200)
            self.assertIn("attachment; filename=", r_dl.headers.get("content-disposition", ""))
            self.assertIn("G21", r_dl.text)

            r_json = client.get(f"/api/jobs/{job_id}/targets.json")
            self.assertEqual(r_json.status_code, 200)
            self.assertEqual(r_json.json()["total_defects"], 2)

            self.assertTrue(insp["model_status"]["loaded"])
            self.assertEqual(insp["model_status"]["preset"], "sam2_sam3")

            r_ms = client.get("/api/models/status")
            self.assertEqual(r_ms.status_code, 200)
            self.assertTrue(r_ms.json()["loaded"])

            r_unload = client.post("/api/models/unload")
            self.assertEqual(r_unload.status_code, 200)
            self.assertFalse(r_unload.json()["loaded"])

    def test_hybrid_pipeline_caches_and_unloads_stages(self) -> None:
        from experiments.pipelines.run_hybrid import HybridPipeline

        counts = {"hide": 0, "dinov2": 0, "rfdetr": 0, "unloaded": 0}
        rgb = np.full((64, 64, 3), 90, dtype=np.uint8)
        sil = np.ones((64, 64), dtype=np.uint8)
        hide_res = HideSegmentationResult(
            hide_mask=sil,
            silhouette_mask=sil,
            hole_candidates_mask=np.zeros((64, 64), dtype=np.uint8),
            is_full_frame=True,
            method="stub",
        )

        class _StubHide:
            def segment(self, _rgb):
                return hide_res

            def unload(self):
                counts["unloaded"] += 1

        class _StubDino:
            def score_map(self, _rgb, _hide):
                return np.zeros((64, 64), dtype=np.float32), []

            def unload(self):
                counts["unloaded"] += 1

        class _StubRF:
            def propose(self, _rgb, _hide):
                return []

            def unload(self):
                counts["unloaded"] += 1

        pipe = HybridPipeline(preset="fast_anomaly", device="cpu", unload_between_stages=False)
        pipe._make_hide_segmenter = lambda: (counts.__setitem__("hide", counts["hide"] + 1) or _StubHide())  # type: ignore[method-assign]
        pipe._make_dinov2 = lambda: (counts.__setitem__("dinov2", counts["dinov2"] + 1) or _StubDino())  # type: ignore[method-assign]
        pipe._make_rfdetr = lambda: (counts.__setitem__("rfdetr", counts["rfdetr"] + 1) or _StubRF())  # type: ignore[method-assign]

        pipe.inspect_rgb(rgb, source_name="frame1")
        pipe.inspect_rgb(rgb, source_name="frame2")
        self.assertEqual(counts["hide"], 1)
        self.assertEqual(counts["dinov2"], 1)
        self.assertEqual(counts["rfdetr"], 1)
        self.assertEqual(counts["unloaded"], 0)
        self.assertEqual(len(pipe.loaded_stage_names()), 3)

        pipe.unload()
        self.assertEqual(counts["unloaded"], 3)
        self.assertEqual(pipe.loaded_stage_names(), [])

    def test_persistent_session_keeps_models_across_presets_and_nesting(self) -> None:
        from unittest.mock import patch
        from experiments.gui.app import _PersistentModelSession
        from experiments.gcode.calibration import PlotterCalibration

        counts = {"hide": 0, "dinov2": 0, "rfdetr": 0, "gdino": 0, "sam2_refine": 0, "rfdetr_mc": 0, "unloaded": 0}
        rgb = np.full((64, 64, 3), 90, dtype=np.uint8)
        sil = np.ones((64, 64), dtype=np.uint8)
        hide_res = HideSegmentationResult(
            hide_mask=sil,
            silhouette_mask=sil,
            hole_candidates_mask=np.zeros((64, 64), dtype=np.uint8),
            is_full_frame=True,
            method="stub",
        )

        class _StubStage:
            def __init__(self, key: str) -> None:
                self.key = key
                self._model = object()
                self.min_conf = 0.2
                self.anomaly_thresh = 0.55

            def load(self) -> None:
                pass

            def segment(self, _rgb):
                return hide_res

            def score_map(self, _rgb, _hide):
                return np.zeros((64, 64), dtype=np.float32), []

            def propose(self, _rgb, _hide):
                return []

            def refine(self, _rgb, props, _hide):
                return props

            def unload(self) -> None:
                counts["unloaded"] += 1

        def _make_stage(key: str):
            counts[key] += 1
            return _StubStage(key)

        session = _PersistentModelSession()
        cal = PlotterCalibration()

        with (
            patch("experiments.pipelines.run_hybrid.HybridPipeline._make_hide_segmenter", side_effect=lambda: _make_stage("hide")),
            patch("experiments.pipelines.run_hybrid.HybridPipeline._make_dinov2", side_effect=lambda: _make_stage("dinov2")),
            patch("experiments.pipelines.run_hybrid.HybridPipeline._make_rfdetr", side_effect=lambda: _make_stage("rfdetr")),
            patch("experiments.pipelines.run_hybrid.HybridPipeline._make_grounding_dino", side_effect=lambda: _make_stage("gdino")),
            patch("experiments.pipelines.run_hybrid.HybridPipeline._make_sam2_refiner", side_effect=lambda: _make_stage("sam2_refine")),
            patch("experiments.gui.app.Sam2HideSegmenter", side_effect=lambda **_kw: _make_stage("hide")),
            patch("experiments.gui.app.RFDETRProposer", side_effect=lambda **_kw: _make_stage("rfdetr_mc")),
        ):
            session.run(rgb, "a.png", "fast_anomaly", "sam2", cal, None, None, {})
            session.run(rgb, "b.png", "ungated", "sam2", cal, None, None, {})
            # Shared stages (hide:sam2, dinov2, rfdetr) should only be constructed once across presets.
            self.assertEqual(counts["hide"], 1)
            self.assertEqual(counts["dinov2"], 1)
            self.assertEqual(counts["rfdetr"], 1)
            self.assertEqual(counts["gdino"], 1)
            self.assertEqual(counts["sam2_refine"], 1)
            self.assertEqual(counts["unloaded"], 0)

            # Nesting should reuse cached hide:sam2 and keep rfdetr_mc across consecutive calls.
            _ = session.get_hide_segmenter("sam2", "cpu")
            _ = session.get_nesting_rfdetr("cpu")
            _ = session.get_nesting_rfdetr("cpu")
            self.assertEqual(counts["hide"], 1)
            self.assertEqual(counts["rfdetr_mc"], 1)
            self.assertEqual(counts["unloaded"], 0)

            st = session.status_dict()
            self.assertTrue(st["loaded"])
            self.assertGreater(st["rss_mb"], 0.0)
            self.assertIn("rfdetr_mc", st["stages"])

            st_after = session.unload()
            self.assertFalse(st_after["loaded"])
            self.assertEqual(st_after["stages"], [])
            self.assertEqual(counts["unloaded"], 6)


if __name__ == "__main__":
    unittest.main()
