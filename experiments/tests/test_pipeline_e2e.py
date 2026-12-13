"""End-to-end unit and integration tests for the experiments/ leather inspection pipeline."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
from PIL import Image

from experiments.core import load_rgb_image
from experiments.core.schema import (
    DefectProposal,
    HideSegmentationResult,
    InspectionResult,
    RefinedDefect,
)
from experiments.pipelines.run_hybrid import HybridPipeline, VALID_PRESETS, _compute_usable_pct
from experiments.stages.layer0_hide import LabBaselineHideSegmenter, detect_topological_holes
from experiments.stages.layer2_refine import fuse_and_filter, normalize_defect_label


REPO_ROOT = Path(__file__).resolve().parents[2]
SAMPLE_DIR = REPO_ROOT / "sample_images"


def _make_synthetic_hide_with_cutout(
    h: int = 256, w: int = 320
) -> tuple[np.ndarray, HideSegmentationResult]:
    """Create a synthetic warm-brown leather sheet on bright white backing with one cutout."""
    rgb = np.full((h, w, 3), 240, dtype=np.uint8)
    # Leather rectangle [30:226, 40:280]
    rgb[30:226, 40:280] = (120, 75, 45)
    # Circular through-hole exposing white backing at center (160, 128), radius 16
    yy, xx = np.ogrid[:h, :w]
    hole = ((xx - 160) ** 2 + (yy - 128) ** 2) <= 16**2
    rgb[hole] = (242, 242, 242)

    silhouette = np.zeros((h, w), dtype=np.uint8)
    silhouette[30:226, 40:280] = 1
    hide_mask = silhouette.copy()
    hide_mask[hole] = 0

    hide = HideSegmentationResult(
        hide_mask=hide_mask,
        silhouette_mask=silhouette,
        hole_candidates_mask=hole.astype(np.uint8),
        is_full_frame=False,
        method="synthetic_hide",
        confidence=0.99,
    )
    return rgb, hide


class TestLayer0HideAndTopology(unittest.TestCase):
    def test_lab_baseline_full_frame_and_dark_sheet(self) -> None:
        seg = LabBaselineHideSegmenter()
        try:
            if (SAMPLE_DIR / "mvtec_good.png").exists():
                mvtec_rgb = load_rgb_image(SAMPLE_DIR / "mvtec_good.png")
                res = seg.segment(mvtec_rgb)
                self.assertTrue(res.is_full_frame)
                self.assertEqual(res.hide_mask.shape, mvtec_rgb.shape[:2])
                self.assertGreater(int(np.count_nonzero(res.silhouette_mask)), 0)

            if (SAMPLE_DIR / "test4.png").exists():
                test4_rgb = load_rgb_image(SAMPLE_DIR / "test4.png")
                res4 = seg.segment(test4_rgb)
                holes4 = detect_topological_holes(test4_rgb, res4)
                self.assertEqual(
                    len(holes4),
                    0,
                    f"Expected 0 fake topological holes on clean test4.png, got {len(holes4)}",
                )
        finally:
            seg.unload()

    def test_topological_hole_detection_synthetic_and_concrete(self) -> None:
        rgb, hide = _make_synthetic_hide_with_cutout()
        holes = detect_topological_holes(rgb, hide)
        self.assertGreaterEqual(len(holes), 1)
        self.assertEqual(holes[0].label, "hole")
        self.assertEqual(holes[0].source, "topology_hole")
        self.assertIsNotNone(holes[0].prompt_point_xy)
        px, py = holes[0].prompt_point_xy
        self.assertTrue(hide.hole_candidates_mask[int(round(py)), int(round(px))] > 0)

        if (SAMPLE_DIR / "concrete.webp").exists():
            seg = LabBaselineHideSegmenter()
            try:
                concrete_rgb = load_rgb_image(SAMPLE_DIR / "concrete.webp")
                concrete_hide = seg.segment(concrete_rgb)
                concrete_holes = detect_topological_holes(concrete_rgb, concrete_hide)
                self.assertGreaterEqual(len(concrete_holes), 1)
                for h_prop in concrete_holes:
                    self.assertEqual(h_prop.label, "hole")
                    self.assertEqual(h_prop.source, "topology_hole")
            finally:
                seg.unload()


class TestLayer2FusionGate(unittest.TestCase):
    def test_label_normalization_and_arbitration(self) -> None:
        self.assertEqual(normalize_defect_label("poke"), "hole")
        self.assertEqual(normalize_defect_label("tear"), "cut")
        self.assertEqual(normalize_defect_label("scuff"), "scratch")
        self.assertEqual(normalize_defect_label("adhesive"), "glue")
        self.assertEqual(normalize_defect_label("stain"), "color")
        self.assertEqual(normalize_defect_label("crease"), "fold")

        rgb, hide = _make_synthetic_hide_with_cutout()
        h, w = rgb.shape[:2]

        # 1) Topology hole beats rfdetr glue on the same cutout.
        hole_mask = hide.hole_candidates_mask.copy()
        p_topo = DefectProposal(
            box_xyxy=(144.0, 112.0, 176.0, 144.0),
            score=0.90,
            label="hole",
            source="topology_hole",
            mask=hole_mask,
            prompt_point_xy=(160.0, 128.0),
        )
        p_rf_glue = DefectProposal(
            box_xyxy=(142.0, 110.0, 178.0, 146.0),
            score=0.82,
            label="glue",
            source="rfdetr",
            mask=hole_mask,
        )

        # 2) Strong contrast scratch on leather surface (sam3 vs rfdetr fold).
        scratch_mask = np.zeros((h, w), dtype=np.uint8)
        cv2.line(scratch_mask, (70, 75), (130, 75), 1, thickness=4)
        rgb[scratch_mask > 0] = (230, 215, 195)
        p_sam3_scratch = DefectProposal(
            box_xyxy=(68.0, 72.0, 132.0, 79.0),
            score=0.78,
            label="scratch",
            source="sam3",
            mask=scratch_mask,
        )
        p_rf_fold = DefectProposal(
            box_xyxy=(68.0, 71.0, 132.0, 80.0),
            score=0.72,
            label="fold",
            source="rfdetr",
            mask=scratch_mask,
        )

        # 3) Low-contrast single-source edge false positive near hide border should be suppressed.
        border_fp_mask = np.zeros((h, w), dtype=np.uint8)
        border_fp_mask[31:38, 42:72] = 1
        p_edge_fp = DefectProposal(
            box_xyxy=(42.0, 31.0, 72.0, 38.0),
            score=0.25,
            label="fold",
            source="rfdetr",
            mask=border_fp_mask,
        )

        amap = np.zeros((h, w), dtype=np.float32)
        amap[hole_mask > 0] = 0.85
        amap[scratch_mask > 0] = 0.72

        defects = fuse_and_filter(
            rgb,
            [p_topo, p_rf_glue, p_sam3_scratch, p_rf_fold, p_edge_fp],
            hide,
            anomaly_map=amap,
        )
        labels = [d.label for d in defects]
        self.assertIn("hole", labels)
        self.assertIn("scratch", labels)
        self.assertNotIn("glue", labels)
        self.assertNotIn("fold", labels)
        self.assertEqual(len(defects), 2)
        for d in defects:
            self.assertGreater(d.area_px, 0)
            self.assertGreaterEqual(len(d.waypoints_px), 2)

    def test_c_shaped_centroid_inside_mask_and_empty_inputs(self) -> None:
        h, w = 256, 256
        rgb = np.full((h, w, 3), 110, dtype=np.uint8)
        sil = np.ones((h, w), dtype=np.uint8)
        hide = HideSegmentationResult(
            hide_mask=sil,
            silhouette_mask=sil,
            hole_candidates_mask=np.zeros((h, w), dtype=np.uint8),
            is_full_frame=True,
            method="synthetic_full",
        )
        self.assertEqual(fuse_and_filter(rgb, [], hide), [])

        # Create high-contrast C-shape (~5.2% of hide) whose bounding-box center is empty.
        c_mask = np.zeros((h, w), dtype=np.uint8)
        c_mask[24:104, 24:44] = 1
        c_mask[24:44, 24:90] = 1
        c_mask[84:104, 24:90] = 1
        rgb[c_mask > 0] = (240, 240, 240)

        prop = DefectProposal(
            box_xyxy=(24.0, 24.0, 90.0, 104.0),
            score=0.92,
            label="cut",
            source="sam3",
            mask=c_mask,
        )
        amap = np.zeros((h, w), dtype=np.float32)
        amap[c_mask > 0] = 0.90
        defects = fuse_and_filter(rgb, [prop], hide, anomaly_map=amap)
        self.assertEqual(len(defects), 1)
        cx, cy = defects[0].centroid_px
        self.assertGreater(
            int(defects[0].mask[int(round(cy)), int(round(cx))]),
            0,
            f"Centroid {(cx, cy)} must lie inside the C-shaped defect mask",
        )

    def test_rescued_flat_hide_gating_vs_3d_product_mode(self) -> None:
        h, w = 256, 256
        # Textured warm leather with moderate vertical crack (delta_E ~ 9, below 3D 15.0 bar).
        rng = np.random.default_rng(7)
        rgb = np.full((h, w, 3), (140, 100, 72), dtype=np.uint8)
        noise = rng.integers(-4, 5, size=(h, w, 3), dtype=np.int16)
        rgb = np.clip(rgb.astype(np.int16) + noise, 0, 255).astype(np.uint8)

        crack_mask = np.zeros((h, w), dtype=np.uint8)
        crack_mask[60:180, 125:131] = 1
        rgb[crack_mask > 0] = (115, 80, 56)

        amap = np.full((h, w), 0.05, dtype=np.float32)
        amap[crack_mask > 0] = 0.72

        prop = DefectProposal(
            box_xyxy=(125.0, 60.0, 131.0, 180.0),
            score=0.74,
            label="surface_anomaly",
            source="dinov2_anomaly",
            mask=crack_mask,
        )

        # 1) Rescued close-up hide (is_full_frame=False, closeup_rescue_triggered=True, sil_frac ~0.64)
        # must use flat-hide gating and keep the single-source DINOv2 crack detection.
        sil_64 = np.zeros((h, w), dtype=np.uint8)
        sil_64[26:230, 26:230] = 1
        rescued_hide = HideSegmentationResult(
            hide_mask=sil_64,
            silhouette_mask=sil_64,
            hole_candidates_mask=np.zeros((h, w), dtype=np.uint8),
            is_full_frame=False,
            method="sam2_hide",
            metadata={"closeup_rescue_triggered": True},
        )
        rescued_defects = fuse_and_filter(rgb, [prop], rescued_hide, anomaly_map=amap)
        self.assertEqual(len(rescued_defects), 1)
        self.assertTrue(rescued_defects[0].metadata["gate_reason"].startswith("single_dinov2_strong_"))

        # 2) Non-full-frame hide covering >= 85% of the frame (without rescue flag) also uses flat-hide rules.
        sil_90 = np.zeros((h, w), dtype=np.uint8)
        sil_90[6:250, 6:250] = 1
        large_flat_hide = HideSegmentationResult(
            hide_mask=sil_90,
            silhouette_mask=sil_90,
            hole_candidates_mask=np.zeros((h, w), dtype=np.uint8),
            is_full_frame=False,
            method="sam2_hide",
        )
        large_defects = fuse_and_filter(rgb, [prop], large_flat_hide, anomaly_map=amap)
        self.assertEqual(len(large_defects), 1)

        # 3) Standard non-full-frame 3D product/panel (sil_frac ~0.64, no rescue flag) stays strict.
        product_hide = HideSegmentationResult(
            hide_mask=sil_64,
            silhouette_mask=sil_64,
            hole_candidates_mask=np.zeros((h, w), dtype=np.uint8),
            is_full_frame=False,
            method="sam2_hide",
        )
        product_defects = fuse_and_filter(rgb, [prop], product_hide, anomaly_map=amap)
        self.assertEqual(product_defects, [])

        # 4) Rescued flat hide also accepts an anomaly+contrast-confirmed GDINO crack (score 0.39)
        # while 3D-product mode stays strict unless edge_ratio >= 2.0 and anom_peak >= 0.55.
        gd_amap = np.full((h, w), 0.05, dtype=np.float32)
        gd_amap[crack_mask > 0] = 0.50
        gd_prop = DefectProposal(
            box_xyxy=(125.0, 60.0, 131.0, 180.0),
            score=0.39,
            label="crack",
            source="grounding_dino",
            mask=crack_mask,
        )
        gd_rescued = fuse_and_filter(rgb, [gd_prop], rescued_hide, anomaly_map=gd_amap)
        self.assertEqual(len(gd_rescued), 1)
        self.assertEqual(
            gd_rescued[0].metadata["gate_reason"],
            "single_gdino_flat_anomaly_contrast_verified",
        )
        self.assertEqual(fuse_and_filter(rgb, [gd_prop], product_hide, anomaly_map=gd_amap), [])


class TestHybridPipelineE2E(unittest.TestCase):
    def test_invalid_preset_raises(self) -> None:
        self.assertEqual(VALID_PRESETS, ("ungated", "sam2_sam3", "sam3_hybrid", "fast_anomaly"))
        with self.assertRaises(ValueError):
            HybridPipeline(preset="nonexistent_preset", device="cpu")

    def test_end_to_end_pipeline_with_stubbed_models_and_json_export(self) -> None:
        rgb, hide = _make_synthetic_hide_with_cutout()
        h, w = rgb.shape[:2]
        # Paint a clear bright cut on the hide so fusion gate accepts it.
        cut_mask = np.zeros((h, w), dtype=np.uint8)
        cv2.line(cut_mask, (80, 175), (150, 175), 1, thickness=5)
        rgb[cut_mask > 0] = (245, 240, 235)

        amap = np.zeros((h, w), dtype=np.float32)
        amap[hide.hole_candidates_mask > 0] = 0.88
        amap[cut_mask > 0] = 0.82

        cut_prop = DefectProposal(
            box_xyxy=(78.0, 172.0, 152.0, 179.0),
            score=0.86,
            label="cut",
            source="rfdetr",
            mask=cut_mask,
            prompt_point_xy=(115.0, 175.0),
        )
        dino_prop = DefectProposal(
            box_xyxy=(76.0, 170.0, 154.0, 181.0),
            score=0.80,
            label="surface_anomaly",
            source="dinov2_anomaly",
            mask=cut_mask,
            prompt_point_xy=(115.0, 175.0),
        )
        gd_prop = DefectProposal(
            box_xyxy=(78.0, 171.0, 152.0, 180.0),
            score=0.74,
            label="cut",
            source="grounding_dino",
        )

        unloaded: list[str] = []

        class _StubHide:
            def segment(self, img: np.ndarray) -> HideSegmentationResult:
                return hide

            def unload(self) -> None:
                unloaded.append("hide")

        class _StubDINO:
            def score_map(
                self, img: np.ndarray, hide_res: HideSegmentationResult
            ) -> tuple[np.ndarray, list[DefectProposal]]:
                return amap, [dino_prop]

            def unload(self) -> None:
                unloaded.append("dinov2")

        class _StubRFDETR:
            def propose(
                self, img: np.ndarray, hide_res: HideSegmentationResult
            ) -> list[DefectProposal]:
                return [cut_prop]

            def unload(self) -> None:
                unloaded.append("rfdetr")

        class _StubGDINO:
            def propose(
                self, img: np.ndarray, hide_res: HideSegmentationResult
            ) -> list[DefectProposal]:
                return [gd_prop]

            def unload(self) -> None:
                unloaded.append("grounding_dino")

        class _StubRefiner:
            def refine(
                self,
                img: np.ndarray,
                props: list[DefectProposal],
                hide_res: HideSegmentationResult,
            ) -> list[DefectProposal]:
                return props

            def unload(self) -> None:
                unloaded.append("sam2_refine")

        with tempfile.TemporaryDirectory() as tmpdir:
            img_path = Path(tmpdir) / "synthetic_hide.png"
            Image.fromarray(rgb, mode="RGB").save(img_path)

            pipe = HybridPipeline(preset="ungated", device="cpu")
            with (
                patch.object(pipe, "_make_hide_segmenter", return_value=_StubHide()),
                patch.object(pipe, "_make_dinov2", return_value=_StubDINO()),
                patch.object(pipe, "_make_rfdetr", return_value=_StubRFDETR()),
                patch.object(pipe, "_make_grounding_dino", return_value=_StubGDINO()),
                patch.object(pipe, "_make_sam2_refiner", return_value=_StubRefiner()),
            ):
                results = pipe.run([img_path], stage_batching=True)

            self.assertEqual(len(results), 1)
            res = results[0]
            self.assertIsInstance(res, InspectionResult)
            self.assertEqual(res.image_shape, (h, w))
            self.assertEqual(
                unloaded,
                ["hide", "dinov2", "rfdetr", "grounding_dino", "sam2_refine"],
            )
            self.assertIsNotNone(res.anomaly_map)
            self.assertEqual(res.anomaly_map.shape, (h, w))

            defect_labels = {d.label for d in res.defects}
            self.assertIn("hole", defect_labels)
            self.assertIn("cut", defect_labels)
            self.assertTrue(all(isinstance(d, RefinedDefect) for d in res.defects))
            self.assertGreater(res.usable_leather_pct, 80.0)
            self.assertLess(res.usable_leather_pct, 100.0)
            self.assertEqual(
                round(_compute_usable_pct(hide, res.defects), 4),
                round(res.usable_leather_pct, 4),
            )

            # JSON export round-trip check
            out_json = Path(tmpdir) / "inspection.json"
            payload = res.to_dict()
            out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            parsed = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertEqual(parsed["image_shape"], [h, w])
            self.assertEqual(parsed["defect_count"], len(res.defects))
            self.assertIn("layer0_hide", parsed["stage_timings_ms"])
            self.assertIn("layer2_fusion_gate", parsed["stage_timings_ms"])
            self.assertIsNotNone(parsed["anomaly_map"])

    def test_sam2_hide_enclosing_belt_and_multi_piece_components(self) -> None:
        from experiments.stages.layer0_hide._classical_mask import create_leather_mask
        from experiments.stages.layer0_hide.sam2_hide import Sam2HideSegmenter
        from experiments.stages.layer0_hide.sam3_hide import Sam3HideSegmenter

        h, w = 240, 320
        rgb = np.full((h, w, 3), (35, 35, 38), dtype=np.uint8)
        # Central brown conveyor belt spanning top-to-bottom.
        rgb[:, 70:250] = (128, 114, 98)
        # Two separate tan leather pieces side-by-side on the belt.
        rgb[50:180, 105:152] = (178, 128, 108)
        rgb[50:180, 166:212] = (176, 126, 106)
        # Green tag that must be excluded.
        rgb[20:45, 220:245] = (30, 190, 40)

        lab_small = cv2.cvtColor(
            cv2.resize(rgb, (128, 128)).astype(np.float32) / 255.0, cv2.COLOR_RGB2LAB
        )
        outer_belt_box = [70.0, 2.0, 250.0, 238.0]
        inner_pair_box = [105.0, 50.0, 212.0, 180.0]
        self.assertTrue(
            Sam2HideSegmenter._is_enclosing_background_box(
                outer_belt_box, [inner_pair_box], lab_small, h, w
            )
        )

        outer_belt_mask = np.zeros((h, w), dtype=np.uint8)
        outer_belt_mask[:, 70:250] = 1
        inner_pair_mask = np.zeros((h, w), dtype=np.uint8)
        inner_pair_mask[50:180, 105:152] = 1
        inner_pair_mask[50:180, 166:212] = 1
        self.assertTrue(
            Sam3HideSegmenter._is_enclosing_background_mask(
                outer_belt_mask, [inner_pair_mask], lab_small
            )
        )

        raw_mask = np.zeros((h, w), dtype=np.uint8)
        raw_mask[50:180, 105:152] = 1
        raw_mask[50:180, 166:212] = 1
        raw_mask[20:45, 220:245] = 1
        kept = Sam2HideSegmenter._keep_leather_components(raw_mask, rgb)
        self.assertGreater(int(kept[100, 125]), 0)
        self.assertGreater(int(kept[100, 190]), 0)
        self.assertEqual(int(kept[30, 232]), 0)

        cal_mask = create_leather_mask(
            rgb,
            bg_color=(128, 114, 98),
            bg_tol=12.0,
            belt_roi_points=[[75, 5], [245, 5], [245, 235], [75, 235]],
            allow_multi_component=True,
        )
        self.assertGreater(int(cal_mask[100, 125]), 0)
        self.assertGreater(int(cal_mask[100, 190]), 0)

    def test_fusion_gate_slit_clustering_cut_remap_and_gdino_anomaly_verify(self) -> None:
        h, w = 256, 256
        rgb = np.full((h, w, 3), (40, 40, 45), dtype=np.uint8)
        rgb[28:228, 48:208] = (170, 124, 104)
        sil = np.zeros((h, w), dtype=np.uint8)
        sil[28:228, 48:208] = 1
        hide = HideSegmentationResult(
            hide_mask=sil,
            silhouette_mask=sil,
            hole_candidates_mask=np.zeros((h, w), dtype=np.uint8),
            is_full_frame=False,
            method="sam2_hide",
        )

        # Draw an elongated dark horizontal slit at x=96..156, y=148..156.
        slit_mask = np.zeros((h, w), dtype=np.uint8)
        slit_mask[148:157, 96:156] = 1
        rgb[slit_mask > 0] = (75, 52, 42)

        # Adjacent DINOv2 endpoint blob overlapping slightly at left tip.
        dino_tip = np.zeros((h, w), dtype=np.uint8)
        dino_tip[144:162, 86:104] = 1

        amap = np.zeros((h, w), dtype=np.float32)
        amap[144:162, 86:156] = 0.65

        p_gd = DefectProposal(
            box_xyxy=(96.0, 148.0, 156.0, 157.0),
            score=0.21,
            label="hole",
            source="grounding_dino",
            mask=slit_mask,
            metadata={"sam2_refined": True},
        )
        p_dino = DefectProposal(
            box_xyxy=(86.0, 144.0, 104.0, 162.0),
            score=0.64,
            label="surface_anomaly",
            source="dinov2_anomaly",
            mask=dino_tip,
            metadata={"sam2_refined": True},
        )

        defects = fuse_and_filter(rgb, [p_gd, p_dino], hide, anomaly_map=amap)
        self.assertEqual(len(defects), 1)
        self.assertEqual(defects[0].label, "cut")
        self.assertEqual(sorted(defects[0].sources), ["dinov2_anomaly", "grounding_dino"])
        # Should pick the crisp full slit mask rather than the smaller endpoint blob.
        self.assertGreater(defects[0].box_xyxy[2] - defects[0].box_xyxy[0], 45.0)

        # Also verify single-source GroundingDINO slit confirmed by anomaly map + edges.
        single_defects = fuse_and_filter(rgb, [p_gd], hide, anomaly_map=amap)
        self.assertEqual(len(single_defects), 1)
        self.assertEqual(single_defects[0].label, "cut")

    def test_closeup_rescue_analysis_and_4k_standardization(self) -> None:
        from experiments.stages.layer0_hide.sam2_hide import _analyze_closeup_leather
        from experiments.stages.layer1_propose import (
            canonicalize_defect_label,
            rescale_box_and_mask,
            standardize_large_hide_inputs,
        )

        # 1) Uniform close-up hide with small dark border strip should trigger close-up rescue.
        closeup = np.full((256, 256, 3), (170, 170, 168), dtype=np.uint8)
        closeup[:, 240:] = (35, 30, 28)
        is_uniform, _, fg_pts, neg_pts, _ = _analyze_closeup_leather(closeup)
        self.assertTrue(is_uniform)
        self.assertGreaterEqual(len(fg_pts), 1)
        self.assertGreaterEqual(len(neg_pts), 1)

        # 2) Narrow strap on contrasting bright background must NOT trigger close-up rescue.
        strap_scene = np.full((256, 256, 3), (242, 242, 242), dtype=np.uint8)
        strap_scene[80:176, 20:236] = (90, 55, 35)
        is_uniform_strap, _, _, _, _ = _analyze_closeup_leather(strap_scene)
        self.assertFalse(is_uniform_strap)

        # 3) Large >2500px hide standardization and coordinate roundtrip.
        big_rgb = np.full((2304, 4096, 3), 120, dtype=np.uint8)
        big_sil = np.ones((2304, 4096), dtype=np.uint8)
        big_hide = HideSegmentationResult(
            hide_mask=big_sil,
            silhouette_mask=big_sil,
            hole_candidates_mask=np.zeros((2304, 4096), dtype=np.uint8),
            is_full_frame=True,
            method="sam2_hide",
        )
        work_rgb, work_sil, orig_hw, was_resized = standardize_large_hide_inputs(big_rgb, big_hide)
        self.assertTrue(was_resized)
        self.assertEqual(orig_hw, (2304, 4096))
        self.assertEqual(work_rgb.shape[:2], (1152, 2048))
        self.assertEqual(work_sil.shape, (1152, 2048))

        w_mask = np.zeros((1152, 2048), dtype=np.uint8)
        w_mask[100:200, 300:400] = 1
        out_box, out_mask = rescale_box_and_mask(
            (300.0, 100.0, 400.0, 200.0), w_mask, (1152, 2048), (2304, 4096)
        )
        self.assertEqual(out_box, (600.0, 200.0, 800.0, 400.0))
        self.assertIsNotNone(out_mask)
        self.assertEqual(out_mask.shape, (2304, 4096))

        # 4) Domain defect label canonicalization
        self.assertEqual(canonicalize_defect_label("ease crack"), "crack")
        self.assertEqual(canonicalize_defect_label("peeling leather"), "peeling")
        self.assertEqual(canonicalize_defect_label("pinhole"), "hole")
        self.assertEqual(normalize_defect_label("ease_crack"), "crack")
        self.assertEqual(normalize_defect_label("wrinkle_crazing"), "crazing")

    def test_crazing_and_crack_cluster_marks_complete_area(self) -> None:
        from experiments.stages.layer1_propose import is_large_defect_exempt
        from experiments.stages.layer2_refine.sam2_refiner import Sam2DefectRefiner

        self.assertTrue(is_large_defect_exempt("wrinkle_crazing"))
        self.assertTrue(is_large_defect_exempt("crazing"))
        self.assertFalse(is_large_defect_exempt("crack"))

        h, w = 320, 320
        rng = np.random.default_rng(19)
        rgb = np.full((h, w, 3), (145, 145, 142), dtype=np.uint8)
        rgb = np.clip(rgb.astype(np.int16) + rng.integers(-2, 3, size=(h, w, 3)), 0, 255).astype(
            np.uint8
        )
        sil = np.ones((h, w), dtype=np.uint8)
        hide = HideSegmentationResult(
            hide_mask=sil,
            silhouette_mask=sil,
            hole_candidates_mask=np.zeros((h, w), dtype=np.uint8),
            is_full_frame=True,
            method="synthetic_full",
        )

        # Create a 22% crazing cluster region with distributed dark cracks inside it,
        # plus two nearby SAM3 crack detections just outside the RF-DETR zone and one
        # distant hole cutout that must remain separate.
        crazing_zone = np.zeros((h, w), dtype=np.uint8)
        crazing_zone[40:160, 120:300] = 1  # 120x180 = 21600 px (~21.1% of 320x320)
        for y in range(50, 155, 18):
            cv2.line(rgb, (130, y), (290, y + 6), (82, 82, 80), thickness=2)

        crack_a = np.zeros((h, w), dtype=np.uint8)
        cv2.line(crack_a, (95, 110), (95, 150), 1, thickness=4)  # 25px left of crazing_zone
        cv2.line(rgb, (95, 110), (95, 150), (72, 72, 70), thickness=3)

        crack_b = np.zeros((h, w), dtype=np.uint8)
        cv2.line(crack_b, (150, 175), (210, 175), 1, thickness=4)  # 15px below crazing_zone
        cv2.line(rgb, (150, 175), (210, 175), (72, 72, 70), thickness=3)

        hole_mask = np.zeros((h, w), dtype=np.uint8)
        cv2.circle(hole_mask, (45, 260), 14, 1, thickness=-1)
        rgb[hole_mask > 0] = (235, 235, 235)

        p_zone = DefectProposal(
            box_xyxy=(120.0, 40.0, 300.0, 160.0),
            score=0.39,
            label="wrinkle_crazing",
            source="rfdetr",
            mask=crazing_zone,
        )
        p_crack_a = DefectProposal(
            box_xyxy=(93.0, 108.0, 98.0, 152.0),
            score=0.49,
            label="crack",
            source="sam3",
            mask=crack_a,
            metadata={"sam2_refined": True},
        )
        p_crack_b = DefectProposal(
            box_xyxy=(148.0, 173.0, 212.0, 178.0),
            score=0.52,
            label="crack",
            source="sam3",
            mask=crack_b,
            metadata={"sam2_refined": True},
        )
        p_hole = DefectProposal(
            box_xyxy=(31.0, 246.0, 59.0, 274.0),
            score=0.88,
            label="hole",
            source="topology_hole",
            mask=hole_mask,
        )

        # Sam2DefectRefiner must preserve large regional crazing masks directly without
        # triggering SAM2 model inference or collapsing to a 10% cap.
        refiner = Sam2DefectRefiner(device="cpu")
        refined_zone_only = refiner.refine(rgb, [p_zone], hide)
        self.assertEqual(len(refined_zone_only), 1)
        self.assertGreaterEqual(int(np.count_nonzero(refined_zone_only[0].mask)), 21000)

        amap = np.zeros((h, w), dtype=np.float32)
        amap[hole_mask > 0] = 0.85
        defects = fuse_and_filter(
            rgb,
            [p_zone, p_crack_a, p_crack_b, p_hole],
            hide,
            anomaly_map=amap,
        )

        labels = sorted(d.label for d in defects)
        self.assertEqual(labels, ["crazing", "hole"])
        crazing_def = next(d for d in defects if d.label == "crazing")
        self.assertTrue(crazing_def.metadata.get("is_cluster_area"))
        self.assertGreaterEqual(crazing_def.area_px, 21600)
        # Complete area mask must enclose both adjacent crack_a (x=95) and crack_b (y=175).
        self.assertGreater(int(crazing_def.mask[130, 95]), 0)
        self.assertGreater(int(crazing_def.mask[175, 180]), 0)
        self.assertGreaterEqual(len(crazing_def.waypoints_px), 4)

        # Weak unconfirmed single-source SAM3 cracks on clean uniform leather must stay rejected.
        clean_rgb = np.full((h, w, 3), (145, 145, 142), dtype=np.uint8)
        weak_a = DefectProposal(
            box_xyxy=(93.0, 108.0, 98.0, 152.0),
            score=0.31,
            label="crack",
            source="sam3",
            mask=crack_a,
        )
        weak_b = DefectProposal(
            box_xyxy=(110.0, 108.0, 115.0, 152.0),
            score=0.33,
            label="crack",
            source="sam3",
            mask=np.roll(crack_a, 17, axis=1),
        )
        self.assertEqual(fuse_and_filter(clean_rgb, [weak_a, weak_b], hide, anomaly_map=amap), [])


if __name__ == "__main__":
    unittest.main()
