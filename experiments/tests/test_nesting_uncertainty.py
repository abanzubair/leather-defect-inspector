"""Unit and FastAPI integration tests for MC-Dropout uncertainty & order-keyed nesting."""

from __future__ import annotations

from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

from fastapi.testclient import TestClient
import numpy as np
import torch
import torch.nn as nn

from experiments.core.schema import HideSegmentationResult, RefinedDefect
from experiments.gui.app import create_app
from experiments.nesting import (
    CuttingPattern,
    OrderProfileStore,
    classify_defect_severity,
    compare_orders_on_hide,
    render_nesting_comparison,
    render_single_order_nesting,
    run_mc_dropout_segmentation,
)
from experiments.nesting.uncertainty import _MCDropoutContext


def _make_hide(h: int = 240, w: int = 360) -> HideSegmentationResult:
    sil = np.zeros((h, w), dtype=np.uint8)
    sil[10 : h - 10, 10 : w - 10] = 1
    return HideSegmentationResult(
        hide_mask=sil.copy(),
        silhouette_mask=sil,
        hole_candidates_mask=np.zeros((h, w), dtype=np.uint8),
        is_full_frame=False,
        method="test_hide",
    )


class TestOrderProfilesAndSeverity(unittest.TestCase):
    def test_persistent_profile_store_and_recalibration(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store_path = Path(tmp) / "profiles.json"
            store = OrderProfileStore(store_path)
            self.assertTrue(store_path.is_file())
            self.assertGreaterEqual(len(store.list_profiles()), 4)

            strict = store.get("ORD-AUTO-001")
            perm = store.get("ORD-FOOT-004")
            self.assertLess(strict.variance_tolerance, perm.variance_tolerance)
            self.assertLess(strict.critical_area_px, perm.critical_area_px)

            with self.assertRaises(KeyError):
                store.get("ORD-DOES-NOT-EXIST")

            # Identical defect map yields different severity & usable area across orders.
            hide = _make_hide(600, 600)
            mask = np.zeros((600, 600), dtype=np.uint8)
            mask[280:304, 50:550] = 1  # 24x500 = 12,000 px (>= 10k automotive, minor under footwear)
            defect = RefinedDefect(
                defect_id=1,
                label="fold",
                confidence=0.78,
                box_xyxy=(50.0, 280.0, 550.0, 304.0),
                mask=mask,
                area_px=12000,
                centroid_px=(300.0, 292.0),
                sources=["rfdetr_mc_dropout"],
            )
            sev_strict = classify_defect_severity([defect], hide, strict)
            sev_perm = classify_defect_severity([defect], hide, perm)
            self.assertEqual(sev_strict.instances[0].severity, "critical")
            self.assertEqual(sev_perm.instances[0].severity, "minor")
            self.assertLess(sev_strict.usable_pct, sev_perm.usable_pct)


class TestMCDropoutAndOptimizer(unittest.TestCase):
    def test_mc_dropout_context_restores_original_state(self) -> None:
        class _ToyNet(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.decoder = nn.Sequential(nn.Linear(4, 4), nn.Dropout(p=0.0))

        net = _ToyNet()
        net.eval()
        drop = net.decoder[1]
        self.assertEqual(drop.p, 0.0)
        self.assertFalse(drop.training)

        with _MCDropoutContext(net, dropout_p=0.12, target_substrings=("decoder",)):
            self.assertAlmostEqual(drop.p, 0.12)
            _ = net.decoder(torch.ones(1, 4))
            self.assertTrue(drop.training)

        self.assertEqual(drop.p, 0.0)
        self.assertFalse(drop.training)

    def test_mc_dropout_variance_shifts_strict_placement_away_from_ambiguous_zone(self) -> None:
        hide = _make_hide(240, 360)
        rgb = np.full((240, 360, 3), 120, dtype=np.uint8)

        # Top-left region [30:110, 30:130] flickers between passes (ambiguous uncertain region).
        # Bottom-right region [140:210, 220:320] stays clean across all passes.
        pass_counter = {"idx": 0}

        def _stochastic_predict(_img: np.ndarray, threshold: float):
            i = pass_counter["idx"]
            pass_counter["idx"] += 1
            if i % 2 == 0:
                mk = np.zeros((240, 360), dtype=np.float32)
                mk[40:100, 35:115] = 1.0
                return SimpleNamespace(
                    xyxy=np.array([[35.0, 40.0, 115.0, 100.0]]),
                    confidence=np.array([0.42], dtype=np.float32),
                    class_id=np.array([2], dtype=np.int64),
                    mask=np.array([mk]),
                )
            return SimpleNamespace(
                xyxy=np.zeros((0, 4)),
                confidence=np.zeros((0,)),
                class_id=np.zeros((0,), dtype=np.int64),
                mask=None,
            )

        mc_res = run_mc_dropout_segmentation(
            rgb,
            hide,
            predict_fn=_stochastic_predict,
            class_names={2: "fold"},
            n_passes=6,
            dropout_p=0.06,
            min_conf=0.15,
            prob_threshold=0.15,
            ood_var_thresh=0.01,
            ood_area_frac=0.50,
        )
        self.assertGreater(float(mc_res.variance_map[70, 75]), 0.03)
        self.assertEqual(float(mc_res.variance_map[170, 260]), 0.0)
        self.assertFalse(mc_res.ood_warning)

        pattern = CuttingPattern(name="Test Panel", width_px=100, height_px=70, angles_deg=(0.0,))
        comp = compare_orders_on_hide(
            hide,
            mc_res,
            strict_order_id="ORD-AUTO-001",
            permissive_order_id="ORD-FOOT-004",
            pattern=pattern,
            packing_weight=15.0,
        )

        # Strict order must move away from the top-left uncertain patch; permissive can use/accept closer spots.
        self.assertIsNotNone(comp.strict_plan.best_placement)
        self.assertIsNotNone(comp.permissive_plan.best_placement)
        self.assertGreater(comp.center_shift_px, 40.0)
        self.assertGreater(
            len(comp.permissive_plan.packed_placements),
            len(comp.strict_plan.packed_placements),
        )

        vis = render_nesting_comparison(rgb, hide, mc_res, comp)
        self.assertEqual(vis.ndim, 3)
        self.assertEqual(vis.shape[2], 3)

        single_vis = render_single_order_nesting(rgb, hide, comp.strict_plan)
        self.assertEqual(single_vis.ndim, 3)
        self.assertEqual(single_vis.shape[2], 3)

    def test_ood_warning_triggers_on_broad_variance(self) -> None:
        hide = _make_hide(120, 120)
        rgb = np.zeros((120, 120, 3), dtype=np.uint8)
        idx = {"n": 0}

        def _noisy_predict(_img: np.ndarray, _th: float):
            idx["n"] += 1
            if idx["n"] % 2 == 0:
                mk = np.ones((120, 120), dtype=np.float32)
                return SimpleNamespace(
                    xyxy=np.array([[10.0, 10.0, 110.0, 110.0]]),
                    confidence=np.array([0.45], dtype=np.float32),
                    class_id=np.array([0], dtype=np.int64),
                    mask=np.array([mk]),
                )
            return SimpleNamespace(xyxy=np.zeros((0, 4)), confidence=np.zeros((0,)), class_id=np.zeros((0,), dtype=np.int64), mask=None)

        mc_res = run_mc_dropout_segmentation(
            rgb,
            hide,
            predict_fn=_noisy_predict,
            class_names={0: "color"},
            n_passes=4,
            min_conf=0.15,
            prob_threshold=0.15,
            ood_var_thresh=0.01,
            ood_area_frac=0.20,
        )
        self.assertTrue(mc_res.ood_warning)
        self.assertGreater(mc_res.ood_fraction, 0.5)


class TestNestingGuiEndpoints(unittest.TestCase):
    def test_nesting_profiles_and_compare_routes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            def _mock_nesting_runner(
                image_rgb,
                image_name,
                strict_order_id,
                permissive_order_id,
                hide_method,
                n_passes,
                dropout_p,
                pattern_w_px,
                pattern_h_px,
            ):
                return {
                    "image_name": image_name,
                    "mc_dropout": {
                        "n_passes": n_passes,
                        "dropout_p": dropout_p,
                        "max_variance": 0.042,
                        "ood_warning": False,
                    },
                    "comparison": {
                        "strict_plan": {"profile": {"order_id": strict_order_id}, "packed_count": 2, "material_utilization_pct": 40.0},
                        "permissive_plan": {"profile": {"order_id": permissive_order_id}, "packed_count": 4, "material_utilization_pct": 75.0},
                        "shared_candidate_table": [],
                        "center_shift_px": 120.0,
                        "panel_count_delta": 2,
                    },
                    "comparison_image": "data:image/png;base64,AAAA",
                }

            app = create_app(calibration_dir=tmp, nesting_runner=_mock_nesting_runner)
            client = TestClient(app)

            r_prof = client.get("/api/nesting/profiles")
            self.assertEqual(r_prof.status_code, 200)
            profiles = r_prof.json()["profiles"]
            self.assertTrue(any(p["order_id"] == "ORD-AUTO-001" for p in profiles))

            import cv2
            ok, encoded = cv2.imencode(".png", np.full((64, 64, 3), 120, dtype=np.uint8))
            self.assertTrue(ok)
            r_cmp = client.post(
                "/api/nesting/compare",
                files={"image": ("hide.png", encoded.tobytes(), "image/png")},
                data={
                    "strict_order_id": "ORD-AUTO-001",
                    "permissive_order_id": "ORD-FOOT-004",
                    "n_passes": "6",
                    "dropout_p": "0.06",
                },
            )
            self.assertEqual(r_cmp.status_code, 200)
            payload = r_cmp.json()
            self.assertEqual(payload["comparison"]["panel_count_delta"], 2)
            self.assertEqual(payload["comparison"]["center_shift_px"], 120.0)

            r_bad = client.post(
                "/api/nesting/compare",
                files={"image": ("hide.png", encoded.tobytes(), "image/png")},
                data={"strict_order_id": "ORD-BAD-999"},
            )
            self.assertEqual(r_bad.status_code, 400)

            r_single = client.post(
                "/api/nesting/compare",
                files={"image": ("hide.png", encoded.tobytes(), "image/png")},
                data={"mode": "single", "order_id": "ORD-AUTO-001", "hide_method": "sam3"},
            )
            self.assertEqual(r_single.status_code, 200)

            r_bad_mode = client.post(
                "/api/nesting/compare",
                files={"image": ("hide.png", encoded.tobytes(), "image/png")},
                data={"mode": "invalid_mode"},
            )
            self.assertEqual(r_bad_mode.status_code, 400)


if __name__ == "__main__":
    unittest.main()
