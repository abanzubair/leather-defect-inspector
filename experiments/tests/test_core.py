"""Unit tests for experiments.core contracts, device helpers, and tiling."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from experiments.core import (
    DefectProposal,
    HideSegmentationResult,
    InspectionResult,
    RefinedDefect,
    TileBox,
    clear_device_cache,
    compute_box_containment,
    compute_box_iou,
    compute_mask_containment,
    compute_mask_iou,
    generate_hide_tiles,
    get_memory_stats_mb,
    load_config,
    load_rgb_image,
    merge_tile_proposals,
    preferred_dtype,
    select_device,
)


class TestSchemaAndConfig(unittest.TestCase):
    def test_load_default_config(self) -> None:
        cfg = load_config()
        self.assertEqual(cfg["device"]["preferred"], "xpu")
        self.assertEqual(cfg["device"]["dtype"], "float16")
        self.assertEqual(cfg["layer0_hide"]["sam2_model_id"], "facebook/sam2.1-hiera-tiny")
        self.assertEqual(cfg["layer1_propose"]["sam3_model_id"], "facebook/sam3")
        self.assertEqual(
            cfg["layer1_propose"]["grounding_dino_model_id"],
            "IDEA-Research/grounding-dino-tiny",
        )
        self.assertEqual(cfg["layer1_propose"]["dinov2_model_id"], "facebook/dinov2-small")
        self.assertEqual(cfg["tiling"]["tile_size"], 768)

    def test_inspection_result_json_safe_to_dict(self) -> None:
        h, w = 64, 80
        silhouette = np.ones((h, w), dtype=bool)
        hole = np.zeros((h, w), dtype=bool)
        hole[10:20, 10:20] = True
        hide_mask = silhouette & ~hole

        hide = HideSegmentationResult(
            hide_mask=hide_mask,
            silhouette_mask=silhouette,
            hole_candidates_mask=hole,
            is_full_frame=False,
            method="sam2_hide",
            confidence=0.95,
            latency_ms=12.5,
            metadata={"np_val": np.float32(0.75), "cfg_path": Path("a/b.yaml")},
        )
        proposal = DefectProposal(
            box_xyxy=(10.0, 10.0, 20.0, 20.0),
            score=0.88,
            label="hole",
            source="topology_hole",
            mask=hole,
            prompt_point_xy=(15.0, 15.0),
            metadata={"tile_idx": np.int64(0)},
        )
        defect = RefinedDefect(
            defect_id=1,
            label="hole",
            confidence=0.91,
            box_xyxy=(10.0, 10.0, 20.0, 20.0),
            mask=hole,
            area_px=100,
            centroid_px=(15.0, 15.0),
            sources=["topology_hole", "sam3"],
            waypoints_px=[[10.0, 10.0], [20.0, 10.0], [20.0, 20.0], [10.0, 20.0]],
        )
        anomaly_map = np.linspace(0.0, 1.0, h * w, dtype=np.float32).reshape(h, w)
        result = InspectionResult(
            image_path="sample_images/test1.png",
            image_shape=(h, w),
            hide=hide,
            proposals=[proposal],
            defects=[defect],
            usable_leather_pct=98.04,
            total_latency_ms=42.0,
            stage_timings_ms={"layer0": 12.5, "layer1": 20.0, "layer2": 9.5},
            peak_memory_mb=512.0,
            anomaly_map=anomaly_map,
        )

        payload = result.to_dict()
        dumped = json.dumps(payload)
        parsed = json.loads(dumped)

        self.assertEqual(parsed["image_shape"], [h, w])
        self.assertEqual(parsed["hide"]["hole_candidates_mask"]["area_px"], 100)
        self.assertEqual(parsed["hide"]["hide_mask"]["area_px"], h * w - 100)
        self.assertEqual(parsed["proposal_count"], 1)
        self.assertEqual(parsed["defect_count"], 1)
        self.assertEqual(parsed["defects"][0]["mask"]["area_px"], 100)
        self.assertEqual(parsed["anomaly_map"]["shape"], [h, w])
        self.assertAlmostEqual(parsed["anomaly_map"]["max"], 1.0, places=5)


class TestDeviceHelpers(unittest.TestCase):
    def test_select_device_and_dtype(self) -> None:
        cpu_dev = select_device("cpu")
        self.assertEqual(cpu_dev.type, "cpu")
        self.assertEqual(preferred_dtype(cpu_dev), torch.float32)

        auto_dev = select_device(None)
        if hasattr(torch, "xpu") and torch.xpu.is_available():
            self.assertEqual(auto_dev.type, "xpu")
            self.assertEqual(preferred_dtype(auto_dev), torch.float16)
        elif torch.cuda.is_available():
            self.assertEqual(auto_dev.type, "cuda")
            self.assertEqual(preferred_dtype(auto_dev), torch.float16)
        else:
            self.assertEqual(auto_dev.type, "cpu")
            self.assertEqual(preferred_dtype(auto_dev), torch.float32)

    def test_memory_stats_and_cache_clear(self) -> None:
        dev = select_device(None)
        clear_device_cache(dev)
        stats = get_memory_stats_mb(dev)
        self.assertGreater(stats["process_rss_mb"], 0.0)
        self.assertGreater(stats["system_total_mb"], 0.0)
        self.assertGreaterEqual(stats["peak_memory_mb"], stats["process_rss_mb"])
        if dev.type == "xpu":
            self.assertGreater(stats["device_total_mb"], 1000.0)

    def test_load_rgb_image_roundtrip_and_missing(self) -> None:
        with self.assertRaises(FileNotFoundError):
            load_rgb_image("non_existent_path_xyz.png")

        with tempfile.TemporaryDirectory() as tmpdir:
            img_path = Path(tmpdir) / "sample.png"
            arr = np.zeros((32, 48, 3), dtype=np.uint8)
            arr[:, :, 0] = 200
            arr[:, :, 1] = 50
            arr[:, :, 2] = 10
            Image.fromarray(arr, mode="RGB").save(img_path)

            loaded = load_rgb_image(img_path)
            self.assertEqual(loaded.shape, (32, 48, 3))
            self.assertEqual(loaded.dtype, np.uint8)
            self.assertTrue(np.array_equal(loaded, arr))


class TestTilingAndMerging(unittest.TestCase):
    def test_generate_tiles_over_hide_bbox(self) -> None:
        h, w = 2000, 2400
        hide_mask = np.zeros((h, w), dtype=np.uint8)
        hide_mask[200:1600, 300:1900] = 1

        tiles = generate_hide_tiles(
            (h, w),
            hide_mask=hide_mask,
            tile_size=768,
            overlap=0.25,
            include_global=True,
        )
        self.assertGreater(len(tiles), 1)
        self.assertTrue(tiles[0].is_global)
        self.assertEqual(tiles[0], TileBox(300, 200, 1900, 1600, is_global=True))

        # Verify local tiles stay within the hide bounding box and cover all foreground pixels
        covered = np.zeros((h, w), dtype=bool)
        for tile in tiles[1:]:
            self.assertFalse(tile.is_global)
            self.assertGreaterEqual(tile.x1, 300)
            self.assertGreaterEqual(tile.y1, 200)
            self.assertLessEqual(tile.x2, 1900)
            self.assertLessEqual(tile.y2, 1600)
            self.assertLessEqual(tile.width, 768)
            self.assertLessEqual(tile.height, 768)
            covered[tile.y1 : tile.y2, tile.x1 : tile.x2] = True

        self.assertTrue(np.all(covered[hide_mask > 0]))

    def test_generate_tiles_skips_empty_mask_and_small_image(self) -> None:
        empty_mask = np.zeros((500, 500), dtype=np.uint8)
        self.assertEqual(generate_hide_tiles((500, 500), hide_mask=empty_mask), [])

        small_tiles = generate_hide_tiles(
            (400, 500), hide_mask=None, tile_size=768, include_global=True
        )
        self.assertEqual(len(small_tiles), 1)
        self.assertEqual(small_tiles[0].as_tuple, (0, 0, 500, 400))

    def test_iou_and_containment_metrics(self) -> None:
        self.assertAlmostEqual(
            compute_box_iou((0, 0, 10, 10), (0, 0, 10, 10)), 1.0
        )
        self.assertAlmostEqual(
            compute_box_iou((0, 0, 10, 10), (20, 20, 30, 30)), 0.0
        )
        self.assertAlmostEqual(
            compute_box_containment((2, 2, 6, 6), (0, 0, 10, 10)), 1.0
        )

        m1 = np.zeros((20, 20), dtype=bool)
        m2 = np.zeros((20, 20), dtype=bool)
        m1[2:10, 2:10] = True
        m2[4:8, 4:8] = True
        self.assertAlmostEqual(compute_mask_iou(m1, m2), 16.0 / 64.0)
        self.assertAlmostEqual(compute_mask_containment(m1, m2), 1.0)

    def test_merge_tile_proposals_nms_and_containment(self) -> None:
        # Duplicate overlapping boxes + contained box from global/tile split + distinct box
        p_best = DefectProposal(
            box_xyxy=(100.0, 100.0, 200.0, 200.0),
            score=0.90,
            label="cut",
            source="rfdetr",
        )
        p_iou_dup = DefectProposal(
            box_xyxy=(105.0, 105.0, 205.0, 205.0),
            score=0.75,
            label="cut",
            source="rfdetr",
        )
        p_contained_dup = DefectProposal(
            box_xyxy=(120.0, 120.0, 180.0, 180.0),
            score=0.70,
            label="cut",
            source="rfdetr",
        )
        p_different_label = DefectProposal(
            box_xyxy=(100.0, 100.0, 200.0, 200.0),
            score=0.65,
            label="scratch",
            source="rfdetr",
        )
        p_far = DefectProposal(
            box_xyxy=(500.0, 500.0, 560.0, 560.0),
            score=0.60,
            label="cut",
            source="rfdetr",
        )

        merged = merge_tile_proposals(
            [p_contained_dup, p_far, p_iou_dup, p_different_label, p_best],
            iou_thresh=0.55,
            containment_thresh=0.70,
        )
        self.assertEqual(len(merged), 3)
        self.assertEqual([p.score for p in merged], [0.90, 0.65, 0.60])

        merged_agnostic = merge_tile_proposals(
            [p_best, p_different_label],
            iou_thresh=0.55,
            containment_thresh=0.70,
            class_agnostic=True,
        )
        self.assertEqual(len(merged_agnostic), 1)
        self.assertEqual(merged_agnostic[0].label, "cut")


if __name__ == "__main__":
    unittest.main()
