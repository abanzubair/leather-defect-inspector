"""CPU-only unit tests for the tiled training dataset preparation pipeline."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from experiments.core.tiling import TileBox
from experiments.training.export_prelabels import (
    CATEGORY_NAME_TO_ID,
    detect_pinholes_blackhat,
    detect_wrinkle_zones,
)
from experiments.training.prepare_tiled_dataset import (
    clip_annotation_to_tile,
    clip_polygon_to_rect,
    compute_standardized_size,
    main as prepare_main,
    polygon_area,
    prepare_tiled_dataset,
    stratified_image_split,
)

FACTORY_CATEGORIES = [
    {"id": 1, "name": "hole", "supercategory": "defect"},
    {"id": 2, "name": "cut_tear", "supercategory": "defect"},
    {"id": 3, "name": "scratch_crack", "supercategory": "defect"},
    {"id": 4, "name": "peeling_flaking", "supercategory": "defect"},
    {"id": 5, "name": "pinhole", "supercategory": "defect"},
    {"id": 6, "name": "scuff_abrasion", "supercategory": "defect"},
    {"id": 7, "name": "wrinkle_crazing", "supercategory": "defect"},
    {"id": 8, "name": "stain", "supercategory": "defect"},
]


def _make_rect_poly(x1: float, y1: float, x2: float, y2: float) -> list[float]:
    return [x1, y1, x2, y1, x2, y2, x1, y2]


def _validate_coco_split(
    test_case: unittest.TestCase,
    split_dir: Path,
    expected_cat_ids: set[int],
) -> dict:
    ann_path = split_dir / "_annotations.coco.json"
    test_case.assertTrue(ann_path.is_file(), f"Missing {ann_path}")
    with open(ann_path, encoding="utf-8") as fh:
        data = json.load(fh)

    for key in ("categories", "images", "annotations"):
        test_case.assertIn(key, data)

    cat_ids = {int(c["id"]) for c in data["categories"]}
    test_case.assertEqual(cat_ids, expected_cat_ids)

    img_by_id: dict[int, dict] = {}
    for img in data["images"]:
        img_id = int(img["id"])
        test_case.assertNotIn(img_id, img_by_id)
        img_by_id[img_id] = img

        tile_file = split_dir / img["file_name"]
        test_case.assertTrue(tile_file.is_file(), f"Missing tile image {tile_file}")
        with Image.open(tile_file) as pil_im:
            w, h = pil_im.size
        test_case.assertEqual(w, int(img["width"]))
        test_case.assertEqual(h, int(img["height"]))

    ann_ids: set[int] = set()
    for ann in data["annotations"]:
        ann_id = int(ann["id"])
        test_case.assertNotIn(ann_id, ann_ids)
        ann_ids.add(ann_id)

        img_id = int(ann["image_id"])
        test_case.assertIn(img_id, img_by_id)
        test_case.assertIn(int(ann["category_id"]), expected_cat_ids)
        test_case.assertEqual(int(ann["iscrowd"]), 0)
        test_case.assertGreater(float(ann["area"]), 0.0)

        tile_w = float(img_by_id[img_id]["width"])
        tile_h = float(img_by_id[img_id]["height"])
        bx, by, bw, bh = [float(v) for v in ann["bbox"]]
        test_case.assertGreater(bw, 0.0)
        test_case.assertGreater(bh, 0.0)
        test_case.assertGreaterEqual(bx, 0.0)
        test_case.assertGreaterEqual(by, 0.0)
        test_case.assertLessEqual(bx + bw, tile_w + 1e-4)
        test_case.assertLessEqual(by + bh, tile_h + 1e-4)

        segs = ann["segmentation"]
        test_case.assertIsInstance(segs, list)
        test_case.assertGreater(len(segs), 0)
        for poly in segs:
            test_case.assertGreaterEqual(len(poly), 6)
            test_case.assertEqual(len(poly) % 2, 0)
            xs = poly[0::2]
            ys = poly[1::2]
            test_case.assertTrue(all(0.0 <= x <= tile_w + 1e-4 for x in xs))
            test_case.assertTrue(all(0.0 <= y <= tile_h + 1e-4 for y in ys))

    return data


class TestStratifiedSplitAndScaling(unittest.TestCase):
    def test_stratified_image_split_zero_leakage_and_class_coverage(self) -> None:
        images = [{"id": i, "file_name": f"img_{i:02d}.png", "width": 1280, "height": 1280} for i in range(1, 21)]
        annotations = []
        ann_id = 1
        # 10 images with class 1, 5 images with class 2, 5 clean images.
        for i in range(1, 11):
            annotations.append({"id": ann_id, "image_id": i, "category_id": 1})
            ann_id += 1
        for i in range(11, 16):
            annotations.append({"id": ann_id, "image_id": i, "category_id": 2})
            ann_id += 1

        train_imgs, val_imgs = stratified_image_split(images, annotations, val_ratio=0.2, seed=42)
        self.assertEqual(len(train_imgs), 16)
        self.assertEqual(len(val_imgs), 4)

        train_ids = {img["id"] for img in train_imgs}
        val_ids = {img["id"] for img in val_imgs}
        self.assertTrue(train_ids.isdisjoint(val_ids))
        self.assertEqual(len(train_ids | val_ids), 20)

        # Class 1 (10 imgs -> 2 val), Class 2 (5 imgs -> 1 val), clean (5 imgs -> 1 val).
        self.assertEqual(sum(1 for i in val_ids if 1 <= i <= 10), 2)
        self.assertEqual(sum(1 for i in val_ids if 11 <= i <= 15), 1)
        self.assertEqual(sum(1 for i in val_ids if 16 <= i <= 20), 1)

    def test_standardized_size_matches_inference_scale(self) -> None:
        self.assertEqual(compute_standardized_size(4096, 2304), (2048, 1152, True))
        self.assertEqual(compute_standardized_size(2304, 4096), (1152, 2048, True))
        self.assertEqual(compute_standardized_size(2048, 1152), (2048, 1152, False))
        self.assertEqual(compute_standardized_size(1280, 960), (1280, 960, False))


class TestPolygonClipping(unittest.TestCase):
    def test_clip_polygon_to_rect_and_thresholds(self) -> None:
        # 200x100 rectangle straddling right edge of 640x640 tile at x=540..740 -> [540, 640] (100x100 inside)
        poly = [(540.0, 100.0), (740.0, 100.0), (740.0, 200.0), (540.0, 200.0)]
        clipped = clip_polygon_to_rect(poly, 640.0, 640.0)
        self.assertEqual(len(clipped), 4)
        self.assertAlmostEqual(polygon_area(clipped), 10000.0, places=3)

        tile = TileBox(x1=0, y1=0, x2=640, y2=640)
        ann, had_overlap = clip_annotation_to_tile(
            [poly],
            (540.0, 100.0, 740.0, 200.0),
            20000.0,
            tile,
            category_id=3,
            min_area_px=16.0,
            min_vis_ratio=0.15,
        )
        self.assertTrue(had_overlap)
        self.assertIsNotNone(ann)
        assert ann is not None
        self.assertEqual(ann["bbox"], [540.0, 100.0, 100.0, 100.0])
        self.assertAlmostEqual(ann["area"], 10000.0, places=2)

    def test_clip_drops_small_or_low_visibility_fragments(self) -> None:
        tile = TileBox(x1=0, y1=0, x2=640, y2=640)

        # Tiny 3x4 = 12 px polygon (< min_area_px=16)
        tiny_poly = [(10.0, 10.0), (13.0, 10.0), (13.0, 14.0), (10.0, 14.0)]
        ann_tiny, had_tiny = clip_annotation_to_tile(
            [tiny_poly], (10.0, 10.0, 13.0, 14.0), 12.0, tile, category_id=1
        )
        self.assertTrue(had_tiny)
        self.assertIsNone(ann_tiny)

        # Large 200x100 polygon where only 10x100 = 1000 px (5% < 15%) is inside tile
        sliver_poly = [(630.0, 100.0), (830.0, 100.0), (830.0, 200.0), (630.0, 200.0)]
        ann_sliver, had_sliver = clip_annotation_to_tile(
            [sliver_poly], (630.0, 100.0, 830.0, 200.0), 20000.0, tile, category_id=2
        )
        self.assertTrue(had_sliver)
        self.assertIsNone(ann_sliver)


class TestPrepareTiledDatasetEndToEnd(unittest.TestCase):
    def test_4k_scaling_zero_leakage_neg_ratio_and_coco_schema(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            images_dir = root / "raw_images"
            images_dir.mkdir(parents=True, exist_ok=True)
            out_dir = root / "tiled_out"

            # Create 10 synthetic 4K (4096x2304) images so 8 train / 2 valid.
            # When standardized -> 2048x1152 -> 8 tiles (640x640, overlap=0.20) per image.
            coco_images = []
            coco_anns = []
            ann_id = 1
            rng = np.random.default_rng(7)
            for idx in range(1, 11):
                fname = f"hide_{idx:02d}.jpg"
                arr = rng.integers(80, 140, size=(2304, 4096, 3), dtype=np.uint8)
                Image.fromarray(arr).save(images_dir / fname, format="JPEG", quality=85)
                coco_images.append(
                    {"id": idx, "file_name": fname, "width": 4096, "height": 2304}
                )
                # Place one defect in top-left tile (4K: [200, 200, 400, 400] -> 2048: [100, 100, 200, 200])
                # and one defect straddling the first tile boundary (4K: [1200, 200, 1400, 400] -> 2048: [600, 100, 700, 200])
                cat_id = 1 if idx <= 5 else 3
                coco_anns.append(
                    {
                        "id": ann_id,
                        "image_id": idx,
                        "category_id": cat_id,
                        "segmentation": [_make_rect_poly(200.0, 200.0, 400.0, 400.0)],
                        "bbox": [200.0, 200.0, 200.0, 200.0],
                        "area": 40000.0,
                        "iscrowd": 0,
                    }
                )
                ann_id += 1
                coco_anns.append(
                    {
                        "id": ann_id,
                        "image_id": idx,
                        "category_id": cat_id,
                        "segmentation": [_make_rect_poly(1200.0, 200.0, 1400.0, 400.0)],
                        "bbox": [1200.0, 200.0, 200.0, 200.0],
                        "area": 40000.0,
                        "iscrowd": 0,
                    }
                )
                ann_id += 1

            coco_path = root / "annotations.json"
            with open(coco_path, "w", encoding="utf-8") as fh:
                json.dump(
                    {
                        "categories": FACTORY_CATEGORIES,
                        "images": coco_images,
                        "annotations": coco_anns,
                    },
                    fh,
                )

            stats = prepare_tiled_dataset(
                coco_json=coco_path,
                images_dir=images_dir,
                output_dir=out_dir,
                val_ratio=0.2,
                tile_size=640,
                overlap=0.20,
                max_long_edge=2048,
                neg_ratio=0.25,
                seed=42,
            )

            self.assertEqual(stats["source_images"]["train_count"], 8)
            self.assertEqual(stats["source_images"]["valid_count"], 2)
            self.assertTrue(stats["source_images"]["zero_image_leakage"])

            expected_cats = {c["id"] for c in FACTORY_CATEGORIES}
            train_coco = _validate_coco_split(self, out_dir / "train", expected_cats)
            valid_coco = _validate_coco_split(self, out_dir / "valid", expected_cats)

            # Verify zero source-image leakage across tile metadata
            train_src_ids = {int(im["source_image_id"]) for im in train_coco["images"]}
            valid_src_ids = {int(im["source_image_id"]) for im in valid_coco["images"]}
            self.assertTrue(train_src_ids.isdisjoint(valid_src_ids))
            self.assertEqual(len(train_src_ids), 8)
            self.assertEqual(len(valid_src_ids), 2)

            # Verify standardized 4K->2048 scaling & 640x640 tile geometry
            for im in train_coco["images"] + valid_coco["images"]:
                self.assertEqual(im["width"], 640)
                self.assertEqual(im["height"], 640)

            # Verify straddling polygon [600, 100, 700, 200] was clipped to [600, 100, 640, 200] in x0_y0 tile
            x0_tiles = [im for im in train_coco["images"] if im["tile_box"] == [0, 0, 640, 640]]
            self.assertGreater(len(x0_tiles), 0)
            sample_tile_id = x0_tiles[0]["id"]
            sample_anns = [a for a in train_coco["annotations"] if a["image_id"] == sample_tile_id]
            # Should have the [100, 100, 100, 100] box AND the clipped [600, 100, 40, 100] box
            bboxes = sorted(sample_anns, key=lambda a: a["bbox"][0])
            self.assertEqual(len(bboxes), 2)
            self.assertEqual(bboxes[0]["bbox"], [100.0, 100.0, 100.0, 100.0])
            self.assertEqual(bboxes[1]["bbox"], [600.0, 100.0, 40.0, 100.0])

            # Verify negative ratio <= 0.25 per split
            for split_name in ("train", "valid"):
                sp = stats["splits"][split_name]
                self.assertGreater(sp["positive_tiles"], 0)
                self.assertGreater(sp["negative_tiles"], 0)
                self.assertLessEqual(sp["actual_neg_ratio"], 0.25 + 1e-4)

            self.assertTrue((out_dir / "dataset_stats.json").is_file())

    def test_cli_zero_neg_ratio(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            images_dir = root / "imgs"
            images_dir.mkdir()
            out_dir = root / "out_zero_neg"

            coco_images = []
            coco_anns = []
            for idx in (1, 2):
                fname = f"sample_{idx}.png"
                Image.new("RGB", (1280, 1280), color=(90, 70, 60)).save(images_dir / fname)
                coco_images.append({"id": idx, "file_name": fname, "width": 1280, "height": 1280})
                coco_anns.append(
                    {
                        "id": idx,
                        "image_id": idx,
                        "category_id": 1,
                        "segmentation": [_make_rect_poly(50.0, 50.0, 150.0, 150.0)],
                        "bbox": [50.0, 50.0, 100.0, 100.0],
                        "area": 10000.0,
                        "iscrowd": 0,
                    }
                )

            coco_path = root / "coco.json"
            with open(coco_path, "w", encoding="utf-8") as fh:
                json.dump(
                    {
                        "categories": FACTORY_CATEGORIES[:2],
                        "images": coco_images,
                        "annotations": coco_anns,
                    },
                    fh,
                )

            rc = prepare_main(
                [
                    "--coco-json",
                    str(coco_path),
                    "--images-dir",
                    str(images_dir),
                    "--output-dir",
                    str(out_dir),
                    "--val-ratio",
                    "0.5",
                    "--neg-ratio",
                    "0.0",
                    "--tile-ext",
                    ".png",
                ]
            )
            self.assertEqual(rc, 0)
            with open(out_dir / "dataset_stats.json", encoding="utf-8") as fh:
                stats = json.load(fh)
            self.assertEqual(stats["splits"]["train"]["negative_tiles"], 0)
            self.assertEqual(stats["splits"]["valid"]["negative_tiles"], 0)


class TestDetectPinholesBlackhat(unittest.TestCase):
    def test_detect_pinholes_filters_noise_dedups_and_survives_tiling(self) -> None:
        rng = np.random.default_rng(123)
        img = rng.integers(155, 165, size=(512, 512, 3), dtype=np.uint8)
        hide_mask = np.zeros((512, 512), dtype=np.uint8)
        hide_mask[20:492, 20:492] = 1

        # 1. Valid unannotated pinhole at (160, 160), radius 4 px (~50 px area)
        cv2.circle(img, (160, 160), 4, (30, 20, 15), thickness=-1)
        # 2. Pinhole already covered by an existing hole annotation at (320, 240)
        cv2.circle(img, (320, 240), 4, (30, 20, 15), thickness=-1)
        # 3. Dark spot inside an existing stain exclusion region at (400, 400)
        cv2.circle(img, (400, 400), 4, (30, 20, 15), thickness=-1)
        # 4. Elongated dark scratch at (220, 350)->(300, 350) (should fail aspect/circularity)
        cv2.line(img, (220, 350), (300, 350), (25, 20, 15), thickness=2)

        existing = [
            {
                "id": 1,
                "category_id": CATEGORY_NAME_TO_ID["hole"],
                "segmentation": [_make_rect_poly(312.0, 232.0, 328.0, 248.0)],
                "bbox": [312.0, 232.0, 16.0, 16.0],
                "area": 256.0,
                "iscrowd": 0,
            },
            {
                "id": 2,
                "category_id": CATEGORY_NAME_TO_ID["stain"],
                "segmentation": [_make_rect_poly(380.0, 380.0, 420.0, 420.0)],
                "bbox": [380.0, 380.0, 40.0, 40.0],
                "area": 1600.0,
                "iscrowd": 0,
            },
        ]

        detected = detect_pinholes_blackhat(
            img,
            hide_mask=hide_mask,
            existing_annotations=existing,
        )
        self.assertEqual(len(detected), 1)
        ann = detected[0]
        self.assertEqual(int(ann["category_id"]), CATEGORY_NAME_TO_ID["pinhole"])
        self.assertEqual(ann["attributes"]["source"], "blackhat_pinhole")

        bx, by, bw, bh = ann["bbox"]
        cx = bx + 0.5 * bw
        cy = by + 0.5 * bh
        self.assertAlmostEqual(cx, 160.0, delta=3.0)
        self.assertAlmostEqual(cy, 160.0, delta=3.0)
        # Padded 5 px radius around 8x8 dot survives 0.5x scaling + 640x640 tile clipping
        self.assertGreaterEqual(bw, 12.0)
        self.assertGreaterEqual(bh, 12.0)

        scaled_pts = [(x * 0.5, y * 0.5) for x, y in zip(ann["segmentation"][0][0::2], ann["segmentation"][0][1::2])]
        xs = [p[0] for p in scaled_pts]
        ys = [p[1] for p in scaled_pts]
        clipped, had_overlap = clip_annotation_to_tile(
            [scaled_pts],
            (min(xs), min(ys), max(xs), max(ys)),
            polygon_area(scaled_pts),
            TileBox(0, 0, 640, 640),
            category_id=int(ann["category_id"]),
        )
        self.assertTrue(had_overlap)
        self.assertIsNotNone(clipped)


class TestDetectWrinkleZones(unittest.TestCase):
    def test_detect_wrinkle_zones_sinusoidal_ridges_vs_uniform_leather(self) -> None:
        rng = np.random.default_rng(2026)
        h, w = 1024, 1024
        hide_mask = np.zeros((h, w), dtype=np.uint8)
        hide_mask[24 : h - 24, 24 : w - 24] = 1

        # 1. Uniform smooth leather with mild grain noise (+ an existing annotated hole) -> 0 false positives
        smooth_img = np.full((h, w, 3), 150, dtype=np.float32)
        smooth_img += rng.normal(0.0, 1.5, size=(h, w, 3))
        smooth_u8 = np.clip(smooth_img, 0, 255).astype(np.uint8)
        cv2.circle(smooth_u8, (200, 200), 18, (25, 20, 18), thickness=-1)
        hole_ann = {
            "id": 1,
            "category_id": CATEGORY_NAME_TO_ID["hole"],
            "segmentation": [_make_rect_poly(180.0, 180.0, 220.0, 220.0)],
            "bbox": [180.0, 180.0, 40.0, 40.0],
            "area": 1600.0,
            "iscrowd": 0,
        }
        self.assertEqual(
            detect_wrinkle_zones(smooth_u8, hide_mask=hide_mask, existing_annotations=[hole_ann]),
            [],
        )

        # 2. Parallel sinusoidal ridges in a 320x360 region -> detected as wrinkle_crazing
        ridged_img = smooth_img.copy()
        yy, xx = np.mgrid[0:h, 0:w]
        # Tapered sinusoidal wave oriented at ~25 deg so Scharr + coherence capture parallel ripples
        proj = 0.9 * (yy - 540.0) + 0.435 * (xx - 560.0)
        wave = 26.0 * np.sin((2.0 * np.pi / 16.0) * proj)
        env_y = np.clip(1.0 - np.abs(yy - 540.0) / 170.0, 0.0, 1.0)
        env_x = np.clip(1.0 - np.abs(xx - 560.0) / 190.0, 0.0, 1.0)
        ridge_patch = wave * (env_y * env_x) ** 0.5
        ridged_img += ridge_patch[:, :, None]
        ridged_u8 = np.clip(ridged_img, 0, 255).astype(np.uint8)
        cv2.circle(ridged_u8, (200, 200), 18, (25, 20, 18), thickness=-1)

        detected = detect_wrinkle_zones(
            ridged_u8,
            hide_mask=hide_mask,
            existing_annotations=[hole_ann],
        )
        self.assertEqual(len(detected), 1)
        zone = detected[0]
        self.assertEqual(int(zone["category_id"]), CATEGORY_NAME_TO_ID["wrinkle_crazing"])
        self.assertEqual(zone["attributes"]["source"], "ridge_wrinkle")
        self.assertGreaterEqual(float(zone["area"]), 25000.0)

        bx, by, bw, bh = zone["bbox"]
        cx = bx + 0.5 * bw
        cy = by + 0.5 * bh
        self.assertAlmostEqual(cx, 560.0, delta=60.0)
        self.assertAlmostEqual(cy, 540.0, delta=60.0)

        # 3. Re-running with the detected zone as an existing wrinkle_crazing annotation deduplicates it
        self.assertEqual(
            detect_wrinkle_zones(
                ridged_u8,
                hide_mask=hide_mask,
                existing_annotations=[hole_ann, zone],
            ),
            [],
        )


if __name__ == "__main__":
    unittest.main()
