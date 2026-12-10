"""Fine-tune RFDETRSegMedium on tiled 8-class leather defect COCO datasets.

Designed for the 14.2 GB Intel Arc XPU / 15 GiB system RAM workstation budget
using pretrained COCO weights (``rf-detr-seg-medium.pt`` — never the MVTec
5-class ``checkpoint_best_total.pth``).  Supports a self-contained PyTorch
XPU/CUDA/CPU training loop (when optional ``pytorch_lightning`` / ``pycocotools``
extras are not installed) as well as optional delegation to ``rfdetr``'s PTL
trainer when installed on CUDA/CPU.
"""

from __future__ import annotations

import argparse
from collections import Counter
from contextlib import nullcontext
from copy import deepcopy
from dataclasses import asdict, dataclass
import gc
import json
import math
from pathlib import Path
import random
import sys
import time
from typing import Any
import warnings

import cv2
import numpy as np
from PIL import Image, ImageOps
import torch
from torch import Tensor, nn
from torch.utils.data import DataLoader, Dataset
from torchvision import tv_tensors
from torchvision.transforms import v2

from experiments.core.device import (
    clear_device_cache,
    get_memory_stats_mb,
    preferred_dtype,
    reset_peak_memory_stats,
    select_device,
)
from experiments.training import FACTORY_CLASSES

DEFAULT_PRETRAIN_WEIGHTS = "rf-detr-seg-medium.pt"
RFDETR_SEG_MEDIUM_PATCH_SIZE = 12
RFDETR_SEG_MEDIUM_NUM_WINDOWS = 2
RFDETR_SEG_MEDIUM_BLOCK_SIZE = RFDETR_SEG_MEDIUM_PATCH_SIZE * RFDETR_SEG_MEDIUM_NUM_WINDOWS  # 24

# Reference Albumentations config matching our torchvision v2 domain augmentations
# (used when delegating to rfdetr's optional PTL+Albumentations backend).
LEATHER_AUG_CONFIG: dict[str, dict[str, Any]] = {
    "HorizontalFlip": {"p": 0.5},
    "VerticalFlip": {"p": 0.5},
    "Affine": {
        "scale": (0.85, 1.15),
        "translate_percent": (-0.05, 0.05),
        "rotate": (-15, 15),
        "p": 0.7,
    },
    "ColorJitter": {
        "brightness": 0.25,
        "contrast": 0.25,
        "saturation": 0.20,
        "hue": 0.05,
        "p": 0.8,
    },
    "RandomBrightnessContrast": {
        "brightness_limit": 0.20,
        "contrast_limit": 0.20,
        "p": 0.5,
    },
}


@dataclass(frozen=True)
class TrainCLIArgs:
    """Validated training hyperparameters resolved from CLI flags."""

    dataset_dir: Path
    output_dir: Path
    requested_resolution: int
    effective_resolution: int
    epochs: int
    batch_size: int
    grad_accum: int
    lr: float
    lr_encoder: float
    weight_decay: float
    warmup_epochs: float
    patience: int
    min_delta: float
    num_workers: int
    seed: int
    device: str | None
    pretrain_weights: str
    gradient_checkpointing: bool
    use_ema: bool
    ema_decay: float
    ema_tau: int
    amp: bool
    backend: str
    dry_run: bool


def resolve_effective_resolution(
    requested_resolution: int,
    block_size: int = RFDETR_SEG_MEDIUM_BLOCK_SIZE,
) -> int:
    """Validate and align ``resolution`` to a multiple of ``patch_size * num_windows``.

    ``RFDETRSegMedium`` uses ``patch_size=12`` and ``num_windows=2``, so its
    windowed DINOv2 backbone requires ``H`` and ``W`` to be divisible by ``24``.
    Requests such as ``560`` are rounded upward to the nearest valid multiple
    (``576`` = ``24 * 24`` = ``9 * 64``), while ``672`` (``24 * 28``) passes
    through unchanged.
    """
    if requested_resolution <= 0:
        raise ValueError(f"--resolution must be a positive integer, got {requested_resolution}")
    if requested_resolution % block_size == 0:
        return int(requested_resolution)
    aligned = int(math.ceil(requested_resolution / block_size) * block_size)
    warnings.warn(
        f"RFDETRSegMedium requires resolution divisible by patch_size*num_windows={block_size}; "
        f"aligning requested resolution {requested_resolution} -> {aligned}.",
        UserWarning,
        stacklevel=2,
    )
    return aligned


def _validate_pretrain_weights_choice(pretrain_weights: str) -> str:
    """Reject accidental use of MVTec 5-class ``checkpoint_best_total.pth``."""
    stripped = pretrain_weights.strip()
    if not stripped:
        raise ValueError("--pretrain-weights must not be empty.")
    name = Path(stripped).name.lower()
    if name == "checkpoint_best_total.pth":
        raise ValueError(
            "Refusing to initialize from MVTec 5-class 'checkpoint_best_total.pth'. "
            "Use pretrained COCO weights ('rf-detr-seg-medium.pt') for 8-class factory training."
        )
    return stripped


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if hasattr(torch, "xpu") and torch.xpu.is_available():
        try:
            torch.xpu.manual_seed_all(seed)
        except Exception:
            pass


def _decode_rle_to_mask(seg: dict[str, Any], height: int, width: int) -> np.ndarray:
    """Decode an uncompressed COCO RLE segmentation without pycocotools."""
    counts = seg.get("counts")
    if isinstance(counts, list):
        flat = np.zeros(height * width, dtype=np.uint8)
        idx = 0
        val = 0
        for run in counts:
            run_int = int(run)
            if val == 1 and run_int > 0:
                flat[idx : idx + run_int] = 1
            idx += run_int
            val = 1 - val
        return flat.reshape((width, height)).T.astype(np.uint8)
    raise ValueError(
        "Compressed RLE string segmentation requires pycocotools; polygon segmentations are expected."
    )


def _rasterize_segmentation(
    seg: Any,
    bbox_xywh: list[float] | tuple[float, ...] | None,
    height: int,
    width: int,
) -> np.ndarray:
    """Rasterize a COCO polygon (or uncompressed RLE / bbox fallback) to a uint8 mask."""
    mask = np.zeros((height, width), dtype=np.uint8)
    if isinstance(seg, list) and seg:
        for poly in seg:
            if not isinstance(poly, (list, tuple)) or len(poly) < 6:
                continue
            pts = np.asarray(poly, dtype=np.float32).reshape(-1, 2)
            pts[:, 0] = np.clip(pts[:, 0], 0.0, max(0.0, float(width - 1)))
            pts[:, 1] = np.clip(pts[:, 1], 0.0, max(0.0, float(height - 1)))
            cv2.fillPoly(mask, [np.round(pts).astype(np.int32)], 1)
        if np.any(mask):
            return mask
    elif isinstance(seg, dict) and "counts" in seg:
        return _decode_rle_to_mask(seg, height, width)

    if bbox_xywh is not None and len(bbox_xywh) == 4:
        x, y, w, h = [float(v) for v in bbox_xywh]
        x1 = max(0, int(math.floor(x)))
        y1 = max(0, int(math.floor(y)))
        x2 = min(width, int(math.ceil(x + w)))
        y2 = min(height, int(math.ceil(y + h)))
        if x2 > x1 and y2 > y1:
            mask[y1:y2, x1:x2] = 1
    return mask


def _masks_to_xyxy_boxes(masks: Tensor) -> Tensor:
    """Compute tight ``[x1, y1, x2, y2]`` boxes from boolean/uint8 ``(N, H, W)`` masks."""
    n = int(masks.shape[0])
    if n == 0:
        return torch.zeros((0, 4), dtype=torch.float32)
    boxes = torch.zeros((n, 4), dtype=torch.float32)
    for idx in range(n):
        ys, xs = torch.nonzero(masks[idx] > 0, as_tuple=True)
        if xs.numel() == 0:
            continue
        boxes[idx, 0] = float(xs.min().item())
        boxes[idx, 1] = float(ys.min().item())
        boxes[idx, 2] = float(xs.max().item() + 1)
        boxes[idx, 3] = float(ys.max().item() + 1)
    return boxes


def _build_cat_id_to_label(categories: list[dict[str, Any]]) -> dict[int, int]:
    """Map COCO category IDs deterministically to 0-based indices of ``FACTORY_CLASSES``."""
    name_to_idx = {name.lower(): idx for idx, name in enumerate(FACTORY_CLASSES)}
    mapping: dict[int, int] = {}
    for cat in categories:
        cid = int(cat["id"])
        cname = str(cat.get("name", "")).strip().lower()
        if cname in name_to_idx:
            mapping[cid] = name_to_idx[cname]
        elif 1 <= cid <= len(FACTORY_CLASSES):
            mapping[cid] = cid - 1
        elif 0 <= cid < len(FACTORY_CLASSES):
            mapping[cid] = cid
        else:
            raise ValueError(
                f"Unknown COCO category {cat!r}; expected one of {list(FACTORY_CLASSES)}."
            )
    return mapping


class LeatherCocoSegDataset(Dataset[tuple[Tensor, dict[str, Tensor]]]):
    """COCO instance-segmentation dataset without requiring ``pycocotools``.

    Reads ``<dataset_dir>/<split>/_annotations.coco.json`` (supporting negative
    tiles with zero annotations), rasterizes polygon masks, applies synchronized
    geometric + photometric augmentations, and emits normalized ``cxcywh``
    targets compatible with ``LWDETR`` and ``SetCriterion``.
    """

    def __init__(
        self,
        dataset_dir: str | Path,
        split: str,
        resolution: int,
        is_train: bool,
    ) -> None:
        self.root = Path(dataset_dir)
        self.split = split
        self.split_dir = self.root / split
        self.ann_path = self.split_dir / "_annotations.coco.json"
        if not self.ann_path.is_file():
            raise FileNotFoundError(
                f"COCO annotation file not found: {self.ann_path}"
            )

        with open(self.ann_path, encoding="utf-8") as fh:
            coco = json.load(fh)

        self.images: list[dict[str, Any]] = sorted(
            coco.get("images", []),
            key=lambda img: int(img["id"]),
        )
        if not self.images:
            raise ValueError(f"COCO split {self.ann_path} contains zero images.")

        self.cat_id_to_label = _build_cat_id_to_label(coco.get("categories", []))
        anns_by_image: dict[int, list[dict[str, Any]]] = {
            int(img["id"]): [] for img in self.images
        }
        for ann in coco.get("annotations", []):
            if int(ann.get("iscrowd", 0)) != 0:
                continue
            img_id = int(ann["image_id"])
            if img_id in anns_by_image:
                anns_by_image[img_id].append(ann)
        self.anns_by_image = anns_by_image

        self.resolution = int(resolution)
        self.is_train = bool(is_train)

        if self.is_train:
            self.geom_transform = v2.Compose(
                [
                    v2.RandomHorizontalFlip(p=0.5),
                    v2.RandomVerticalFlip(p=0.5),
                    v2.RandomApply(
                        [
                            v2.RandomAffine(
                                degrees=15.0,
                                translate=(0.05, 0.05),
                                scale=(0.85, 1.15),
                                fill=0,
                            )
                        ],
                        p=0.7,
                    ),
                    v2.Resize((self.resolution, self.resolution), antialias=True),
                ]
            )
            self.color_transform = v2.RandomApply(
                [
                    v2.ColorJitter(
                        brightness=0.25,
                        contrast=0.25,
                        saturation=0.20,
                        hue=0.05,
                    )
                ],
                p=0.8,
            )
        else:
            self.geom_transform = v2.Resize((self.resolution, self.resolution), antialias=True)
            self.color_transform = None

        from rfdetr.datasets.transforms import Normalize

        self.normalize = Normalize()

    def stats(self) -> dict[str, Any]:
        """Return image, positive/negative tile, and per-class instance counts."""
        class_counts: Counter[str] = Counter()
        positive_images = 0
        for img in self.images:
            anns = self.anns_by_image[int(img["id"])]
            if anns:
                positive_images += 1
            for ann in anns:
                label = self.cat_id_to_label[int(ann["category_id"])]
                class_counts[FACTORY_CLASSES[label]] += 1
        return {
            "split": self.split,
            "num_images": len(self.images),
            "positive_images": positive_images,
            "negative_images": len(self.images) - positive_images,
            "num_annotations": sum(class_counts.values()),
            "per_class": {cls: class_counts.get(cls, 0) for cls in FACTORY_CLASSES},
        }

    def first_positive_index(self) -> int:
        """Return the index of the first image with >= 1 annotation (else 0)."""
        for idx, img in enumerate(self.images):
            if self.anns_by_image[int(img["id"])]:
                return idx
        return 0

    def _resolve_image_path(self, file_name: str) -> Path:
        candidates = [
            self.split_dir / file_name,
            self.root / file_name,
            self.split_dir / Path(file_name).name,
        ]
        for cand in candidates:
            if cand.is_file():
                return cand
        raise FileNotFoundError(
            f"Image {file_name!r} referenced by {self.ann_path} not found in {self.split_dir}"
        )

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, idx: int) -> tuple[Tensor, dict[str, Tensor]]:
        img_meta = self.images[idx]
        image_id = int(img_meta["id"])
        img_path = self._resolve_image_path(str(img_meta["file_name"]))

        with Image.open(img_path) as pil_img:
            pil_img = ImageOps.exif_transpose(pil_img)
            if pil_img.mode != "RGB":
                pil_img = pil_img.convert("RGB")
            orig_w, orig_h = pil_img.size
            img_arr = np.array(pil_img, dtype=np.uint8, copy=True)

        img_tensor = tv_tensors.Image(torch.from_numpy(img_arr).permute(2, 0, 1))

        anns = self.anns_by_image[image_id]
        raw_masks: list[np.ndarray] = []
        raw_labels: list[int] = []
        for ann in anns:
            mask = _rasterize_segmentation(
                ann.get("segmentation"),
                ann.get("bbox"),
                orig_h,
                orig_w,
            )
            if int(np.count_nonzero(mask)) < 4:
                continue
            raw_masks.append(mask)
            raw_labels.append(self.cat_id_to_label[int(ann["category_id"])])

        if raw_masks:
            mask_tensor = tv_tensors.Mask(
                torch.from_numpy(np.stack(raw_masks, axis=0)).to(torch.uint8)
            )
            labels_tensor = torch.tensor(raw_labels, dtype=torch.int64)
            boxes_tensor = tv_tensors.BoundingBoxes(
                _masks_to_xyxy_boxes(mask_tensor),
                format="XYXY",
                canvas_size=(orig_h, orig_w),
            )
        else:
            mask_tensor = tv_tensors.Mask(torch.zeros((0, orig_h, orig_w), dtype=torch.uint8))
            labels_tensor = torch.zeros((0,), dtype=torch.int64)
            boxes_tensor = tv_tensors.BoundingBoxes(
                torch.zeros((0, 4), dtype=torch.float32),
                format="XYXY",
                canvas_size=(orig_h, orig_w),
            )

        geom_target = {"boxes": boxes_tensor, "masks": mask_tensor, "labels": labels_tensor}
        aug_img, aug_tgt = self.geom_transform(img_tensor, geom_target)

        if self.color_transform is not None:
            aug_img = self.color_transform(aug_img)

        aug_masks = aug_tgt["masks"].as_subclass(torch.Tensor)
        aug_labels = aug_tgt["labels"]

        # Recompute tight boxes directly from transformed masks so rotated/cropped
        # instances stay geometrically consistent and empty fragments are dropped.
        if aug_masks.shape[0] > 0:
            recomputed_boxes = _masks_to_xyxy_boxes(aug_masks)
            widths = recomputed_boxes[:, 2] - recomputed_boxes[:, 0]
            heights = recomputed_boxes[:, 3] - recomputed_boxes[:, 1]
            mask_pixels = (aug_masks > 0).flatten(1).sum(dim=1)
            keep = (widths >= 2.0) & (heights >= 2.0) & (mask_pixels >= 4)
            aug_masks = aug_masks[keep] > 0
            aug_boxes = recomputed_boxes[keep]
            aug_labels = aug_labels[keep]
        else:
            aug_masks = aug_masks > 0
            aug_boxes = torch.zeros((0, 4), dtype=torch.float32)

        float_img = aug_img.as_subclass(torch.Tensor).to(torch.float32) / 255.0
        h_out, w_out = int(float_img.shape[-2]), int(float_img.shape[-1])
        areas = (
            (aug_boxes[:, 2] - aug_boxes[:, 0]) * (aug_boxes[:, 3] - aug_boxes[:, 1])
            if aug_boxes.shape[0] > 0
            else torch.zeros((0,), dtype=torch.float32)
        )

        target: dict[str, Tensor] = {
            "boxes": aug_boxes,
            "labels": aug_labels,
            "masks": aug_masks.to(torch.bool),
            "image_id": torch.tensor([image_id], dtype=torch.int64),
            "area": areas,
            "iscrowd": torch.zeros((aug_boxes.shape[0],), dtype=torch.int64),
            "orig_size": torch.tensor([h_out, w_out], dtype=torch.int64),
            "size": torch.tensor([h_out, w_out], dtype=torch.int64),
        }
        norm_img, norm_target = self.normalize(float_img, target)
        assert norm_target is not None
        return norm_img, norm_target


def _collate_batch(
    batch: list[tuple[Tensor, dict[str, Tensor]]],
) -> tuple[Any, list[dict[str, Tensor]]]:
    from rfdetr.utilities.tensors import nested_tensor_from_tensor_list

    images = [item[0] for item in batch]
    targets = [item[1] for item in batch]
    samples = nested_tensor_from_tensor_list(images, block_size=RFDETR_SEG_MEDIUM_BLOCK_SIZE)
    return samples, targets


def _check_pretrain_weights_availability(pretrain_weights: str) -> Path:
    """Resolve pretrained weights path in cache and report clearly before downloading."""
    from rfdetr.assets.model_weights import ModelWeights, get_model_cache_dir

    candidate = Path(pretrain_weights).expanduser()
    if candidate.parent != Path("."):
        resolved = candidate.resolve()
        if resolved.is_file():
            print(f"[weights] Using local pretrained checkpoint: {resolved}")
        else:
            print(f"[weights] Local checkpoint path does not exist yet: {resolved}")
        return resolved

    cache_dir = Path(get_model_cache_dir())
    cached = cache_dir / pretrain_weights
    if cached.is_file():
        size_mb = cached.stat().st_size / (1024.0 * 1024.0)
        print(f"[weights] Found cached COCO weights: {cached} ({size_mb:.1f} MiB)")
    else:
        asset = ModelWeights.from_filename(pretrain_weights)
        url = asset.url if asset is not None else "unknown URL"
        print(
            f"[weights] Pretrained COCO weights not cached at {cached}; "
            f"will attempt download from {url}"
        )
    return cached


def instantiate_rfdetr_seg_medium(
    *,
    effective_resolution: int,
    pretrain_weights: str,
    device: torch.device,
    gradient_checkpointing: bool = False,
) -> Any:
    """Instantiate ``RFDETRSegMedium`` for the 8 factory classes from COCO weights."""
    from rfdetr import RFDETRSegMedium

    _validate_pretrain_weights_choice(pretrain_weights)
    _check_pretrain_weights_availability(pretrain_weights)

    try:
        model = RFDETRSegMedium(
            num_classes=len(FACTORY_CLASSES),
            resolution=effective_resolution,
            pretrain_weights=pretrain_weights,
            gradient_checkpointing=gradient_checkpointing,
            device=str(device),
        )
    except Exception as exc:
        raise RuntimeError(
            f"Failed to initialize RFDETRSegMedium with pretrain_weights={pretrain_weights!r}. "
            "If running offline or behind a restricted network, download "
            "'https://storage.googleapis.com/rfdetr/rf-detr-seg-m-ft.pth' into "
            "'~/.roboflow/models/rf-detr-seg-medium.pt' (or set RF_HOME / --pretrain-weights). "
            f"Original error: {exc}"
        ) from exc

    model.model.class_names = list(FACTORY_CLASSES)
    return model


def _build_param_groups(ns: Any, nn_model: nn.Module) -> list[dict[str, Any]]:
    """Build layer-wise LR / weight-decay parameter groups without importing PTL."""
    backbone = nn_model.backbone[0]
    backbone_named_pairs = backbone.get_named_param_lr_pairs(ns, prefix="backbone.0")

    decoder_key = "transformer.decoder"
    raw_groups: list[dict[str, Any]] = []

    for name, param in nn_model.named_parameters():
        if not param.requires_grad:
            continue
        if name in backbone_named_pairs:
            raw_groups.append(backbone_named_pairs[name])
        elif decoder_key in name:
            raw_groups.append(
                {
                    "params": param,
                    "lr": float(ns.lr) * float(ns.lr_component_decay),
                    "weight_decay": float(ns.weight_decay),
                }
            )
        else:
            raw_groups.append(
                {
                    "params": param,
                    "lr": float(ns.lr),
                    "weight_decay": float(ns.weight_decay),
                }
            )

    buckets: dict[tuple[tuple[str, str], ...], list[dict[str, Any]]] = {}
    for group in raw_groups:
        key = tuple(sorted((k, repr(v)) for k, v in group.items() if k != "params"))
        buckets.setdefault(key, []).append(group)

    merged: list[dict[str, Any]] = []
    for bucket in buckets.values():
        meta = {k: v for k, v in bucket[0].items() if k != "params"}
        meta["params"] = [g["params"] for g in bucket]
        merged.append(meta)
    return merged


class _CpuModelEma:
    """Memory-frugal EMA weight tracker stored on CPU to preserve XPU/VRAM headroom."""

    def __init__(self, model: nn.Module, decay: float = 0.993, tau: int = 100) -> None:
        self.decay = float(decay)
        self.tau = int(tau)
        self.updates = 1
        self.shadow: dict[str, Tensor] = {
            k: v.detach().cpu().clone() for k, v in model.state_dict().items()
        }

    def update(self, model: nn.Module) -> None:
        d = self.decay if self.tau <= 0 else self.decay * (1.0 - math.exp(-self.updates / self.tau))
        with torch.no_grad():
            for k, model_v in model.state_dict().items():
                ema_v = self.shadow[k]
                src = model_v.detach().cpu()
                if ema_v.is_floating_point():
                    ema_v.mul_(d).add_(src, alpha=1.0 - d)
                else:
                    ema_v.copy_(src)
        self.updates += 1


def _resolve_amp_context(device: torch.device, enabled: bool) -> tuple[Any, torch.dtype | None]:
    """Return an autocast context manager appropriate for ``device``."""
    if not enabled or device.type == "cpu":
        return nullcontext(), None
    dtype = preferred_dtype(device)
    if dtype not in (torch.float16, torch.bfloat16):
        return nullcontext(), None
    return torch.amp.autocast(device_type=device.type, dtype=dtype), dtype


def _move_targets_to_device(
    targets: list[dict[str, Tensor]],
    device: torch.device,
) -> list[dict[str, Tensor]]:
    return [
        {k: v.to(device) if torch.is_tensor(v) else v for k, v in tgt.items()}
        for tgt in targets
    ]


def _save_checkpoint(
    path: Path,
    *,
    model_state: dict[str, Tensor],
    train_config: Any,
    model_config: Any,
    epoch: int,
    metrics: dict[str, float],
    best_source: str | None = None,
) -> None:
    """Save an ``RFDETRSegMedium.from_checkpoint``-compatible stripped ``.pth`` file."""
    cpu_state = {k: v.detach().cpu() for k, v in model_state.items()}
    args_dict = train_config.model_dump()
    args_dict["class_names"] = list(FACTORY_CLASSES)
    payload: dict[str, Any] = {
        "model": cpu_state,
        "args": args_dict,
        "model_name": "RFDETRSegMedium",
        "model_config": model_config.model_dump(),
        "class_names": list(FACTORY_CLASSES),
        "epoch": int(epoch),
        "metrics": dict(metrics),
    }
    if best_source is not None:
        payload["best_total_source"] = best_source
    tmp_path = path.with_suffix(".pth.tmp")
    torch.save(payload, tmp_path)
    tmp_path.replace(path)


def _compute_box_iou_matrix(boxes_a: Tensor, boxes_b: Tensor) -> Tensor:
    """Compute pairwise IoU between two ``[N, 4]`` and ``[M, 4]`` XYXY tensors."""
    if boxes_a.numel() == 0 or boxes_b.numel() == 0:
        return torch.zeros((boxes_a.shape[0], boxes_b.shape[0]), dtype=torch.float32)
    lt = torch.maximum(boxes_a[:, None, :2], boxes_b[None, :, :2])
    rb = torch.minimum(boxes_a[:, None, 2:], boxes_b[None, :, 2:])
    wh = (rb - lt).clamp(min=0.0)
    inter = wh[:, :, 0] * wh[:, :, 1]
    area_a = (boxes_a[:, 2] - boxes_a[:, 0]).clamp(min=0.0) * (boxes_a[:, 3] - boxes_a[:, 1]).clamp(min=0.0)
    area_b = (boxes_b[:, 2] - boxes_b[:, 0]).clamp(min=0.0) * (boxes_b[:, 3] - boxes_b[:, 1]).clamp(min=0.0)
    union = area_a[:, None] + area_b[None, :] - inter
    return inter / union.clamp(min=1e-6)


def _compute_ap50_proxy(
    preds_per_class: dict[int, list[tuple[float, bool]]],
    gt_count_per_class: Counter[int],
) -> float:
    """Compute pure-PyTorch VOC/COCO-style AP@0.50 across annotated classes."""
    aps: list[float] = []
    for cls_id, n_gt in gt_count_per_class.items():
        if n_gt <= 0:
            continue
        items = sorted(preds_per_class.get(cls_id, []), key=lambda x: x[0], reverse=True)
        if not items:
            aps.append(0.0)
            continue
        tps = np.asarray([1.0 if hit else 0.0 for _, hit in items], dtype=np.float64)
        fps = 1.0 - tps
        tp_cum = np.cumsum(tps)
        fp_cum = np.cumsum(fps)
        recalls = tp_cum / float(n_gt)
        precisions = tp_cum / np.maximum(tp_cum + fp_cum, 1e-9)
        mrec = np.concatenate(([0.0], recalls, [1.0]))
        mpre = np.concatenate(([1.0], precisions, [0.0]))
        for i in range(len(mpre) - 2, -1, -1):
            mpre[i] = max(mpre[i], mpre[i + 1])
        idx = np.where(mrec[1:] != mrec[:-1])[0]
        ap = float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))
        aps.append(ap)
    return float(np.mean(aps)) if aps else 0.0


@torch.no_grad()
def evaluate_validation(
    nn_model: nn.Module,
    criterion: nn.Module,
    postprocess: Any,
    val_loader: DataLoader[Any],
    device: torch.device,
    use_amp: bool,
) -> dict[str, float]:
    """Compute validation loss and AP@0.50 proxy without requiring pycocotools."""
    from rfdetr.utilities.box_ops import box_cxcywh_to_xyxy

    was_training = nn_model.training
    nn_model.eval()
    criterion.eval()

    total_loss = 0.0
    n_batches = 0
    preds_per_class: dict[int, list[tuple[float, bool]]] = {}
    gt_count_per_class: Counter[int] = Counter()

    amp_ctx, _ = _resolve_amp_context(device, use_amp)
    for samples, targets in val_loader:
        samples_dev = samples.to(device)
        targets_dev = _move_targets_to_device(targets, device)
        with amp_ctx:
            outputs = nn_model(samples_dev)
            loss_dict = criterion(outputs, targets_dev)
            weight_dict = criterion.weight_dict
            loss = sum(loss_dict[k] * weight_dict[k] for k in loss_dict if k in weight_dict)
        total_loss += float(loss.detach().item())
        n_batches += 1

        orig_sizes = torch.stack([t["orig_size"] for t in targets_dev])
        results = postprocess(outputs, orig_sizes)
        for res, tgt in zip(results, targets):
            gt_labels = tgt["labels"].cpu().tolist()
            h_img, w_img = int(tgt["orig_size"][0].item()), int(tgt["orig_size"][1].item())
            scale = torch.tensor([w_img, h_img, w_img, h_img], dtype=torch.float32)
            gt_boxes = (
                box_cxcywh_to_xyxy(tgt["boxes"].cpu()) * scale
                if tgt["boxes"].numel() > 0
                else torch.zeros((0, 4), dtype=torch.float32)
            )
            for lbl in gt_labels:
                gt_count_per_class[int(lbl)] += 1

            pred_scores = res["scores"].detach().cpu()
            pred_labels = res["labels"].detach().cpu()
            pred_boxes = res["boxes"].detach().cpu()
            keep = pred_scores >= 0.05
            pred_scores = pred_scores[keep]
            pred_labels = pred_labels[keep]
            pred_boxes = pred_boxes[keep]

            matched_gt: set[int] = set()
            order = torch.argsort(pred_scores, descending=True)
            ious = _compute_box_iou_matrix(pred_boxes, gt_boxes) if gt_boxes.numel() > 0 else None
            for p_idx in order.tolist():
                cls_id = int(pred_labels[p_idx].item())
                score = float(pred_scores[p_idx].item())
                hit = False
                if ious is not None:
                    best_iou = 0.0
                    best_gt = -1
                    for g_idx, g_cls in enumerate(gt_labels):
                        if g_cls != cls_id or g_idx in matched_gt:
                            continue
                        val_iou = float(ious[p_idx, g_idx].item())
                        if val_iou >= 0.50 and val_iou > best_iou:
                            best_iou = val_iou
                            best_gt = g_idx
                    if best_gt >= 0:
                        matched_gt.add(best_gt)
                        hit = True
                preds_per_class.setdefault(cls_id, []).append((score, hit))

    if was_training:
        nn_model.train()

    return {
        "val_loss": total_loss / max(1, n_batches),
        "val_map50": _compute_ap50_proxy(preds_per_class, gt_count_per_class),
    }


def _build_train_config(cli: TrainCLIArgs) -> Any:
    from rfdetr.config import SegmentationTrainConfig

    return SegmentationTrainConfig(
        dataset_dir=str(cli.dataset_dir),
        output_dir=str(cli.output_dir),
        batch_size=cli.batch_size,
        grad_accum_steps=cli.grad_accum,
        epochs=cli.epochs,
        lr=cli.lr,
        lr_encoder=cli.lr_encoder,
        weight_decay=cli.weight_decay,
        warmup_epochs=cli.warmup_epochs,
        early_stopping=cli.patience > 0,
        early_stopping_patience=max(1, cli.patience),
        early_stopping_min_delta=cli.min_delta,
        use_ema=cli.use_ema,
        ema_decay=cli.ema_decay,
        ema_tau=cli.ema_tau,
        num_workers=cli.num_workers,
        seed=cli.seed,
        class_names=list(FACTORY_CLASSES),
        aug_config=LEATHER_AUG_CONFIG,
    )


def run_dry_run(cli: TrainCLIArgs, device: torch.device) -> int:
    """Validate datasets, instantiate COCO-pretrained RFDETRSegMedium, and run 1 train step."""
    from rfdetr._namespace import _namespace_from_configs
    from rfdetr.models.lwdetr import build_criterion_from_config

    print(
        f"[dry-run] Device={device} | requested_res={cli.requested_resolution} "
        f"-> effective_res={cli.effective_resolution} | classes={len(FACTORY_CLASSES)}"
    )
    train_ds = LeatherCocoSegDataset(
        cli.dataset_dir, "train", cli.effective_resolution, is_train=True
    )
    valid_ds = LeatherCocoSegDataset(
        cli.dataset_dir, "valid", cli.effective_resolution, is_train=False
    )
    print(f"[dry-run] Train dataset stats: {json.dumps(train_ds.stats())}")
    print(f"[dry-run] Valid dataset stats: {json.dumps(valid_ds.stats())}")

    reset_peak_memory_stats(device)
    detector = instantiate_rfdetr_seg_medium(
        effective_resolution=cli.effective_resolution,
        pretrain_weights=cli.pretrain_weights,
        device=device,
        gradient_checkpointing=cli.gradient_checkpointing,
    )
    train_cfg = _build_train_config(cli)
    criterion, _ = build_criterion_from_config(detector.model_config, train_cfg)

    nn_model = detector.model.model
    assert nn_model is not None
    nn_model = nn_model.to(device)
    criterion = criterion.to(device)
    nn_model.train()
    criterion.train()

    ns = _namespace_from_configs(detector.model_config, train_cfg)
    optimizer = torch.optim.AdamW(
        _build_param_groups(ns, nn_model),
        lr=cli.lr,
        weight_decay=cli.weight_decay,
    )

    sample_count = min(max(1, cli.batch_size), len(train_ds))
    first_idx = train_ds.first_positive_index()
    indices = [first_idx] + [
        i for i in range(len(train_ds)) if i != first_idx
    ][: sample_count - 1]
    batch = [train_ds[i] for i in indices]
    samples, targets = _collate_batch(batch)
    samples_dev = samples.to(device)
    targets_dev = _move_targets_to_device(targets, device)

    optimizer.zero_grad(set_to_none=True)
    amp_ctx, amp_dtype = _resolve_amp_context(device, cli.amp)
    with amp_ctx:
        outputs = nn_model(samples_dev, targets_dev)
        loss_dict = criterion(outputs, targets_dev)
        weight_dict = criterion.weight_dict
        loss = sum(loss_dict[k] * weight_dict[k] for k in loss_dict if k in weight_dict)

    if not torch.isfinite(loss):
        raise RuntimeError(f"[dry-run] Non-finite loss produced: {loss}")

    loss.backward()
    grad_norms = [
        p.grad.detach().abs().max().item()
        for p in nn_model.parameters()
        if p.grad is not None
    ]
    if not grad_norms:
        raise RuntimeError("[dry-run] Backward produced zero parameter gradients.")

    optimizer.step()
    optimizer.zero_grad(set_to_none=True)

    def _scalar(key: str) -> float:
        val = loss_dict.get(key)
        return float(val.detach().item()) if torch.is_tensor(val) else 0.0

    loss_val = float(loss.detach().item())
    mem = get_memory_stats_mb(device)
    print(
        f"[dry-run] 1-step forward+backward OK | batch={len(batch)} | "
        f"amp={amp_dtype or 'fp32'} | loss={loss_val:.4f} | "
        f"loss_ce={_scalar('loss_ce'):.4f} | "
        f"loss_bbox={_scalar('loss_bbox'):.4f} | "
        f"loss_mask_ce={_scalar('loss_mask_ce'):.4f} | "
        f"loss_mask_dice={_scalar('loss_mask_dice'):.4f}"
    )
    print(
        f"[dry-run] Memory: rss={mem['process_rss_mb']:.1f} MiB | "
        f"device_alloc={mem['device_allocated_mb']:.1f} MiB | "
        f"device_peak={mem['device_max_allocated_mb']:.1f} MiB"
    )

    del outputs, loss_dict, loss, samples_dev, targets_dev, optimizer, criterion, detector, nn_model
    clear_device_cache(device)
    return 0


def _try_ptl_training(cli: TrainCLIArgs, device: torch.device) -> int:
    """Delegate to ``rfdetr``'s built-in PyTorch Lightning trainer if requested & available."""
    if device.type == "xpu":
        raise RuntimeError(
            "rfdetr's PyTorch Lightning backend does not support Intel Arc XPU; "
            "use --backend native (or auto)."
        )
    detector = instantiate_rfdetr_seg_medium(
        effective_resolution=cli.effective_resolution,
        pretrain_weights=cli.pretrain_weights,
        device=device,
        gradient_checkpointing=cli.gradient_checkpointing,
    )
    detector.train(
        dataset_dir=str(cli.dataset_dir),
        output_dir=str(cli.output_dir),
        resolution=cli.effective_resolution,
        epochs=cli.epochs,
        batch_size=cli.batch_size,
        grad_accum_steps=cli.grad_accum,
        lr=cli.lr,
        lr_encoder=cli.lr_encoder,
        weight_decay=cli.weight_decay,
        early_stopping=cli.patience > 0,
        early_stopping_patience=max(1, cli.patience),
        early_stopping_min_delta=cli.min_delta,
        use_ema=cli.use_ema,
        ema_decay=cli.ema_decay,
        ema_tau=cli.ema_tau,
        num_workers=cli.num_workers,
        seed=cli.seed,
        device=str(device),
        class_names=list(FACTORY_CLASSES),
        aug_config=LEATHER_AUG_CONFIG,
    )
    return 0


def run_native_training(cli: TrainCLIArgs, device: torch.device) -> int:
    """Run memory-bounded native PyTorch fine-tuning on XPU, CUDA, or CPU."""
    from rfdetr._namespace import _namespace_from_configs
    from rfdetr.models.lwdetr import build_criterion_from_config

    cli.output_dir.mkdir(parents=True, exist_ok=True)
    _seed_everything(cli.seed)

    train_ds = LeatherCocoSegDataset(
        cli.dataset_dir, "train", cli.effective_resolution, is_train=True
    )
    valid_ds = LeatherCocoSegDataset(
        cli.dataset_dir, "valid", cli.effective_resolution, is_train=False
    )
    train_stats = train_ds.stats()
    valid_stats = valid_ds.stats()
    print(f"[train] Train split: {json.dumps(train_stats)}")
    print(f"[train] Valid split: {json.dumps(valid_stats)}")

    train_loader = DataLoader(
        train_ds,
        batch_size=cli.batch_size,
        shuffle=True,
        num_workers=cli.num_workers,
        pin_memory=False,
        collate_fn=_collate_batch,
        drop_last=False,
    )
    valid_loader = DataLoader(
        valid_ds,
        batch_size=max(1, min(cli.batch_size, 2)),
        shuffle=False,
        num_workers=cli.num_workers,
        pin_memory=False,
        collate_fn=_collate_batch,
        drop_last=False,
    )

    detector = instantiate_rfdetr_seg_medium(
        effective_resolution=cli.effective_resolution,
        pretrain_weights=cli.pretrain_weights,
        device=device,
        gradient_checkpointing=cli.gradient_checkpointing,
    )
    train_cfg = _build_train_config(cli)
    criterion, postprocess = build_criterion_from_config(detector.model_config, train_cfg)

    nn_model = detector.model.model
    assert nn_model is not None
    nn_model = nn_model.to(device)
    criterion = criterion.to(device)

    ns = _namespace_from_configs(detector.model_config, train_cfg)
    optimizer = torch.optim.AdamW(
        _build_param_groups(ns, nn_model),
        lr=cli.lr,
        weight_decay=cli.weight_decay,
    )
    steps_per_epoch = max(1, math.ceil(len(train_loader) / max(1, cli.grad_accum)))
    total_steps = max(1, cli.epochs * steps_per_epoch)
    warmup_steps = int(round(cli.warmup_epochs * steps_per_epoch))

    def _lr_lambda(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return max(0.05, 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress))))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)
    ema = _CpuModelEma(nn_model, decay=cli.ema_decay, tau=cli.ema_tau) if cli.use_ema else None

    amp_ctx, amp_dtype = _resolve_amp_context(device, cli.amp)
    use_scaler = amp_dtype == torch.float16 and device.type in ("cuda", "xpu")
    scaler: Any = None
    if use_scaler:
        try:
            scaler = torch.amp.GradScaler(device.type, enabled=True)
        except Exception:
            scaler = None

    config_snapshot = {
        "cli": {k: str(v) if isinstance(v, Path) else v for k, v in asdict(cli).items()},
        "class_names": list(FACTORY_CLASSES),
        "train_stats": train_stats,
        "valid_stats": valid_stats,
        "amp_dtype": str(amp_dtype) if amp_dtype is not None else "float32",
    }
    (cli.output_dir / "training_config.json").write_text(
        json.dumps(config_snapshot, indent=2),
        encoding="utf-8",
    )

    best_val_loss = float("inf")
    best_val_map50 = -1.0
    best_ema_map50 = -1.0
    epochs_without_improvement = 0
    metrics_path = cli.output_dir / "metrics.jsonl"

    print(
        f"[train] Starting {cli.epochs} epochs on {device} (amp={amp_dtype or 'fp32'}, "
        f"batch={cli.batch_size}, grad_accum={cli.grad_accum}, res={cli.effective_resolution})"
    )

    for epoch in range(cli.epochs):
        t0 = time.perf_counter()
        nn_model.train()
        criterion.train()
        optimizer.zero_grad(set_to_none=True)

        running_loss = 0.0
        n_batches = len(train_loader)
        for step_idx, (samples, targets) in enumerate(train_loader):
            samples_dev = samples.to(device)
            targets_dev = _move_targets_to_device(targets, device)

            with amp_ctx:
                outputs = nn_model(samples_dev, targets_dev)
                loss_dict = criterion(outputs, targets_dev)
                weight_dict = criterion.weight_dict
                loss = sum(loss_dict[k] * weight_dict[k] for k in loss_dict if k in weight_dict)

            running_loss += float(loss.detach().item())
            scaled_loss = loss / float(cli.grad_accum)
            if scaler is not None:
                scaler.scale(scaled_loss).backward()
            else:
                scaled_loss.backward()

            is_step_boundary = ((step_idx + 1) % cli.grad_accum == 0) or (step_idx + 1 == n_batches)
            if is_step_boundary:
                if scaler is not None:
                    scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(nn_model.parameters(), max_norm=0.1)
                if scaler is not None:
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()
                if ema is not None:
                    ema.update(nn_model)

        train_loss = running_loss / max(1, n_batches)
        val_metrics = evaluate_validation(
            nn_model, criterion, postprocess, valid_loader, device, cli.amp
        )

        ema_metrics: dict[str, float] | None = None
        if ema is not None:
            saved_state = deepcopy(nn_model.state_dict())
            nn_model.load_state_dict({k: v.to(device) for k, v in ema.shadow.items()})
            ema_metrics = evaluate_validation(
                nn_model, criterion, postprocess, valid_loader, device, cli.amp
            )
            nn_model.load_state_dict(saved_state)
            del saved_state

        elapsed = time.perf_counter() - t0
        mem = get_memory_stats_mb(device)
        epoch_record: dict[str, Any] = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_metrics["val_loss"],
            "val_map50": val_metrics["val_map50"],
            "ema_val_loss": ema_metrics["val_loss"] if ema_metrics else None,
            "ema_val_map50": ema_metrics["val_map50"] if ema_metrics else None,
            "lr": float(optimizer.param_groups[0]["lr"]),
            "elapsed_sec": round(elapsed, 2),
            "rss_mb": round(mem["process_rss_mb"], 1),
            "device_peak_mb": round(mem["device_max_allocated_mb"], 1),
        }
        with open(metrics_path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(epoch_record) + "\n")

        print(
            f"[epoch {epoch + 1}/{cli.epochs}] "
            f"train_loss={train_loss:.4f} val_loss={val_metrics['val_loss']:.4f} "
            f"val_mAP50={val_metrics['val_map50']:.4f} "
            + (
                f"ema_mAP50={ema_metrics['val_map50']:.4f} "
                if ema_metrics is not None
                else ""
            )
            + f"({elapsed:.1f}s, rss={mem['process_rss_mb']:.0f}MB)"
        )

        _save_checkpoint(
            cli.output_dir / "last.pth",
            model_state=nn_model.state_dict(),
            train_config=train_cfg,
            model_config=detector.model_config,
            epoch=epoch,
            metrics=val_metrics,
        )

        improved_regular = val_metrics["val_map50"] > best_val_map50 + cli.min_delta or (
            val_metrics["val_map50"] == best_val_map50
            and val_metrics["val_loss"] < best_val_loss - cli.min_delta
        )
        if improved_regular:
            best_val_map50 = val_metrics["val_map50"]
            best_val_loss = min(best_val_loss, val_metrics["val_loss"])
            _save_checkpoint(
                cli.output_dir / "checkpoint_best_regular.pth",
                model_state=nn_model.state_dict(),
                train_config=train_cfg,
                model_config=detector.model_config,
                epoch=epoch,
                metrics=val_metrics,
            )

        improved_ema = False
        if ema is not None and ema_metrics is not None:
            if ema_metrics["val_map50"] > best_ema_map50 + cli.min_delta:
                best_ema_map50 = ema_metrics["val_map50"]
                improved_ema = True
                _save_checkpoint(
                    cli.output_dir / "checkpoint_best_ema.pth",
                    model_state=ema.shadow,
                    train_config=train_cfg,
                    model_config=detector.model_config,
                    epoch=epoch,
                    metrics=ema_metrics,
                )

        if improved_ema or (improved_regular and best_val_map50 >= best_ema_map50):
            use_ema_winner = ema is not None and ema_metrics is not None and best_ema_map50 >= best_val_map50
            winner_state = ema.shadow if use_ema_winner and ema is not None else nn_model.state_dict()
            winner_metrics = ema_metrics if use_ema_winner and ema_metrics is not None else val_metrics
            _save_checkpoint(
                cli.output_dir / "checkpoint_best_total.pth",
                model_state=winner_state,
                train_config=train_cfg,
                model_config=detector.model_config,
                epoch=epoch,
                metrics=winner_metrics,
                best_source="ema" if use_ema_winner else "regular",
            )
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        gc.collect()
        clear_device_cache(device)

        if cli.patience > 0 and epochs_without_improvement >= cli.patience:
            print(
                f"[train] Early stopping triggered after {epoch + 1} epochs "
                f"(patience={cli.patience}, best_val_mAP50={max(best_val_map50, best_ema_map50):.4f})."
            )
            break

    return 0


def build_arg_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser for RFDETRSegMedium leather defect fine-tuning."""
    parser = argparse.ArgumentParser(
        description="Fine-tune RFDETRSegMedium on 8-class tiled leather defect COCO data.",
    )
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        required=True,
        help="Tiled COCO dataset directory containing train/ and valid/ splits.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("experiments/training/outputs/rfdetr_seg_medium"),
        help="Directory for checkpoints, training_config.json, and metrics.",
    )
    parser.add_argument(
        "--resolution",
        type=int,
        default=560,
        help="Input resolution (default 560 -> aligned to 576 for patch*window=24; or 672).",
    )
    parser.add_argument("--epochs", type=int, default=50, help="Number of training epochs.")
    parser.add_argument("--batch-size", type=int, default=2, help="Micro-batch size.")
    parser.add_argument("--grad-accum", type=int, default=8, help="Gradient accumulation steps.")
    parser.add_argument("--lr", type=float, default=1e-4, help="Base learning rate.")
    parser.add_argument(
        "--lr-encoder",
        type=float,
        default=1.5e-4,
        help="Encoder learning rate (default 1.5e-4).",
    )
    parser.add_argument("--weight-decay", type=float, default=1e-4, help="AdamW weight decay.")
    parser.add_argument("--warmup-epochs", type=float, default=2.0, help="Linear warmup epochs.")
    parser.add_argument(
        "--patience",
        type=int,
        default=10,
        help="Early-stopping patience in epochs (0 disables early stopping).",
    )
    parser.add_argument(
        "--min-delta",
        type=float,
        default=1e-3,
        help="Minimum improvement required to reset early-stopping patience.",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=0,
        help="DataLoader worker processes (default 0 to stay within 15 GiB RAM).",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Compute device (e.g. 'xpu', 'cuda', 'cpu'; auto-detected via experiments.core.device).",
    )
    parser.add_argument(
        "--pretrain-weights",
        type=str,
        default=DEFAULT_PRETRAIN_WEIGHTS,
        help="COCO pretrained weights name/path (default: rf-detr-seg-medium.pt).",
    )
    parser.add_argument(
        "--gradient-checkpointing",
        action="store_true",
        help="Enable backbone activation checkpointing to reduce XPU/VRAM usage.",
    )
    parser.add_argument("--no-ema", action="store_true", help="Disable CPU EMA weight tracking.")
    parser.add_argument("--ema-decay", type=float, default=0.993, help="EMA decay factor.")
    parser.add_argument("--ema-tau", type=int, default=100, help="EMA warmup tau steps.")
    parser.add_argument("--no-amp", action="store_true", help="Disable mixed precision autocast.")
    parser.add_argument(
        "--backend",
        choices=("auto", "native", "ptl"),
        default="auto",
        help="Training backend ('native' PyTorch loop or 'ptl' if rfdetr[train] is installed).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Load dataset + COCO-pretrained RFDETRSegMedium, run 1 forward/backward check, exit 0.",
    )
    return parser


def parse_args(argv: list[str] | None = None) -> TrainCLIArgs:
    """Parse and validate CLI arguments."""
    ns = build_arg_parser().parse_args(argv)
    eff_res = resolve_effective_resolution(ns.resolution)
    pretrain = _validate_pretrain_weights_choice(ns.pretrain_weights)
    if ns.epochs < 1:
        raise ValueError(f"--epochs must be >= 1, got {ns.epochs}")
    if ns.batch_size < 1:
        raise ValueError(f"--batch-size must be >= 1, got {ns.batch_size}")
    if ns.grad_accum < 1:
        raise ValueError(f"--grad-accum must be >= 1, got {ns.grad_accum}")
    if ns.patience < 0:
        raise ValueError(f"--patience must be >= 0, got {ns.patience}")
    return TrainCLIArgs(
        dataset_dir=ns.dataset_dir.resolve(),
        output_dir=ns.output_dir.resolve(),
        requested_resolution=int(ns.resolution),
        effective_resolution=eff_res,
        epochs=int(ns.epochs),
        batch_size=int(ns.batch_size),
        grad_accum=int(ns.grad_accum),
        lr=float(ns.lr),
        lr_encoder=float(ns.lr_encoder),
        weight_decay=float(ns.weight_decay),
        warmup_epochs=float(ns.warmup_epochs),
        patience=int(ns.patience),
        min_delta=float(ns.min_delta),
        num_workers=int(ns.num_workers),
        seed=int(ns.seed),
        device=ns.device,
        pretrain_weights=pretrain,
        gradient_checkpointing=bool(ns.gradient_checkpointing),
        use_ema=not bool(ns.no_ema),
        ema_decay=float(ns.ema_decay),
        ema_tau=int(ns.ema_tau),
        amp=not bool(ns.no_amp),
        backend=str(ns.backend),
        dry_run=bool(ns.dry_run),
    )


def main(argv: list[str] | None = None) -> int:
    """Entry point for RFDETRSegMedium leather defect fine-tuning."""
    cli = parse_args(argv)
    device = select_device(cli.device)

    if cli.dry_run:
        return run_dry_run(cli, device)

    if cli.backend == "ptl":
        return _try_ptl_training(cli, device)

    return run_native_training(cli, device)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
