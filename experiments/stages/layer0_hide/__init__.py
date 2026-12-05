"""Layer-0 universal hide segmentation and topological through-hole isolation."""

from experiments.stages.layer0_hide.hole_topology import detect_topological_holes
from experiments.stages.layer0_hide.lab_baseline import LabBaselineHideSegmenter
from experiments.stages.layer0_hide.sam2_hide import (
    Sam2HideSegmenter,
    build_full_frame_result,
    detect_full_frame_hide,
)
from experiments.stages.layer0_hide.sam3_hide import Sam3HideSegmenter

__all__ = [
    "LabBaselineHideSegmenter",
    "Sam2HideSegmenter",
    "Sam3HideSegmenter",
    "build_full_frame_result",
    "detect_full_frame_hide",
    "detect_topological_holes",
]
