"""Layer-2 mask refinement and multi-source fusion gate."""

from experiments.stages.layer2_refine.fusion_gate import (
    fuse_and_filter,
    normalize_defect_label,
)
from experiments.stages.layer2_refine.sam2_refiner import Sam2DefectRefiner

__all__ = [
    "Sam2DefectRefiner",
    "fuse_and_filter",
    "normalize_defect_label",
]
