"""Order-keyed quality profiles, MC-Dropout uncertainty, severity grading, and nesting."""

from .optimizer import (
    CuttingPattern,
    NestingComparison,
    NestingPlan,
    PlacementCandidate,
    compare_orders_on_hide,
    optimize_pattern_placement,
)
from .polygon_patterns import (
    POLYGON_SHAPE_PRESETS,
    PolygonPattern,
    PolygonShapePreset,
    RotatedPolygonMask,
    evaluate_polygon_candidate,
    list_polygon_presets,
    multi_angles,
    optimize_polygon_placement,
    rasterize_polygon_mask,
    rotate_polygon_vertices,
)
from .profiles import (
    DEFAULT_ORDER_PROFILES,
    OrderGradeProfile,
    OrderProfileStore,
    load_order_profile,
)
from .severity import (
    DefectSeverityInstance,
    SeverityAssessment,
    classify_defect_severity,
)
from .uncertainty import (
    MCDropoutResult,
    run_mc_dropout_segmentation,
)
from .visualize import render_nesting_comparison, render_single_order_nesting

__all__ = [
    "CuttingPattern",
    "DEFAULT_ORDER_PROFILES",
    "DefectSeverityInstance",
    "MCDropoutResult",
    "NestingComparison",
    "NestingPlan",
    "OrderGradeProfile",
    "OrderProfileStore",
    "POLYGON_SHAPE_PRESETS",
    "PlacementCandidate",
    "PolygonPattern",
    "PolygonShapePreset",
    "RotatedPolygonMask",
    "SeverityAssessment",
    "classify_defect_severity",
    "compare_orders_on_hide",
    "evaluate_polygon_candidate",
    "list_polygon_presets",
    "load_order_profile",
    "multi_angles",
    "optimize_pattern_placement",
    "optimize_polygon_placement",
    "rasterize_polygon_mask",
    "render_nesting_comparison",
    "render_single_order_nesting",
    "rotate_polygon_vertices",
    "run_mc_dropout_segmentation",
]
