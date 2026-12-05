"""Order-keyed quality profiles, MC-Dropout uncertainty, severity grading, and nesting."""

from .optimizer import (
    CuttingPattern,
    NestingComparison,
    NestingPlan,
    PlacementCandidate,
    compare_orders_on_hide,
    optimize_pattern_placement,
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
    "PlacementCandidate",
    "SeverityAssessment",
    "classify_defect_severity",
    "compare_orders_on_hide",
    "load_order_profile",
    "optimize_pattern_placement",
    "render_nesting_comparison",
    "render_single_order_nesting",
    "run_mc_dropout_segmentation",
]
