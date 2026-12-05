"""Evaluation manifest, scorecard metrics, visualization, and CLI benchmark."""

from __future__ import annotations

from experiments.eval.manifest import (
    SAMPLE_MANIFEST,
    SampleSpec,
    get_manifest,
    match_spec_for_path,
    spec_by_id,
)
from experiments.eval.metrics import (
    build_comparison_summary,
    canonicalize_label,
    format_scorecard_table,
    summarize_results,
)
from experiments.eval.visualize import (
    render_anomaly_overlay,
    render_comparison_panel,
    render_gallery_sheet,
    render_inspection_hud,
)

__all__ = [
    "SAMPLE_MANIFEST",
    "SampleSpec",
    "build_comparison_summary",
    "canonicalize_label",
    "format_scorecard_table",
    "get_manifest",
    "match_spec_for_path",
    "render_anomaly_overlay",
    "render_comparison_panel",
    "render_gallery_sheet",
    "render_inspection_hud",
    "spec_by_id",
    "summarize_results",
]
