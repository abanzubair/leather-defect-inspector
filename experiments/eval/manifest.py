"""Catalog of all sample images with structured expected attributes for eval."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".avif", ".bmp", ".tif", ".tiff"}

VALID_CATEGORIES = (
    "clean_macro",
    "clean_panel",
    "clean_product",
    "defective_macro",
    "defective_full_hide",
    "defective_panel",
)


@dataclass(frozen=True)
class SampleSpec:
    """Expected Ground-Truth traits for a benchmark sample image."""

    sample_id: str
    rel_path: str
    category: str
    has_background: bool
    is_clean: bool
    expected_min_defects: int = 0
    expected_max_defects: int | None = None
    expected_defect_types: tuple[str, ...] = ()
    expected_min_hide_frac: float = 0.05
    expected_max_hide_frac: float = 1.0
    key_checks: tuple[str, ...] = ()
    notes: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.category not in VALID_CATEGORIES:
            raise ValueError(
                f"Invalid category {self.category!r} for {self.sample_id}; "
                f"expected one of {VALID_CATEGORIES}."
            )

    def to_dict(self) -> dict[str, Any]:
        """Serialize sample specification into JSON-friendly dict."""
        data = asdict(self)
        data["expected_defect_types"] = list(self.expected_defect_types)
        data["key_checks"] = list(self.key_checks)
        return data


SAMPLE_MANIFEST: tuple[SampleSpec, ...] = (
    # --- MVTec Leather Macro Crops ---
    SampleSpec(
        sample_id="mvtec_good",
        rel_path="mvtec_good.png",
        category="clean_macro",
        has_background=False,
        is_clean=True,
        expected_min_defects=0,
        expected_max_defects=0,
        expected_defect_types=(),
        expected_min_hide_frac=0.95,
        expected_max_hide_frac=1.0,
        key_checks=("full_frame", "clean_zero_fp"),
        notes="Clean brown pebble-grain leather macro crop (0 defects).",
    ),
    SampleSpec(
        sample_id="mvtec_color",
        rel_path="mvtec_color.png",
        category="defective_macro",
        has_background=False,
        is_clean=False,
        expected_min_defects=1,
        expected_max_defects=2,
        expected_defect_types=("color",),
        expected_min_hide_frac=0.95,
        expected_max_hide_frac=1.0,
        key_checks=("full_frame", "mvtec_class_match"),
        notes="Macro leather crop with 1 dark vertical color stain.",
    ),
    SampleSpec(
        sample_id="mvtec_cut",
        rel_path="mvtec_cut.png",
        category="defective_macro",
        has_background=False,
        is_clean=False,
        expected_min_defects=1,
        expected_max_defects=2,
        expected_defect_types=("cut",),
        expected_min_hide_frac=0.95,
        expected_max_hide_frac=1.0,
        key_checks=("full_frame", "mvtec_class_match"),
        notes="Macro leather crop with 1 horizontal cut/slit.",
    ),
    SampleSpec(
        sample_id="mvtec_fold",
        rel_path="mvtec_fold.png",
        category="defective_macro",
        has_background=False,
        is_clean=False,
        expected_min_defects=1,
        expected_max_defects=2,
        expected_defect_types=("fold",),
        expected_min_hide_frac=0.95,
        expected_max_hide_frac=1.0,
        key_checks=("full_frame", "mvtec_class_match"),
        notes="Macro leather crop with 1 horizontal fold/crease.",
    ),
    SampleSpec(
        sample_id="mvtec_glue",
        rel_path="mvtec_glue.png",
        category="defective_macro",
        has_background=False,
        is_clean=False,
        expected_min_defects=1,
        expected_max_defects=2,
        expected_defect_types=("glue",),
        expected_min_hide_frac=0.95,
        expected_max_hide_frac=1.0,
        key_checks=("full_frame", "mvtec_class_match"),
        notes="Macro leather crop with 1 glue drop/residue spot.",
    ),
    # --- Synthetic Multi-Defect Full-Frame ---
    SampleSpec(
        sample_id="gptALL",
        rel_path="gptALL.png",
        category="defective_macro",
        has_background=False,
        is_clean=False,
        expected_min_defects=5,
        expected_max_defects=8,
        expected_defect_types=("scratch", "color", "hole", "cut", "fold", "glue"),
        expected_min_hide_frac=0.95,
        expected_max_hide_frac=1.0,
        key_checks=("full_frame", "multi_defect_coverage"),
        notes=(
            "Full-frame brown leather with ~6 distinct defects: top-left scratches, "
            "top-center color stain, top-right ragged through-hole, mid-left deep cut, "
            "bottom-left glue blob, bottom-right fold/wrinkle."
        ),
    ),
    # --- Lab / Tabletop Panels & Products (test1..test4) ---
    SampleSpec(
        sample_id="test1",
        rel_path="test1.png",
        category="clean_panel",
        has_background=True,
        is_clean=True,
        expected_min_defects=0,
        expected_max_defects=0,
        expected_defect_types=(),
        expected_min_hide_frac=0.25,
        expected_max_hide_frac=0.80,
        key_checks=("clean_zero_fp", "low_fp_stitching"),
        notes="Clean dark stitched leather panel on dark mat and wood table (0 defects).",
    ),
    SampleSpec(
        sample_id="test2",
        rel_path="test2.png",
        category="defective_panel",
        has_background=True,
        is_clean=False,
        expected_min_defects=2,
        expected_max_defects=6,
        expected_defect_types=("scratch", "color"),
        expected_min_hide_frac=0.25,
        expected_max_hide_frac=0.80,
        key_checks=("test2_multi_hit",),
        notes=(
            "Defective dark stitched leather panel on table: diagonal scratch line "
            "plus ~3 dark spots/stains."
        ),
    ),
    SampleSpec(
        sample_id="test3",
        rel_path="test3.png",
        category="clean_product",
        has_background=True,
        is_clean=True,
        expected_min_defects=0,
        expected_max_defects=0,
        expected_defect_types=(),
        expected_min_hide_frac=0.20,
        expected_max_hide_frac=0.75,
        key_checks=("segment_black_bag", "clean_zero_fp"),
        notes=(
            "Black quilted leather bag with chain strap on table; baseline Lab mask "
            "failed and segmented a thin table strip instead of the black bag."
        ),
    ),
    SampleSpec(
        sample_id="test4",
        rel_path="test4.png",
        category="clean_panel",
        has_background=True,
        is_clean=True,
        expected_min_defects=0,
        expected_max_defects=0,
        expected_defect_types=(),
        expected_min_hide_frac=0.35,
        expected_max_hide_frac=0.85,
        key_checks=("no_fake_holes", "clean_zero_fp"),
        notes=(
            "Clean dark leather sheet on white paper (0 defects); baseline hole "
            "detector previously triggered 28 fake holes."
        ),
    ),
    # --- Full Hide Photos on Complex Backgrounds ---
    SampleSpec(
        sample_id="concrete",
        rel_path="concrete.webp",
        category="defective_full_hide",
        has_background=True,
        is_clean=False,
        expected_min_defects=2,
        expected_max_defects=5,
        expected_defect_types=("hole",),
        expected_min_hide_frac=0.15,
        expected_max_hide_frac=0.85,
        key_checks=("full_hide_holes",),
        notes="Full leather hide on concrete/plastic background with 2 right-side holes.",
    ),
    SampleSpec(
        sample_id="greyWoodBG",
        rel_path="greyWoodBG.avif",
        category="defective_full_hide",
        has_background=True,
        is_clean=False,
        expected_min_defects=2,
        expected_max_defects=5,
        expected_defect_types=("hole",),
        expected_min_hide_frac=0.15,
        expected_max_hide_frac=0.80,
        key_checks=("exclude_green_tag_ruler", "full_hide_holes"),
        notes="Full hide on grey wood with ruler, green tag (must exclude), and 2 central holes.",
    ),
    SampleSpec(
        sample_id="onBed",
        rel_path="onBed.jpg",
        category="defective_full_hide",
        has_background=True,
        is_clean=False,
        expected_min_defects=2,
        expected_max_defects=8,
        expected_defect_types=("hole",),
        expected_min_hide_frac=0.15,
        expected_max_hide_frac=0.80,
        key_checks=("full_hide_holes",),
        notes="Full brown hide on white bedsheet with cutouts/holes and small pins.",
    ),
    # --- Real-world Smartphone Product Photos (WhatsApp folder, 7 images) ---
    SampleSpec(
        sample_id="wa_bag_flap_buckle",
        rel_path="WhatsApp Unknown 2026-10-30 at 7.59.38 PM/WhatsApp Image 2026-10-30 at 7.59.08 PM.jpeg",
        category="clean_product",
        has_background=True,
        is_clean=True,
        expected_min_defects=0,
        expected_max_defects=0,
        expected_defect_types=(),
        expected_min_hide_frac=0.30,
        expected_max_hide_frac=0.95,
        key_checks=("whatsapp_product", "low_fp_stitching_hardware", "clean_zero_fp"),
        notes="Brown leather bag flap with buckle, embossed logo, zipper, stitching on light sheet.",
    ),
    SampleSpec(
        sample_id="wa_bag_body_seam",
        rel_path="WhatsApp Unknown 2026-10-30 at 7.59.38 PM/WhatsApp Image 2026-10-30 at 7.59.10 PM.jpeg",
        category="clean_product",
        has_background=True,
        is_clean=True,
        expected_min_defects=0,
        expected_max_defects=0,
        expected_defect_types=(),
        expected_min_hide_frac=0.35,
        expected_max_hide_frac=0.95,
        key_checks=("whatsapp_product", "low_fp_stitching_hardware", "clean_zero_fp"),
        notes="Brown leather bag body with vertical seam and zipper on light sheet.",
    ),
    SampleSpec(
        sample_id="wa_bag_snaps_zipper",
        rel_path="WhatsApp Unknown 2026-10-30 at 7.59.38 PM/WhatsApp Image 2026-10-30 at 7.59.10 PM (1).jpeg",
        category="clean_product",
        has_background=True,
        is_clean=True,
        expected_min_defects=0,
        expected_max_defects=0,
        expected_defect_types=(),
        expected_min_hide_frac=0.35,
        expected_max_hide_frac=0.95,
        key_checks=("whatsapp_product", "low_fp_stitching_hardware", "clean_zero_fp"),
        notes="Brown leather bag panel with 2 metal snaps, stitching, zipper on light sheet.",
    ),
    SampleSpec(
        sample_id="wa_bag_open_full",
        rel_path="WhatsApp Unknown 2026-10-30 at 7.59.38 PM/WhatsApp Image 2026-10-30 at 7.59.11 PM.jpeg",
        category="clean_product",
        has_background=True,
        is_clean=True,
        expected_min_defects=0,
        expected_max_defects=0,
        expected_defect_types=(),
        expected_min_hide_frac=0.25,
        expected_max_hide_frac=0.85,
        key_checks=("whatsapp_product", "low_fp_stitching_hardware", "clean_zero_fp"),
        notes="Full open brown leather messenger bag with buckle and D-rings on light sheet.",
    ),
    SampleSpec(
        sample_id="wa_wallet_pouch",
        rel_path="WhatsApp Unknown 2026-10-30 at 7.59.38 PM/WhatsApp Image 2026-10-30 at 7.59.11 PM (1).jpeg",
        category="clean_product",
        has_background=True,
        is_clean=True,
        expected_min_defects=0,
        expected_max_defects=0,
        expected_defect_types=(),
        expected_min_hide_frac=0.20,
        expected_max_hide_frac=0.80,
        key_checks=("whatsapp_product", "low_fp_stitching_hardware", "clean_zero_fp"),
        notes="Dark brown leather zip pouch with contrast yellow stitching on light sheet.",
    ),
    SampleSpec(
        sample_id="wa_belt_tip_holes",
        rel_path="WhatsApp Unknown 2026-10-30 at 7.59.38 PM/WhatsApp Image 2026-10-30 at 7.59.11 PM (2).jpeg",
        category="clean_product",
        has_background=True,
        is_clean=True,
        expected_min_defects=0,
        expected_max_defects=0,
        expected_defect_types=(),
        expected_min_hide_frac=0.10,
        expected_max_hide_frac=0.60,
        key_checks=("whatsapp_product", "low_fp_belt_holes", "clean_zero_fp"),
        notes="Brown Levi's leather belt tip with 2 intentional punched belt holes on light sheet.",
    ),
    SampleSpec(
        sample_id="wa_belt_strip_holes",
        rel_path="WhatsApp Unknown 2026-10-30 at 7.59.38 PM/WhatsApp Image 2026-10-30 at 7.59.12 PM.jpeg",
        category="clean_product",
        has_background=True,
        is_clean=True,
        expected_min_defects=0,
        expected_max_defects=0,
        expected_defect_types=(),
        expected_min_hide_frac=0.10,
        expected_max_hide_frac=0.55,
        key_checks=("whatsapp_product", "low_fp_belt_holes", "clean_zero_fp"),
        notes="Brown leather belt strap with 5 intentional punched belt holes on light sheet.",
    ),
)

_SPEC_BY_ID: dict[str, SampleSpec] = {spec.sample_id: spec for spec in SAMPLE_MANIFEST}
_SPEC_BY_REL: dict[str, SampleSpec] = {spec.rel_path: spec for spec in SAMPLE_MANIFEST}
_SPEC_BY_NAME: dict[str, SampleSpec] = {Path(spec.rel_path).name: spec for spec in SAMPLE_MANIFEST}


def spec_by_id(sample_id: str) -> SampleSpec | None:
    """Look up a ``SampleSpec`` by its ``sample_id``."""
    return _SPEC_BY_ID.get(sample_id)


def match_spec_for_path(image_path: str | Path) -> SampleSpec | None:
    """Match an image path to its ``SampleSpec`` by relative path or filename."""
    path_str = str(image_path).replace("\\", "/")
    for rel, spec in _SPEC_BY_REL.items():
        if path_str.endswith(rel):
            return spec
    return _SPEC_BY_NAME.get(Path(path_str).name)


def get_manifest(
    sample_dir: str | Path = "sample_images",
    verify_exists: bool = True,
    only: list[str] | None = None,
) -> list[tuple[SampleSpec, Path]]:
    """Return ordered ``(SampleSpec, resolved_path)`` pairs for the benchmark dataset.

    Also checks ``sample_dir`` for any extra unlisted images and includes them
    with inferred default metadata if present.
    """
    root = Path(sample_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"Sample directory not found: {root}")

    entries: list[tuple[SampleSpec, Path]] = []
    seen_paths: set[Path] = set()

    for spec in SAMPLE_MANIFEST:
        img_path = root / spec.rel_path
        if verify_exists and not img_path.is_file():
            raise FileNotFoundError(f"Manifest image missing: {img_path}")
        if img_path.is_file():
            seen_paths.add(img_path.resolve())
            entries.append((spec, img_path))

    # Discover any additional images not yet in SAMPLE_MANIFEST so nothing is silently dropped.
    for path in sorted(root.rglob("*")):
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
            resolved = path.resolve()
            if resolved not in seen_paths:
                rel = path.relative_to(root).as_posix()
                fallback_spec = SampleSpec(
                    sample_id=path.stem.replace(" ", "_"),
                    rel_path=rel,
                    category="clean_product",
                    has_background=True,
                    is_clean=True,
                    notes="Auto-discovered image outside static SAMPLE_MANIFEST.",
                )
                entries.append((fallback_spec, path))

    if only:
        tokens = [tok.strip().lower() for tok in only if tok.strip()]
        entries = [
            (spec, path)
            for spec, path in entries
            if any(
                tok in spec.sample_id.lower() or tok in spec.rel_path.lower()
                for tok in tokens
            )
        ]

    return entries
