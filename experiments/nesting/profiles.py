"""Persistent production order grade profile database and order-keyed lookup."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
from typing import Any

DEFAULT_PROFILES_PATH = Path(__file__).resolve().parent / "order_profiles.json"


@dataclass(frozen=True)
class OrderGradeProfile:
    """Grade-specific threshold matrix retrieved solely by production order ID.

    Attributes:
        order_id: Production order identifier (e.g. ``"ORD-AUTO-001"``).
        profile_key: Canonical grade slug (e.g. ``"automotive_seating"``).
        grade_name: Human-readable grade label.
        critical_area_px: Area threshold (px) above which a defect escalates to ``critical``.
        major_ratio: Fraction of ``critical_area_px`` for ``major`` escalation.
        minor_ratio: Fraction of ``critical_area_px`` for ``minor`` escalation.
        edge_clearance_px: Minimum clearance ring (px) around excluded ``critical`` defects.
        max_defect_density: Maximum tolerable local defect pixel density in a window.
        variance_tolerance: Predictive variance saturation threshold ``tau``; pixels with
            ``variance >= tau`` saturate to full-exclusion uncertainty weight ``1.0``.
        min_quality_score: Minimum composite quality score ``[0, 1]`` for placement acceptance.
        severity_penalties: Per-pixel cost weights keyed by severity level name.
        uncertainty_weight: Scalar multiplier applied to saturated uncertainty sum.
        strict_classes: Defect labels that always escalate at least one level in this grade.
        description: Concise summary of the grade standard.
    """

    order_id: str
    profile_key: str
    grade_name: str
    critical_area_px: float
    major_ratio: float = 0.40
    minor_ratio: float = 0.10
    edge_clearance_px: int = 40
    max_defect_density: float = 0.15
    variance_tolerance: float = 0.025
    min_quality_score: float = 0.85
    severity_penalties: dict[str, float] = field(
        default_factory=lambda: {
            "acceptable": 0.0,
            "minor": 0.25,
            "major": 1.0,
            "critical": 4.0,
        }
    )
    uncertainty_weight: float = 1.0
    strict_classes: tuple[str, ...] = ("hole",)
    description: str = ""

    def to_dict(self) -> dict[str, Any]:
        """Serialize profile to a JSON-friendly dictionary."""
        data = asdict(self)
        data["strict_classes"] = list(self.strict_classes)
        return data

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> OrderGradeProfile:
        """Construct an :class:`OrderGradeProfile` from parsed JSON data."""
        return cls(
            order_id=str(raw["order_id"]),
            profile_key=str(raw["profile_key"]),
            grade_name=str(raw["grade_name"]),
            critical_area_px=float(raw["critical_area_px"]),
            major_ratio=float(raw.get("major_ratio", 0.40)),
            minor_ratio=float(raw.get("minor_ratio", 0.10)),
            edge_clearance_px=int(raw.get("edge_clearance_px", 40)),
            max_defect_density=float(raw.get("max_defect_density", 0.15)),
            variance_tolerance=max(1e-6, float(raw.get("variance_tolerance", 0.025))),
            min_quality_score=float(raw.get("min_quality_score", 0.85)),
            severity_penalties={
                str(k): float(v)
                for k, v in raw.get(
                    "severity_penalties",
                    {"acceptable": 0.0, "minor": 0.25, "major": 1.0, "critical": 4.0},
                ).items()
            },
            uncertainty_weight=float(raw.get("uncertainty_weight", 1.0)),
            strict_classes=tuple(str(c) for c in raw.get("strict_classes", ("hole",))),
            description=str(raw.get("description", "")),
        )


DEFAULT_ORDER_PROFILES: tuple[OrderGradeProfile, ...] = (
    OrderGradeProfile(
        order_id="ORD-AUTO-001",
        profile_key="automotive_seating",
        grade_name="Automotive Seating (Strict)",
        critical_area_px=10000.0,
        major_ratio=0.40,
        minor_ratio=0.10,
        edge_clearance_px=60,
        max_defect_density=0.05,
        variance_tolerance=0.008,
        min_quality_score=0.95,
        severity_penalties={
            "acceptable": 0.05,
            "minor": 0.60,
            "major": 2.0,
            "critical": 5.0,
        },
        uncertainty_weight=2.0,
        strict_classes=("hole", "cut", "poke"),
        description="Strictest OEM seating tolerance: low variance saturation so ambiguous regions are avoided.",
    ),
    OrderGradeProfile(
        order_id="ORD-FURN-002",
        profile_key="furniture_upholstery",
        grade_name="Furniture Upholstery",
        critical_area_px=25000.0,
        major_ratio=0.40,
        minor_ratio=0.10,
        edge_clearance_px=40,
        max_defect_density=0.10,
        variance_tolerance=0.015,
        min_quality_score=0.90,
        severity_penalties={
            "acceptable": 0.0,
            "minor": 0.35,
            "major": 1.5,
            "critical": 4.0,
        },
        uncertainty_weight=1.25,
        strict_classes=("hole", "cut"),
        description="High-grade upholstery: excludes confirmed critical/major flaws with moderate uncertainty tolerance.",
    ),
    OrderGradeProfile(
        order_id="ORD-FASH-003",
        profile_key="fashion_goods",
        grade_name="Fashion Goods",
        critical_area_px=45000.0,
        major_ratio=0.40,
        minor_ratio=0.10,
        edge_clearance_px=25,
        max_defect_density=0.18,
        variance_tolerance=0.035,
        min_quality_score=0.82,
        severity_penalties={
            "acceptable": 0.0,
            "minor": 0.15,
            "major": 1.0,
            "critical": 3.5,
        },
        uncertainty_weight=0.75,
        strict_classes=("hole",),
        description="Moderate leather goods grade: permits graduated placement over low-variance minor marks.",
    ),
    OrderGradeProfile(
        order_id="ORD-FOOT-004",
        profile_key="footwear_lining",
        grade_name="Footwear Lining (Permissive)",
        critical_area_px=70000.0,
        major_ratio=0.40,
        minor_ratio=0.10,
        edge_clearance_px=15,
        max_defect_density=0.25,
        variance_tolerance=0.065,
        min_quality_score=0.70,
        severity_penalties={
            "acceptable": 0.0,
            "minor": 0.05,
            "major": 0.60,
            "critical": 2.5,
        },
        uncertainty_weight=0.25,
        strict_classes=("hole",),
        description="Permissive lining grade: prioritizes material yield while excluding critical through-holes.",
    ),
)


class OrderProfileStore:
    """Persistent JSON-backed database of production order grade profiles."""

    def __init__(self, path: str | Path | None = None) -> None:
        self.path = Path(path) if path is not None else DEFAULT_PROFILES_PATH
        self._profiles: list[OrderGradeProfile] = []
        self._by_key: dict[str, OrderGradeProfile] = {}
        self.reload()

    def reload(self) -> None:
        """Load profiles from disk or seed the persistent file with defaults."""
        if self.path.is_file():
            raw = json.loads(self.path.read_text(encoding="utf-8"))
            items = raw.get("profiles", raw) if isinstance(raw, dict) else raw
            profiles = [OrderGradeProfile.from_dict(item) for item in items]
        else:
            profiles = list(DEFAULT_ORDER_PROFILES)
            self.save(profiles)

        self._profiles = profiles
        self._by_key = {}
        for prof in profiles:
            self._by_key[prof.order_id.strip().lower()] = prof
            self._by_key[prof.profile_key.strip().lower()] = prof

    def save(self, profiles: list[OrderGradeProfile] | None = None) -> Path:
        """Persist profiles to JSON on disk."""
        data = profiles if profiles is not None else self._profiles
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"profiles": [p.to_dict() for p in data]}
        self.path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        return self.path

    def list_profiles(self) -> list[OrderGradeProfile]:
        """Return all stored order grade profiles in canonical order."""
        return list(self._profiles)

    def get(self, identifier: str) -> OrderGradeProfile:
        """Retrieve a profile by ``order_id`` or ``profile_key`` alone."""
        key = str(identifier or "").strip().lower()
        if key not in self._by_key:
            valid = ", ".join(f"{p.order_id} ({p.profile_key})" for p in self._profiles)
            raise KeyError(
                f"Unknown production order identifier '{identifier}'. Available: {valid}"
            )
        return self._by_key[key]


def load_order_profile(
    identifier: str,
    store_path: str | Path | None = None,
) -> OrderGradeProfile:
    """Convenience helper to load one :class:`OrderGradeProfile` by identifier."""
    return OrderProfileStore(store_path).get(identifier)
