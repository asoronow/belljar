"""Shared data types for Belljar.

These replace the opaque pickle-based serialization with typed, inspectable dataclasses.
Large arrays (annotation maps, images) are still stored as numpy files alongside the
JSON project file.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

from pydantic import ConfigDict

TiltModel = Literal["rotation", "linear"]
"""The tilt models of :mod:`belljar.atlas.slicer` that an alignment can be stated in."""


@dataclass
class SliceAlignment:
    """Alignment state for a single histological section."""

    __pydantic_config__ = ConfigDict(extra="forbid")

    section_name: str
    # Counted in coronal planes of the atlas in use, whatever the size of its voxels: plane 300
    # of a 10 micrometre atlas and plane 300 of a 20 micrometre one are different places.
    ap_position: float
    x_angle: float
    y_angle: float
    z_angle: float = 0.0
    region: str = "A"  # "A"=All, "C"=Cerebrum, "NC"=NonCerebrum
    hemisphere: str = "W"  # "W"=Whole, "L"=Left
    # Which tilt model of belljar.atlas.slicer the position and the angles are stated in. The
    # estimate step states its estimates in "rotation"; the desktop app aligns in "linear".
    tilt_model: TiltModel = "rotation"
    linked: bool = True
    mask_path: str | None = None
    # Written by the estimate step: predicted (ox..vz) components and the
    # per-output MC-dropout std when uncertainty estimation was on.
    anchoring_vectors: dict[str, float] | None = None
    uncertainty: list[float] | None = None


@dataclass
class DetectionResult:
    """Detection results for a single image channel."""

    boxes: list[list[float]]  # [[x1, y1, x2, y2], ...]
    scores: list[float]
    image_width: int
    image_height: int
    channel_index: int = 0
    model_name: str = ""
    confidence_threshold: float = 0.0
    eccentricity_filter_version: int = 0

    @property
    def count(self) -> int:
        return len(self.boxes)


@dataclass
class RegistrationMetrics:
    """Quality metrics for a registration result."""

    mutual_information: float = 0.0
    normalized_cross_correlation: float = 0.0


@dataclass
class StepResult:
    """Result returned by every pipeline step."""

    success: bool
    output_path: str | None = None
    metrics: dict[str, Any] = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
