"""Shared data types for Belljar.

These replace the opaque pickle-based serialization with typed, inspectable dataclasses.
Large arrays (annotation maps, images) are still stored as numpy files alongside the
JSON project file.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Annotated, Any, Literal

from pydantic import ConfigDict, Field

from belljar.config import ALLEN_CCFV3_2022_ATLAS

TiltModel = Literal["rotation", "linear"]
"""The tilt models of :mod:`belljar.atlas.slicer` that an alignment can be stated in."""


@dataclass(frozen=True)
class PositionAtlas:
    """The atlas whose coronal planes the positions of a set of alignments count.

    Attributes:
        name: Name of the atlas.
        planes: Number of its coronal planes, front to back.
    """

    __pydantic_config__ = ConfigDict(extra="forbid")

    name: Annotated[str, Field(min_length=1)]
    planes: Annotated[int, Field(gt=0)]

    def plane_in(self, atlas_name: str, planes: int, ap_position: float) -> float:
        """State a position of this atlas in the planes of another.

        The position keeps its share of the way from the front of the volume
        to its back. Nothing else of the two atlases is compared, so the
        plane is where the section would lie if the brains filled their
        volumes alike.

        Args:
            atlas_name: Name of the other atlas.
            planes: Number of its coronal planes.
            ap_position: The position, in planes of this atlas.

        Returns:
            The position in planes of the other atlas; ``ap_position`` itself
            when the other atlas is this one.
        """
        if atlas_name == self.name:
            return ap_position
        return ap_position / self.planes * planes


ADULT_POSITION_ATLAS = PositionAtlas(ALLEN_CCFV3_2022_ATLAS, 1320)
"""The adult atlas, in whose planes the estimator states its positions."""


@dataclass
class SliceAlignment:
    """Alignment state for a single histological section."""

    __pydantic_config__ = ConfigDict(extra="forbid")

    section_name: str
    # Counted in coronal planes of one atlas, whatever the size of its voxels: plane 300 of a
    # 10 micrometre atlas and plane 300 of a 20 micrometre one are different places.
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
