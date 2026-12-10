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


ADULT_PLANES = 1320
ADULT_FIRST_PLANE = 1
ADULT_LAST_PLANE = 1319
"""The planes of the adult atlas, and the first and the last of them that hold a label."""


@dataclass(frozen=True)
class PositionAtlas:
    """The atlas whose coronal planes the positions of a set of alignments count.

    Attributes:
        name: Name of the atlas.
        planes: Number of its coronal planes, front to back.
        first_plane: The first plane that holds a label: the front of the
            brain. That of the adult atlas when not given.
        last_plane: The last plane that holds a label: the back of the
            brain. That of the adult atlas when not given.
    """

    __pydantic_config__ = ConfigDict(extra="forbid")

    name: Annotated[str, Field(min_length=1)]
    planes: Annotated[int, Field(gt=0)]
    first_plane: int = ADULT_FIRST_PLANE
    last_plane: int = ADULT_LAST_PLANE

    def __post_init__(self) -> None:
        if not 0 <= self.first_plane < self.last_plane < self.planes:
            raise ValueError(
                f"the labelled planes of {self.name} are stated as {self.first_plane} to "
                f"{self.last_plane}, which are not two planes in order among its {self.planes}; "
                "first_plane and last_plane have to be stated for any atlas whose brain does "
                "not lie where that of the adult atlas does"
            )

    def lies_as(self, other: PositionAtlas) -> bool:
        """Tell whether a position of this atlas is the same position of another.

        It is when the other atlas has as many planes with its brain between
        the same two, whatever it is called.

        Raises:
            ValueError: If the two are of one name and differ in their planes
                or in where their brain lies: one of them is not that atlas.
        """
        alike = (self.planes, self.first_plane, self.last_plane) == (
            other.planes,
            other.first_plane,
            other.last_plane,
        )
        if self.name == other.name and not alike:
            raise ValueError(
                f"two atlases are both called {self.name}: one has {self.planes} planes with "
                f"its brain from plane {self.first_plane} to {self.last_plane}, the other "
                f"{other.planes} with its brain from plane {other.first_plane} to "
                f"{other.last_plane}"
            )
        return alike

    def plane_in(self, other: PositionAtlas, ap_position: float) -> float:
        """State a position of this atlas in the planes of another.

        The position keeps its share of the way from the front of the brain
        to its back, the first and the last labelled plane of each atlas. A
        position off either end of the brain is carried on along the same
        line and held inside the volume of the other atlas. Nothing else of
        the two brains is compared.

        Args:
            other: The other atlas.
            ap_position: The position, in planes of this atlas.

        Returns:
            The position in planes of the other atlas; ``ap_position`` itself
            when :meth:`lies_as` holds.
        """
        if self.lies_as(other):
            return ap_position
        share = (ap_position - self.first_plane) / (self.last_plane - self.first_plane)
        plane = other.first_plane + share * (other.last_plane - other.first_plane)
        return min(max(plane, 0.0), float(other.planes - 1))


ADULT_POSITION_ATLAS = PositionAtlas(
    ALLEN_CCFV3_2022_ATLAS, ADULT_PLANES, ADULT_FIRST_PLANE, ADULT_LAST_PLANE
)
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
    # "W": the whole section; "L": the half on the left of the image; "R": the half on its right.
    hemisphere: str = "W"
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
    # Of a run in a project: what became of every section asked for, each as
    # {"section", "outcome": "done" | "skipped" | "failed" | "cancelled", "reason", "error"}.
    sections: list[dict[str, Any]] | None = None
    # Why a run could do nothing, as a code, and in a sentence that names no command; ``errors``
    # keep the wording of the command line.
    reason: str | None = None
    shown: str | None = None
