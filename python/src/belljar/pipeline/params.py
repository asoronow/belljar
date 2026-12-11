"""What each pipeline step is asked for.

The command line and the JSON-RPC server both build these models, so a
request is checked once, before a step runs. This module imports none of the
libraries the steps compute with, so that a request can be checked without
loading them.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationInfo, field_validator

from belljar.types import PositionAtlas, SliceAlignment

PolaritySetting = Literal["auto", "fluorescence", "brightfield"]
"""How the images of a project show their tissue.

``"fluorescence"`` is bright tissue on a dark slide and ``"brightfield"`` dark
tissue on a bright one, the values of
`belljar.imaging.polarity.Polarity`. ``"auto"`` leaves it to be decided
image by image, from its pixels.
"""

ColocalizationMethod = Literal["centroid_distance", "centroid_in_box", "iou"]
"""The rule by which a cell of one channel and a cell of another are the same cell.

`belljar.detection.colocalization` describes the three.
"""

COLOCALIZATION_THRESHOLDS: dict[ColocalizationMethod, float] = {
    "centroid_distance": 10.0,
    "iou": 0.5,
}
"""The threshold of each rule that has one, when a request gives none.

Micrometres between the centres for ``centroid_distance``; the overlap of the
boxes over the area both cover for ``iou``, which earlier versions fixed at
this value. That overlap says nothing of a distance without the size of the
boxes, so the distance is not derived from it.
"""

IOU_THRESHOLD_FLOOR = 0.05
"""The smallest ``iou`` threshold a request may give."""


class StepParams(BaseModel):
    """What a step is asked for; an unknown field is an error.

    Attributes:
        project: The folder of the project.
        sections: The stems of the sections to run the step for; every
            section of the project when None.
        force: Whether a section is done again though the project says it is
            done as it would be done now.
    """

    model_config = ConfigDict(extra="forbid")

    project: Path
    sections: list[str] | None = None
    force: bool = False


class _WholeProjectParams(StepParams):
    """What a step that works on all sections of a project together is asked for.

    Its table holds every section, so it is never run for some of them.
    """

    @field_validator("sections")
    @classmethod
    def _no_sections(cls, sections: list[str] | None) -> None:
        if sections is not None:
            raise ValueError("this step runs for the whole project and takes no sections")


class MaxProjectionParams(StepParams):
    """What the max projection step is asked for."""


class SharpenParams(StepParams):
    """What the sharpen step is asked for.

    Attributes:
        equalize: Whether the contrast is equalised tile by tile first.
        radius: Radius of the unsharp mask, in pixels.
        amount: How strongly the unsharp mask is applied.
    """

    equalize: bool = True
    radius: float = 3.0
    amount: float = 2.0


class EstimateParams(_WholeProjectParams):
    """What the estimate step is asked for.

    Attributes:
        model_path: The weights of the estimator; the registered file in
            the models folder when None.
        uncertainty: Whether each position is predicted several times with
            dropout and the spread kept with it.
    """

    model_path: Path | None = None
    uncertainty: bool = False


class AlignParams(StepParams):
    """What the align step is asked for.

    Attributes:
        alignments: Where sections lie, each named by its stem. A section
            without one is placed where the estimate step put it.
        positions_atlas: The atlas whose planes the positions of
            ``alignments`` count. Alignments that name none are in the planes
            of the atlas of the run when the run is for an adult, whatever
            that atlas is, and in those of
            ``belljar.types.ADULT_POSITION_ATLAS`` when the run is for a
            young age range. When the step aligns to an atlas whose brain
            lies between other planes it converts each position, as
            `belljar.types.PositionAtlas.plane_in` does.
        polarity: How the images show their tissue; what the project states
            when None.
    """

    alignments: list[SliceAlignment] | None = None
    positions_atlas: PositionAtlas | None = None
    polarity: PolaritySetting | None = None


class DetectParams(StepParams):
    """What the detect step is asked for.

    Attributes:
        model_path: The weights of the detection model; the file the
            settings name in the models folder when None.
    """

    model_path: Path | None = None


class CountOptions(BaseModel):
    """How cells are counted, wherever the files of the sections are.

    Attributes:
        include_layers: Whether layers are counted as regions of their own
            or as part of the area above them.
        colocalization_method: The rule by which cells of two channels are
            the same cell.
        colocalization_threshold: The threshold of that rule: micrometres for
            ``centroid_distance``, a share from ``IOU_THRESHOLD_FLOOR`` to
            below 1 for ``iou``. None takes the one of
            ``COLOCALIZATION_THRESHOLDS``; ``centroid_in_box`` has none.
    """

    model_config = ConfigDict(extra="forbid")

    include_layers: bool = False
    colocalization_method: ColocalizationMethod = "centroid_distance"
    colocalization_threshold: float | None = Field(
        default=None,
        gt=0,
        allow_inf_nan=False,
        description=(
            "Micrometres between the centres for centroid_distance. For iou the overlap of "
            f"the boxes over the area both cover, from {IOU_THRESHOLD_FLOOR} to below 1, "
            "since a smaller one makes nearly every pair of boxes a candidate. Not given for "
            "centroid_in_box."
        ),
    )

    @field_validator("colocalization_threshold")
    @classmethod
    def _threshold_fits_the_method(
        cls, threshold: float | None, info: ValidationInfo
    ) -> float | None:
        method = info.data.get("colocalization_method")
        if threshold is None:
            return None
        if method == "centroid_in_box":
            raise ValueError("centroid_in_box has no threshold")
        if method == "iou" and not IOU_THRESHOLD_FLOOR <= threshold < 1:
            raise ValueError(f"an iou threshold is from {IOU_THRESHOLD_FLOOR} to below 1")
        return threshold

    @property
    def colocalization_threshold_in_use(self) -> float | None:
        """The threshold given, or the one the rule has without; None for a rule with none."""
        if self.colocalization_threshold is not None:
            return self.colocalization_threshold
        return COLOCALIZATION_THRESHOLDS.get(self.colocalization_method)


# The options come first among the bases so that their fields follow those of the project.
class CountParams(CountOptions, _WholeProjectParams):
    """What the count step is asked for.

    The options of the count are those of `CountOptions`.

    Attributes:
        pixel_size_um: Size in micrometres of one pixel of the alignment
            images; what the project states when None.
    """

    pixel_size_um: float | None = Field(default=None, gt=0, allow_inf_nan=False)
