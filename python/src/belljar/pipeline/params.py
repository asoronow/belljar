"""Typed parameters for each pipeline step.

The CLI and the JSON-RPC server both build these models, so a request is
checked once, before a step runs, and every step reads validated fields
instead of raw keyword arguments.

A model also tells what on disk stands in the way of a run, through
:meth:`StepParams.input_errors`. Both checks are made here, and this module
imports none of the libraries the steps compute with, so that a form can be
checked without loading them.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal, TypeVar

from pydantic import BaseModel, ConfigDict, Field, ValidationInfo, field_validator

from belljar.types import PositionAtlas, SliceAlignment

PolaritySetting = Literal["auto", "fluorescence", "brightfield"]
"""How the images of a project show their tissue.

``"fluorescence"`` is bright tissue on a dark slide and ``"brightfield"`` dark
tissue on a bright one, the values of
:class:`belljar.imaging.polarity.Polarity`. ``"auto"`` leaves it to be decided
image by image, from the metadata of the file and its pixels.
"""

ColocalizationMethod = Literal["centroid_distance", "centroid_in_box", "iou"]
"""The rule by which a cell of one channel and a cell of another are the same cell.

:mod:`belljar.detection.colocalization` describes the three.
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
    """Base for step parameter models; unknown fields are an error."""

    model_config = ConfigDict(extra="forbid")

    def input_errors(self) -> list[str]:
        """Tell what stands in the way of a run that the types of the fields cannot.

        Returns:
            One message per input that is not there; none when the step can
            start.
        """
        return []


def _input_dir_errors(input_dir: Path) -> list[str]:
    if input_dir.is_dir():
        return []
    return [f"Input directory does not exist: {input_dir}"]


class MaxProjectionParams(StepParams):
    input_dir: Path
    output_dir: Path

    def input_errors(self) -> list[str]:
        return _input_dir_errors(self.input_dir)


class SharpenParams(StepParams):
    input_dir: Path
    output_dir: Path
    equalize: bool = False
    radius: float = 3.0
    amount: float = 2.0

    def input_errors(self) -> list[str]:
        return _input_dir_errors(self.input_dir)


class EstimateParams(StepParams):
    input_dir: Path
    output_dir: Path
    model_path: Path | None = None
    gcs_model_uri: str | None = None
    uncertainty: bool = False
    hemisphere: Literal["W", "L", "R"] = "W"

    def input_errors(self) -> list[str]:
        errors = _input_dir_errors(self.input_dir)
        # A model given explicitly must exist; otherwise the cache or GCS is tried at run time.
        if self.model_path is not None and not self.model_path.exists():
            errors.append(f"Model file not found: {self.model_path}")
        return errors


class AlignParams(StepParams):
    """What the align step is asked for.

    Attributes:
        input_dir: Directory of the section images.
        output_dir: Where the files of the sections are written.
        alignments: Where each section lies.
        positions_atlas: The atlas whose planes the positions of
            ``alignments`` count. Alignments that name none are in the planes
            of the atlas of the run when the run is for an adult, whatever
            that atlas is, and in those of
            ``belljar.types.ADULT_POSITION_ATLAS`` when the run is for a
            young age range. When the step aligns to an atlas whose brain
            lies between other planes it converts each position, as
            :meth:`belljar.types.PositionAtlas.plane_in` does.
        polarity: How the images show their tissue.
        pixel_size_um: Size in micrometres of one pixel of the images, when
            it is known. The label file of each section then states it;
            nothing else of the step depends on it.
    """

    input_dir: Path
    output_dir: Path
    alignments: list[SliceAlignment]
    positions_atlas: PositionAtlas | None = None
    polarity: PolaritySetting = "auto"
    pixel_size_um: float | None = Field(default=None, gt=0, allow_inf_nan=False)

    def input_errors(self) -> list[str]:
        errors = _input_dir_errors(self.input_dir)
        if not self.alignments:
            errors.append("alignments list is empty")
        return errors


class DetectParams(StepParams):
    input_dir: Path
    output_dir: Path
    model_path: Path
    save_visualizations: bool = True

    def input_errors(self) -> list[str]:
        errors = _input_dir_errors(self.input_dir)
        if not self.model_path.is_file():
            errors.append(f"Model file does not exist: {self.model_path}")
        return errors


class _CountOptions(StepParams):
    """How cells are counted, wherever the files of the sections are."""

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


class CountParams(_CountOptions):
    """What the count step is asked for.

    Attributes:
        predictions_dir: Directory of the prediction files, one per section.
        annotations_dir: Directory of the annotation files of the same
            sections.
        output_dir: Where the tables are written.
        pixel_size_um: Size in micrometres of one pixel of the images the
            cells were detected on.
        include_layers: Whether layers are counted as regions of their own
            or as part of the area above them.
        colocalization_method: The rule by which cells of two channels are
            the same cell.
        colocalization_threshold: The threshold of that rule: micrometres for
            ``centroid_distance``, a share from ``IOU_THRESHOLD_FLOOR`` to
            below 1 for ``iou``. None takes the one of
            ``COLOCALIZATION_THRESHOLDS``; ``centroid_in_box`` has none.
    """

    predictions_dir: Path
    annotations_dir: Path
    output_dir: Path
    pixel_size_um: float = Field(gt=0, allow_inf_nan=False)

    def input_errors(self) -> list[str]:
        errors: list[str] = []
        if not self.predictions_dir.is_dir():
            errors.append(f"Predictions directory does not exist: {self.predictions_dir}")
        if not self.annotations_dir.is_dir():
            errors.append(f"Annotations directory does not exist: {self.annotations_dir}")
        return errors


class CollateParams(StepParams):
    """What the collate step is asked for.

    Attributes:
        input_csv: The count file to collate, or several of them.
        output_dir: Where the table is written.
        include_layers: Whether layers keep rows of their own.
    """

    input_csv: Path | list[Path]
    output_dir: Path
    include_layers: bool = False

    @property
    def input_csvs(self) -> list[Path]:
        """The count files, in the order given."""
        return self.input_csv if isinstance(self.input_csv, list) else [self.input_csv]

    def input_errors(self) -> list[str]:
        if not self.input_csvs:
            return ["No input CSV was given"]
        return [
            f"Input CSV does not exist: {path}" for path in self.input_csvs if not path.is_file()
        ]


class ProjectStepParams(StepParams):
    """What a step run in a project is asked for.

    Attributes:
        project: The folder of the project.
        sections: The stems of the sections to run the step for; every
            section of the project when None.
        force: Whether a section is done again though the project says it is
            done as it would be done now.
    """

    project: Path
    sections: list[str] | None = None
    force: bool = False


class MaxProjectionProjectParams(ProjectStepParams):
    pass


class SharpenProjectParams(ProjectStepParams):
    equalize: bool = False
    radius: float = 3.0
    amount: float = 2.0


class _WholeProjectParams(ProjectStepParams):
    """What a step that works on all sections of a project together is asked for.

    Its table holds every section, so it is never run for some of them.
    """

    @field_validator("sections")
    @classmethod
    def _no_sections(cls, sections: list[str] | None) -> None:
        if sections is not None:
            raise ValueError("this step runs for the whole project and takes no sections")


class EstimateProjectParams(_WholeProjectParams):
    """What the estimate step is asked for in a project.

    Attributes:
        discard_edits: Whether the positions a review corrected are replaced
            by estimates too. They are kept when False.
    """

    model_path: Path | None = None
    gcs_model_uri: str | None = None
    uncertainty: bool = False
    discard_edits: bool = False


class AlignProjectParams(ProjectStepParams):
    """What the align step is asked for in a project.

    Attributes:
        alignments: Where sections lie, each named by its stem. A section
            without one is placed where the estimate step put it.
        positions_atlas: As in :class:`AlignParams`.
        polarity: How the images show their tissue; what the project states
            when None.
    """

    alignments: list[SliceAlignment] | None = None
    positions_atlas: PositionAtlas | None = None
    polarity: PolaritySetting | None = None


class DetectProjectParams(ProjectStepParams):
    """What the detect step is asked for in a project.

    Attributes:
        model_path: The weights of the detection model; the file the
            settings name in the models folder when None.
    """

    model_path: Path | None = None


class CountProjectParams(_WholeProjectParams, _CountOptions):
    """What the count step is asked for in a project.

    Attributes:
        pixel_size_um: Size of a pixel in micrometres; what the project
            states when None.
    """

    pixel_size_um: float | None = Field(default=None, gt=0, allow_inf_nan=False)


class CollateProjectParams(ProjectStepParams):
    include_layers: bool = False


_Asked = TypeVar("_Asked", bound=ProjectStepParams)


def expect(params: ProjectStepParams, model: type[_Asked]) -> _Asked:
    """Return ``params`` as the model a step takes in a project.

    Raises:
        TypeError: If they are of another model.
    """
    if not isinstance(params, model):
        raise TypeError(f"{type(params).__name__} given where {model.__name__} is taken")
    return params
