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
from typing import Literal

from pydantic import BaseModel, ConfigDict

from belljar.types import SliceAlignment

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

    def input_errors(self) -> list[str]:
        errors = _input_dir_errors(self.input_dir)
        # A model given explicitly must exist; otherwise the cache or GCS is tried at run time.
        if self.model_path is not None and not self.model_path.exists():
            errors.append(f"Model file not found: {self.model_path}")
        return errors


class AlignParams(StepParams):
    input_dir: Path
    output_dir: Path
    alignments: list[SliceAlignment]
    polarity: PolaritySetting = "auto"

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


class CountParams(StepParams):
    predictions_dir: Path
    annotations_dir: Path
    output_dir: Path
    include_layers: bool = False

    def input_errors(self) -> list[str]:
        errors: list[str] = []
        if not self.predictions_dir.is_dir():
            errors.append(f"Predictions directory does not exist: {self.predictions_dir}")
        if not self.annotations_dir.is_dir():
            errors.append(f"Annotations directory does not exist: {self.annotations_dir}")
        return errors


class CollateParams(StepParams):
    input_csv: Path
    output_dir: Path
    include_layers: bool = False

    def input_errors(self) -> list[str]:
        if self.input_csv.is_file():
            return []
        return [f"Input CSV does not exist: {self.input_csv}"]
