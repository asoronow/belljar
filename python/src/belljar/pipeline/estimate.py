"""Estimation pipeline step.

Predicts where each section of a project lies in the atlas, smooths the
positions and angles across the sections, and writes them through
`belljar.io.positions` for the align step.
"""

from __future__ import annotations

import logging
from dataclasses import asdict
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any

import numpy as np

from belljar.estimation.postprocess import (
    enforce_orthogonality,
    integrate_angles,
    regularize_spacing,
)
from belljar.estimation.predictor import (
    FIRST_VERSION_PREPROCESSING,
    is_first_version,
    load_model,
    predict_slice_position,
    predict_with_uncertainty,
    read_as_first_version,
)
from belljar.io.formats import read_image
from belljar.io.model_files import PREDICTOR, model_file
from belljar.io.positions import edited_alignments, write_estimates
from belljar.io.project import SLICE_OF_SETTING
from belljar.io.verified_files import RegisteredFileError
from belljar.pipeline.base import PipelineStep
from belljar.pipeline.not_ready import cannot_run
from belljar.pipeline.params import EstimateParams
from belljar.pipeline.shared_models import weights_key
from belljar.types import ADULT_POSITION_ATLAS

if TYPE_CHECKING:
    from pathlib import Path

    from torch import nn

    from belljar.pipeline.progress import Progress
    from belljar.pipeline.project_run import ProjectRun
    from belljar.pipeline.shared_models import HeldModel
    from belljar.types import StepResult

logger = logging.getLogger(__name__)


def json_default(obj: Any) -> Any:
    """Convert a numpy value to what JSON can hold."""
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def _direction_uncertainty(per_output_std: list[float]) -> float:
    """Collapse per-output MC std into one scalar for angle smoothing.

    Angles derive from the u and v direction vectors (outputs 3..8), so the
    origin components are excluded. A 3-output legacy model has no direction
    vectors; its angle outputs (1..2) are used instead.
    """
    std = np.asarray(per_output_std, dtype=np.float64)
    if std.size == 9:
        return float(std[3:].mean())
    if std.size == 3:
        return float(std[1:].mean())
    raise ValueError(f"Expected 9 or 3 model outputs, got {std.size}")


def _alignments(
    predictions: list[dict[str, Any]], use_uncertainty: bool, hemisphere: str = "W"
) -> list[dict[str, Any]]:
    """Smooth the predictions of a set of sections and state each as an alignment.

    The predictions are in physical units; their angles are smoothed, their
    spacing made regular, and their vectors orthogonal.
    """
    angle_uncertainties = None
    if use_uncertainty:
        angle_uncertainties = [
            _direction_uncertainty(pred["uncertainty"]) for pred in predictions
        ]
    predictions = integrate_angles(predictions, uncertainties=angle_uncertainties)
    predictions = regularize_spacing(predictions, method="ransac")
    predictions = enforce_orthogonality(predictions)

    return _stated(predictions, hemisphere)


def _alignments_as_first_version(
    predictions: list[dict[str, Any]], hemisphere: str
) -> list[dict[str, Any]]:
    """Return the alignments the first version made of what its estimator said.

    As ``predict_sample_slices`` of ``py/map.py`` does: every section keeps
    the plane predicted for it, and all are given the mean of the angles.
    Nothing is ordered, spaced or smoothed.
    """
    x_angle = float(np.mean([pred["x_angle"] for pred in predictions]))
    y_angle = float(np.mean([pred["y_angle"] for pred in predictions]))
    return _stated(
        [{**pred, "x_angle": x_angle, "y_angle": y_angle} for pred in predictions], hemisphere
    )


def _stated(predictions: list[dict[str, Any]], hemisphere: str) -> list[dict[str, Any]]:
    alignments = []
    for pred in predictions:
        alignments.append({
            "section_name": pred["section_name"],
            "ap_position": pred["z_position"],
            "x_angle": pred["x_angle"],
            "y_angle": pred["y_angle"],
            "z_angle": 0.0,
            "region": "A",
            "hemisphere": hemisphere,
            "linked": True,
            "anchoring_vectors": pred.get("anchoring_vectors"),
        })
        if "uncertainty" in pred:
            alignments[-1]["uncertainty"] = pred["uncertainty"]
    return alignments


def estimator_image(model: Any, path: Path) -> Any:
    """Read the image of a section as the estimator ``model`` was trained to take it."""
    if is_first_version(model):
        return read_as_first_version(path)
    return read_image(path, grayscale=True)


def alignments_of(
    model: Any, predictions: list[dict[str, Any]], use_uncertainty: bool, hemisphere: str
) -> list[dict[str, Any]]:
    """State the predictions of a set of sections as alignments, the way ``model`` has them made.

    Args:
        model: The estimator that predicted.
        predictions: What it predicted, each with its ``section_name``.
        use_uncertainty: Whether the predictions carry a spread, which then
            weighs the smoothing of the angles.
        hemisphere: What the sections hold: ``"W"``, ``"L"`` or ``"R"``.

    Returns:
        One alignment per prediction, as the fields of
        `belljar.types.SliceAlignment`.
    """
    if is_first_version(model):
        return _alignments_as_first_version(predictions, hemisphere)
    return _alignments(predictions, use_uncertainty, hemisphere)


def _preprocessing_of(model: Any, estimation_config: Any) -> str:
    if is_first_version(model):
        return FIRST_VERSION_PREPROCESSING
    return str(estimation_config.preprocessing)


def estimates_metadata(
    model: Any, model_path: Path, estimation_config: Any, uncertainty: bool, total: int
) -> dict[str, Any]:
    """Return what a table of estimates says of how its positions were made.

    Args:
        model: The estimator that predicted.
        model_path: The weight file it was loaded from.
        estimation_config: The settings of the estimation.
        uncertainty: Whether each position was predicted with its spread.
        total: The number of sections in the table.
    """
    return {
        "total_sections": total,
        "model_path": str(model_path),
        "preprocessing": _preprocessing_of(model, estimation_config),
        "uncertainty": uncertainty,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }


class EstimateStep(PipelineStep[EstimateParams]):
    """Estimate slice positions and orientations for tissue sections."""

    def held_models(self) -> tuple[HeldModel[object], ...]:
        """Return the holder of the estimator."""
        return (self.models.estimator,)

    def estimator(self, model_path: Path) -> nn.Module:
        """Return the estimator of a weight file, from the holder of the step."""
        estimation_config = self.config.estimation
        # The checkpoint is read into a model built with or without the layer that makes the
        # direction vectors orthogonal.
        return self.models.estimator.model(
            (weights_key(model_path), estimation_config.orthogonalize_directions),
            lambda: load_model(model_path, estimation_config),
        )

    def run_sections(
        self, progress: Progress, params: EstimateParams, run: ProjectRun
    ) -> StepResult:
        """Predict where the planned sections lie and write their positions as one table.

        A section that cannot be estimated is marked failed and the others
        go on. A position a person accepted is kept in place of the one
        predicted, and the result names the sections it is kept for.

        Raises:
            StepError: If the weight file of the estimator is not ready on
                this machine.
        """
        try:
            model_path = model_file(PREDICTOR.file_name, self.config.models_dir, params.model_path)
        except (FileNotFoundError, RegisteredFileError) as error:
            raise cannot_run(error, reason="weights_missing") from error
        estimation_config = self.config.estimation
        model = self.estimator(model_path)
        predict = predict_with_uncertainty if params.uncertainty else predict_slice_position

        predictions: list[dict[str, Any]] = []
        failures: dict[str, str] = {}
        total = len(run.planned)
        for index, planned in enumerate(run.planned):
            progress.raise_if_cancelled()
            progress.report(index, total, f"Estimating {planned.stem}", section=planned.stem)
            try:
                image = estimator_image(model, planned.inputs["image"])
                pred = predict(image, model, estimation_config)
                pred["section_name"] = planned.stem
                predictions.append(pred)
            except Exception:
                failures[planned.stem] = "The section could not be estimated."
                logger.exception("Estimation failed for %s", planned.stem)

        if not predictions:
            run.finish_together({}, failures)
            return run.result(success=False, errors=["All estimations failed"])

        shown = SLICE_OF_SETTING[run.project.state.settings.hemispheres]
        alignments = alignments_of(model, predictions, params.uncertainty, shown)
        edited = edited_alignments(run.project)
        kept = [a["section_name"] for a in alignments if a["section_name"] in edited]
        alignments = [{**edited.get(a["section_name"], a), "hemisphere": shown} for a in alignments]
        output_file = write_estimates(
            run.project,
            alignments,
            asdict(ADULT_POSITION_ATLAS),
            estimates_metadata(
                model, model_path, estimation_config, params.uncertainty, len(alignments)
            ),
            default=json_default,
        )
        run.finish_together(
            {
                alignment["section_name"]: {
                    name: float(alignment[name]) for name in ("ap_position", "x_angle", "y_angle")
                }
                for alignment in alignments
            },
            failures,
        )
        progress.report(total, total, "Done")
        return run.result(
            output_path=output_file,
            metrics={"positions_kept": len(kept)},
            warnings=[
                f"{len(kept)} accepted {'position is' if len(kept) == 1 else 'positions are'} "
                f"kept: {', '.join(kept)}"
            ]
            if kept
            else [],
        )
