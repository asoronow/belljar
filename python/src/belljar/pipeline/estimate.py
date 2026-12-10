"""Estimation pipeline step.

Runs the slice position estimator on a batch of tissue section images,
producing alignment parameters (AP position, angles, anchoring vectors)
for downstream registration.
"""

from __future__ import annotations

import json
import logging
from dataclasses import asdict
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any

import numpy as np

from belljar.estimation.model_manager import ensure_model
from belljar.estimation.postprocess import (
    enforce_orthogonality,
    integrate_angles,
    regularize_spacing,
)
from belljar.estimation.predictor import (
    load_model,
    predict_slice_position,
    predict_with_uncertainty,
)
from belljar.io.atomic import written_whole
from belljar.io.formats import list_images, read_image, section_stem
from belljar.io.project import SLICE_OF_SETTING
from belljar.pipeline.base import PipelineStep
from belljar.pipeline.params import EstimateParams, EstimateProjectParams, expect
from belljar.pipeline.progress import StepCancelled
from belljar.pipeline.project_run import estimate_file
from belljar.pipeline.shared_models import AUTOMATIC_DEVICE, weights_identity
from belljar.types import ADULT_POSITION_ATLAS, StepResult

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from belljar.pipeline.params import ProjectStepParams
    from belljar.pipeline.progress import Progress
    from belljar.pipeline.project_run import ProjectRun

logger = logging.getLogger(__name__)


def _json_default(obj: Any) -> Any:
    """JSON encoder for numpy types."""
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


def _alignments(predictions: list[dict[str, Any]], use_uncertainty: bool) -> list[dict[str, Any]]:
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

    alignments = []
    for pred in predictions:
        alignments.append({
            "section_name": pred["section_name"],
            "ap_position": pred["z_position"],
            "x_angle": pred["x_angle"],
            "y_angle": pred["y_angle"],
            "z_angle": 0.0,
            "region": "A",
            "hemisphere": "W",
            "linked": True,
            "anchoring_vectors": pred.get("anchoring_vectors"),
        })
        if "uncertainty" in pred:
            alignments[-1]["uncertainty"] = pred["uncertainty"]
    return alignments


def _table(
    alignments: list[dict[str, Any]],
    model_path: Path,
    estimation_config: Any,
    use_uncertainty: bool,
) -> dict[str, Any]:
    """What ``estimates.json`` holds of a set of sections."""
    return {
        "alignments": alignments,
        "positions_atlas": asdict(ADULT_POSITION_ATLAS),
        "metadata": {
            "total_sections": len(alignments),
            "model_path": str(model_path),
            "preprocessing": estimation_config.preprocessing,
            "uncertainty": use_uncertainty,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        },
    }


def _write_json(path: Path, content: dict[str, Any]) -> None:
    with written_whole(path) as part, open(part, "w") as f:
        json.dump(content, f, indent=2, default=_json_default)


class EstimateStep(PipelineStep[EstimateParams]):
    """Estimate slice positions and orientations for tissue sections."""

    @property
    def name(self) -> str:
        return "Estimate"

    def run(self, progress: Progress, params: EstimateParams) -> StepResult:
        """Estimate where every section lies.

        The estimator is taken from the holder of the step. A run that
        fails, by an error or by estimating no section, lets it go, and a
        run that was cancelled keeps it.
        """
        return self._keeping_model(lambda: self._estimate(progress, params))

    def run_in_project(
        self, progress: Progress, params: ProjectStepParams, run: ProjectRun
    ) -> StepResult:
        asked = expect(params, EstimateProjectParams)
        return self._keeping_model(lambda: self._estimate_in_project(progress, asked, run))

    def _keeping_model(self, work: Callable[[], StepResult]) -> StepResult:
        try:
            result = work()
        except StepCancelled:
            raise
        except BaseException:
            self.models.estimator.release()
            raise
        if not result.success:
            self.models.estimator.release()
        return result

    def _estimate(self, progress: Progress, params: EstimateParams) -> StepResult:
        input_dir = params.input_dir
        output_dir = params.output_dir
        output_dir.mkdir(parents=True, exist_ok=True)

        use_uncertainty = params.uncertainty

        try:
            model_path = ensure_model(
                model_path=params.model_path,
                gcs_uri=params.gcs_model_uri,
                models_dir=self.config.models_dir,
            )
        except FileNotFoundError as e:
            return StepResult(success=False, errors=[str(e)])

        # Load model
        estimation_config = self.config.estimation
        # The checkpoint is read into a model built with or without the layer that
        # makes the direction vectors orthogonal.
        model = self.models.estimator.model(
            (
                weights_identity(model_path),
                AUTOMATIC_DEVICE,
                estimation_config.orthogonalize_directions,
            ),
            lambda: load_model(model_path, estimation_config),
        )
        logger.info("Model loaded from %s", model_path)

        # List input images
        files = list_images(input_dir)
        if not files:
            return StepResult(
                success=False, errors=["No image files found in input directory"]
            )

        progress.report(0, len(files), "Starting estimation")

        # Run inference on each section
        predictions: list[dict[str, Any]] = []
        warnings: list[str] = []

        for i, img_path in enumerate(files):
            progress.raise_if_cancelled()
            progress.report(
                i, len(files), f"Estimating {img_path.stem}", section=section_stem(img_path)
            )
            try:
                image = read_image(img_path, grayscale=True)

                if use_uncertainty:
                    pred = predict_with_uncertainty(image, model, estimation_config)
                else:
                    pred = predict_slice_position(image, model, estimation_config)

                pred["section_name"] = img_path.stem
                predictions.append(pred)

            except Exception as e:
                warnings.append(f"Failed to estimate {img_path.stem}: {e}")
                logger.exception("Estimation failed for %s", img_path.stem)

        if not predictions:
            return StepResult(
                success=False,
                errors=["All estimations failed"],
                warnings=warnings,
            )

        alignments = _alignments(predictions, use_uncertainty)

        # Save output
        output_file = output_dir / "estimates.json"
        output_data = _table(alignments, model_path, estimation_config, use_uncertainty)
        _write_json(output_file, output_data)

        progress.report(len(files), len(files), "Done")

        return StepResult(
            success=True,
            output_path=str(output_file),
            metrics={
                "sections_estimated": len(predictions),
                "sections_total": len(files),
                "sections_failed": len(files) - len(predictions),
            },
            warnings=warnings,
        )

    def _estimate_in_project(
        self, progress: Progress, params: EstimateProjectParams, run: ProjectRun
    ) -> StepResult:
        try:
            model_path = ensure_model(
                model_path=params.model_path,
                gcs_uri=params.gcs_model_uri,
                models_dir=self.config.models_dir,
            )
        except FileNotFoundError as e:
            return run.cannot_run(e, str(e), "weights_missing")
        estimation_config = self.config.estimation
        model = self.models.estimator.model(
            (
                weights_identity(model_path),
                AUTOMATIC_DEVICE,
                estimation_config.orthogonalize_directions,
            ),
            lambda: load_model(model_path, estimation_config),
        )
        predict = predict_with_uncertainty if params.uncertainty else predict_slice_position

        predictions: list[dict[str, Any]] = []
        failures: dict[str, str] = {}
        total = len(run.planned)
        for index, planned in enumerate(run.planned):
            progress.raise_if_cancelled()
            progress.report(index, total, f"Estimating {planned.stem}", section=planned.stem)
            try:
                image = read_image(planned.inputs["image"], grayscale=True)
                pred = predict(image, model, estimation_config)
                pred["section_name"] = planned.stem
                predictions.append(pred)
            except Exception as e:
                failures[planned.stem] = f"The section could not be estimated: {e}"
                logger.exception("Estimation failed for %s", planned.stem)

        if not predictions:
            run.finish_together({}, failures)
            return run.result(success=False, errors=["All estimations failed"])

        alignments = _alignments(predictions, params.uncertainty)
        shown = SLICE_OF_SETTING[run.project.state.settings.hemispheres]
        for alignment in alignments:
            alignment["hemisphere"] = shown
        table = _table(alignments, model_path, estimation_config, params.uncertainty)
        output_file = run.project.folder / "estimates" / "estimates.json"
        output_file.parent.mkdir(parents=True, exist_ok=True)
        for alignment in alignments:
            _write_json(
                estimate_file(run.project, alignment["section_name"]),
                {"alignment": alignment, "positions_atlas": table["positions_atlas"]},
            )
        _write_json(output_file, table)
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
        return run.result(output_path=output_file)
