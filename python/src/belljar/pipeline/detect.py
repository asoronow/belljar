"""Cell detection pipeline step.

Runs YOLO + SAHI tiled detection on tissue images, with post-processing
(area filtering, statistical outlier removal, eccentricity filtering).
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

from belljar.detection.detector import (
    _prepare_for_detection,
    create_detection_model,
    detect_neurons,
    export_bboxes,
    load_image,
)
from belljar.io.atomic import written_whole
from belljar.io.detection_files import DETECTIONS_EXTENSION, encode_detections
from belljar.io.formats import list_images, section_stem
from belljar.io.model_files import model_file
from belljar.io.verified_files import RegisteredFileError
from belljar.pipeline.base import PipelineStep
from belljar.pipeline.params import DetectParams, DetectProjectParams, expect
from belljar.pipeline.progress import StepCancelled, stage
from belljar.pipeline.shared_models import AUTOMATIC_DEVICE, weights_identity
from belljar.types import DetectionResult, StepResult

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from numpy.typing import NDArray
    from sahi.models.base import DetectionModel

    from belljar.pipeline.params import ProjectStepParams
    from belljar.pipeline.progress import Progress
    from belljar.pipeline.project_run import Planned, ProjectRun

logger = logging.getLogger(__name__)


def _channels(path: Path) -> list[NDArray]:
    """Read an image as the planes cells are detected on, one per channel."""
    img, index_order = load_image(path)
    if img.ndim == 3 and index_order == "C":
        return [img[c] for c in range(img.shape[0])]
    if img.ndim == 3 and index_order == "F":
        return [img[:, :, c] for c in range(img.shape[2])]
    return [img]


class DetectStep(PipelineStep[DetectParams]):
    """Detect cells/neurons in tissue images using YOLO + SAHI."""

    @property
    def name(self) -> str:
        return "Detect"

    def run(self, progress: Progress, params: DetectParams) -> StepResult:
        """Detect the cells of every image.

        The detection model is taken from the holder of the step. A run that
        fails, by an error or by detecting in no image, lets it go, and a
        run that was cancelled keeps it.
        """
        return self._keeping_model(lambda: self._detect(progress, params))

    def _keeping_model(self, work: Callable[[], StepResult]) -> StepResult:
        try:
            result = work()
        except StepCancelled:
            raise
        except BaseException:
            self.models.detector.release()
            raise
        if not result.success:
            self.models.detector.release()
        return result

    def _model(self, model_path: Path) -> DetectionModel:
        """The detection model of a weight file, from the holder of the step."""
        config = self.config.detection
        # The confidence threshold is set in the model when it is made.
        return self.models.detector.model(
            (weights_identity(model_path), AUTOMATIC_DEVICE, config.confidence_threshold),
            lambda: create_detection_model(model_path, config),
        )

    def _detect(self, progress: Progress, params: DetectParams) -> StepResult:
        input_dir = params.input_dir
        output_dir = params.output_dir
        output_dir.mkdir(parents=True, exist_ok=True)
        model_path = params.model_path
        save_visualizations = params.save_visualizations

        config = self.config.detection

        model = self._model(model_path)

        files = list_images(input_dir)
        if not files:
            return StepResult(
                success=False,
                errors=["No supported image files found in input directory"],
            )

        warnings: list[str] = []
        total_detections = 0
        processed = 0

        for i, file_path in enumerate(files):
            progress.raise_if_cancelled()
            progress.report(
                i, len(files), f"Detecting in {file_path.name}", section=section_stem(file_path)
            )
            try:
                channels = _channels(file_path)

                channel_results: list[DetectionResult] = []
                for ch_idx, channel_img in enumerate(channels):
                    result = detect_neurons(channel_img, model, config, channel_index=ch_idx)
                    channel_results.append(result)
                    total_detections += result.count

                # Save results
                detections_path = output_dir / f"{file_path.stem}.{DETECTIONS_EXTENSION}"
                with written_whole(detections_path) as part:
                    part.write_bytes(encode_detections(channel_results))

                # Optionally save visualization
                if save_visualizations and channel_results:
                    for ch_idx, result in enumerate(channel_results):
                        if result.boxes:
                            vis_img = _prepare_for_detection(channels[ch_idx])
                            vis_path = output_dir / f"{file_path.stem}_ch{ch_idx}_detections.png"
                            export_bboxes(vis_img, result.boxes, vis_path)

                processed += 1

            except Exception as e:
                warnings.append(f"Failed to process {file_path.name}: {e}")
                logger.exception("Detection failed for %s", file_path.name)

        progress.report(len(files), len(files), "Done")

        return StepResult(
            success=processed > 0,
            output_path=str(output_dir),
            metrics={
                "files_processed": processed,
                "files_total": len(files),
                "total_detections": total_detections,
            },
            warnings=warnings,
        )

    def run_in_project(
        self, progress: Progress, params: ProjectStepParams, run: ProjectRun
    ) -> StepResult:
        """Detect the cells of the planned sections, with the model as :meth:`run` keeps it."""
        asked = expect(params, DetectProjectParams)
        return self._keeping_model(lambda: self._detect_in_project(progress, asked, run))

    def _detect_in_project(
        self, progress: Progress, asked: DetectProjectParams, run: ProjectRun
    ) -> StepResult:
        config = self.config.detection
        try:
            model_path = model_file(config.model_name, self.config.models_dir, asked.model_path)
        except RegisteredFileError as error:
            return run.cannot_run(error, str(error))
        except FileNotFoundError as error:
            return run.cannot_run(
                None,
                str(error),
                "weights_missing",
                "The detection model is not ready on this machine.",
            )
        model = self._model(model_path)

        def detect(planned: Planned) -> dict[str, Any]:
            channels = _channels(planned.inputs["image"])
            results = []
            for index, channel in enumerate(channels):
                if len(channels) > 1:
                    stage(f"Channel {index + 1} of {len(channels)}")
                results.append(detect_neurons(channel, model, config, channel_index=index))
            with written_whole(planned.output) as part:
                part.write_bytes(encode_detections(results))
            return {"detections": sum(result.count for result in results)}

        run.each(progress, "Detecting in", detect)
        return run.result(output_path=run.project.folder / "detections")
