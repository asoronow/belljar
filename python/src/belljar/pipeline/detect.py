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
from belljar.io.atomic import write_whole
from belljar.io.detection_files import encode_detections
from belljar.io.model_files import model_file
from belljar.io.verified_files import RegisteredFileError
from belljar.pipeline.base import PipelineStep
from belljar.pipeline.not_ready import cannot_run
from belljar.pipeline.params import DetectParams
from belljar.pipeline.progress import stage
from belljar.pipeline.shared_models import weights_key

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    from numpy.typing import NDArray
    from sahi.models.base import DetectionModel

    from belljar.pipeline.progress import Progress
    from belljar.pipeline.project_run import Planned, ProjectRun
    from belljar.pipeline.shared_models import HeldModel
    from belljar.types import DetectionResult, StepResult

logger = logging.getLogger(__name__)


def _channels(path: Path) -> list[NDArray]:
    """Read an image as the planes cells are detected on, one per channel."""
    img, index_order = load_image(path)
    if img.ndim == 3 and index_order == "C":
        return [img[c] for c in range(img.shape[0])]
    if img.ndim == 3 and index_order == "F":
        return [img[:, :, c] for c in range(img.shape[2])]
    return [img]


def write_detection_pictures(
    image: Path, results: Sequence[DetectionResult], folder: Path
) -> None:
    """Write the image of each channel with the boxes of its cells drawn on it.

    Args:
        image: The image the cells were detected in.
        results: The cells of each of its channels, in order.
        folder: Where ``<stem>_ch<channel>_detections.png`` is written for
            each channel that has a cell.
    """
    channels = _channels(image)
    for index, result in enumerate(results):
        if result.boxes:
            picture = folder / f"{image.stem}_ch{index}_detections.png"
            export_bboxes(_prepare_for_detection(channels[index]), result.boxes, picture)


class DetectStep(PipelineStep[DetectParams]):
    """Detect cells/neurons in tissue images using YOLO + SAHI."""

    def _model(self, model_path: Path) -> DetectionModel:
        """The detection model of a weight file, from the holder of the step."""
        config = self.config.detection
        # The confidence threshold is set in the model when it is made.
        return self.models.detector.model(
            (weights_key(model_path), config.confidence_threshold),
            lambda: create_detection_model(model_path, config),
        )

    def held_models(self) -> tuple[HeldModel[object], ...]:
        return (self.models.detector,)

    def run_sections(
        self, progress: Progress, params: DetectParams, run: ProjectRun
    ) -> StepResult:
        config = self.config.detection
        try:
            model_path = model_file(config.model_name, self.config.models_dir, params.model_path)
        except RegisteredFileError as error:
            raise cannot_run(error) from error
        except FileNotFoundError as error:
            raise cannot_run(
                error, "The detection model is not ready on this machine.", "weights_missing"
            ) from error
        model = self._model(model_path)

        def detect(planned: Planned) -> dict[str, Any]:
            channels = _channels(planned.inputs["image"])
            results = []
            for index, channel in enumerate(channels):
                if len(channels) > 1:
                    stage(f"Channel {index + 1} of {len(channels)}")
                results.append(detect_neurons(channel, model, config, channel_index=index))
            write_whole(planned.output, encode_detections(results))
            return {"detections": sum(result.count for result in results)}

        run.each(progress, "Detecting in", detect)
        return run.result(output_path=run.project.folder / "detections")
