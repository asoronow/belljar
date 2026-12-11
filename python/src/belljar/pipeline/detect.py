"""Cell detection pipeline step.

Detects the cells of each channel of a section with YOLO over SAHI tiles and
screens them by area and eccentricity. Beside the cells of a section it
writes a picture of each channel with the boxes of its cells, as
`write_detection_pictures` describes.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

from belljar.detection.detector import (
    _prepare_for_detection,
    create_detection_model,
    detect_neurons,
    detection_planes,
    export_bboxes,
)
from belljar.io.atomic import write_whole
from belljar.io.detection_files import (
    detection_pictures,
    detection_pictures_of_the_other_layout,
    encode_detections,
)
from belljar.io.model_files import model_file
from belljar.io.verified_files import RegisteredFileError
from belljar.pipeline.base import PipelineStep
from belljar.pipeline.not_ready import cannot_run
from belljar.pipeline.params import DetectParams
from belljar.pipeline.progress import stage
from belljar.pipeline.shared_models import weights_key
from belljar.pipeline.step_settings import detection_in_force, detection_weights

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    from numpy.typing import NDArray
    from sahi.models.base import DetectionModel

    from belljar.config import DetectionConfig
    from belljar.pipeline.progress import Progress
    from belljar.pipeline.project_run import Planned, ProjectRun
    from belljar.pipeline.shared_models import HeldModel
    from belljar.types import DetectionResult, StepResult

logger = logging.getLogger(__name__)


def write_detection_pictures(
    stem: str, channels: Sequence[NDArray], results: Sequence[DetectionResult], folder: Path
) -> None:
    """Write each channel as the detector saw it, with the boxes of its cells drawn on it.

    A picture has the size of the image, its contrast equalised as it is
    for the model, and a red box two pixels wide around every cell that was
    kept. A channel without a cell has a picture too. The pictures an
    earlier run left of the section under the names of another number of
    channels are removed, so that every picture in the folder is of this
    run.

    Args:
        stem: The name of the section.
        channels: The planes the cells were detected in, in order.
        results: The cells of each of them, in the same order.
        folder: Where the pictures go, named as
            `belljar.io.detection_files.detection_pictures` tells.
    """
    pictures = detection_pictures(folder, stem, len(channels))
    for channel, result, picture in zip(channels, results, pictures, strict=True):
        export_bboxes(_prepare_for_detection(channel), result.boxes, picture)
    for left in detection_pictures_of_the_other_layout(folder, stem, len(channels)):
        left.unlink(missing_ok=True)


class DetectStep(PipelineStep[DetectParams]):
    """Detect cells/neurons in tissue images using YOLO + SAHI."""

    def detector(self, model_path: Path, config: DetectionConfig) -> DetectionModel:
        """Return the detection model of a weight file, from the holder of the step.

        Args:
            model_path: The weight file.
            config: The detection settings of the run.
        """
        # The confidence threshold is set in the model when it is made.
        return self.models.detector.model(
            (weights_key(model_path), config.confidence_threshold),
            lambda: create_detection_model(model_path, config),
        )

    def held_models(self) -> tuple[HeldModel[object], ...]:
        """Return the holder of the detection model."""
        return (self.models.detector,)

    def run_sections(
        self, progress: Progress, params: DetectParams, run: ProjectRun
    ) -> StepResult:
        """Detect the cells of each planned section, channel by channel.

        The cells of a section are written to its detections file, with a
        picture of each channel beside it.

        Raises:
            StepError: If the weight file of the detection model is not
                ready on this machine.
        """
        config = detection_in_force(self.config, run.project, params)
        name, given = detection_weights(self.config, run.project, params)
        try:
            model_path = model_file(name, self.config.models_dir, given)
        except RegisteredFileError as error:
            raise cannot_run(error) from error
        except FileNotFoundError as error:
            raise cannot_run(
                error, "The detection model is not ready on this machine.", "weights_missing"
            ) from error
        model = self.detector(model_path, config)
        folder = run.project.folder / "detections"

        def detect(planned: Planned) -> dict[str, Any]:
            channels = detection_planes(planned.inputs["image"])
            results = []
            for index, channel in enumerate(channels):
                if len(channels) > 1:
                    stage(f"Channel {index + 1} of {len(channels)}")
                results.append(detect_neurons(channel, model, config, channel_index=index))
            stage("Writing the picture")
            write_detection_pictures(planned.stem, channels, results, folder)
            write_whole(planned.output, encode_detections(results))
            return {"detections": sum(result.count for result in results)}

        run.each(progress, "Detecting in", detect)
        return run.result(output_path=folder)
