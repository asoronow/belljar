"""Cell detection pipeline step.

Runs YOLO + SAHI tiled detection on tissue images, with post-processing
(area filtering, statistical outlier removal, eccentricity filtering).
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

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
from belljar.pipeline.base import PipelineStep
from belljar.pipeline.params import DetectParams
from belljar.pipeline.progress import StepCancelled
from belljar.pipeline.shared_models import AUTOMATIC_DEVICE, weights_identity
from belljar.types import DetectionResult, StepResult

if TYPE_CHECKING:
    from belljar.pipeline.progress import Progress

logger = logging.getLogger(__name__)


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
        try:
            result = self._detect(progress, params)
        except StepCancelled:
            raise
        except BaseException:
            self.models.detector.release()
            raise
        if not result.success:
            self.models.detector.release()
        return result

    def _detect(self, progress: Progress, params: DetectParams) -> StepResult:
        input_dir = params.input_dir
        output_dir = params.output_dir
        output_dir.mkdir(parents=True, exist_ok=True)
        model_path = params.model_path
        save_visualizations = params.save_visualizations

        config = self.config.detection

        # The confidence threshold is set in the model when it is made.
        model = self.models.detector.model(
            (weights_identity(model_path), AUTOMATIC_DEVICE, config.confidence_threshold),
            lambda: create_detection_model(model_path, config),
        )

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
                img, index_order = load_image(file_path)

                # Handle multi-channel images
                if img.ndim == 3 and index_order == "C":
                    # Channel-first TIFF (z/c, y, x)
                    channels = [img[c] for c in range(img.shape[0])]
                elif img.ndim == 3 and index_order == "F":
                    # Channel-last (y, x, c) — typically BGR from cv2
                    channels = [img[:, :, c] for c in range(img.shape[2])]
                else:
                    channels = [img]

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
