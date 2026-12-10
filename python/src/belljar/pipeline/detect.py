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
from belljar.pipeline.base import PipelineStep
from belljar.pipeline.params import DetectParams, DetectProjectParams, expect
from belljar.pipeline.project_run import detection_model
from belljar.types import DetectionResult, StepResult

if TYPE_CHECKING:
    from pathlib import Path

    from numpy.typing import NDArray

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
        input_dir = params.input_dir
        output_dir = params.output_dir
        output_dir.mkdir(parents=True, exist_ok=True)
        model_path = params.model_path
        save_visualizations = params.save_visualizations

        config = self.config.detection

        # Load model once
        model = create_detection_model(model_path, config)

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
        asked = expect(params, DetectProjectParams)
        config = self.config.detection
        model_path = detection_model(self.config, asked)
        if not model_path.is_file():
            return run.cannot_run(
                None,
                f"Detection model not found: {model_path}",
                "weights_missing",
                "The detection model is not ready on this machine.",
            )
        model = create_detection_model(model_path, config)

        def detect(planned: Planned) -> dict[str, Any]:
            results = [
                detect_neurons(channel, model, config, channel_index=index)
                for index, channel in enumerate(_channels(planned.inputs["image"]))
            ]
            with written_whole(planned.output) as part:
                part.write_bytes(encode_detections(results))
            return {"detections": sum(result.count for result in results)}

        run.each(progress, "Detecting in", detect)
        return run.result(output_path=run.project.folder / "detections")
