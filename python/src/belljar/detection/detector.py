"""Cell detection on section images with a YOLO model run tile by tile through SAHI."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

import cv2
import numpy as np
from sahi import AutoDetectionModel
from sahi.postprocess.backends import set_postprocess_backend
from sahi.predict import get_sliced_prediction
from skimage.exposure import equalize_adapthist

from belljar.detection.screening import ECCENTRICITY_FILTER_VERSION, screen_predictions
from belljar.device import preferred_device
from belljar.io.atomic import write_whole
from belljar.io.formats import is_tiff, to_uint8_by_depth
from belljar.io.tiff_files import read_tiff
from belljar.pipeline.progress import may_stop
from belljar.types import DetectionResult

if TYPE_CHECKING:
    from pathlib import Path

    from numpy.typing import NDArray
    from sahi.models.base import DetectionModel

    from belljar.config import DetectionConfig

logger = logging.getLogger(__name__)

# Left to itself sahi merges on the GPU where there is one and on the CPU elsewhere; one
# backend keeps the merged boxes the same on every machine.
set_postprocess_backend("numpy")


def _prepare_for_detection(img: NDArray) -> NDArray:
    """Apply CLAHE and convert to BGR for YOLO input."""
    img = to_uint8_by_depth(img)
    img = equalize_adapthist(img, clip_limit=0.01)
    img = (img * 255).astype(np.uint8)
    if len(img.shape) == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    return img


def detection_planes(file_path: Path) -> list[NDArray]:
    """Read an image as the planes cells are detected on, one per channel.

    A TIFF of three dimensions has a plane for each index of its first, and
    any other TIFF is one plane. Any other image has the planes OpenCV
    decodes it into, blue first.

    Raises:
        ValueError: If the file is no TIFF and cannot be decoded.
    """
    if is_tiff(file_path):
        img = read_tiff(file_path)
        return list(img) if img.ndim == 3 else [img]
    img = cv2.imread(str(file_path))
    if img is None:
        raise ValueError(f"Failed to read image: {file_path}")
    return [img[:, :, channel] for channel in range(img.shape[2])]


def detect_neurons(
    image: NDArray,
    model: DetectionModel,
    config: DetectionConfig,
    channel_index: int = 0,
) -> DetectionResult:
    """Detect the cells of one plane of an image and screen them by size and shape.

    Args:
        image: The plane, grayscale or BGR.
        model: A model made by `belljar.detection.detector.create_detection_model`.
        config: Tile size and overlap, and the area and eccentricity thresholds
            of the screening.
        channel_index: Index of the plane among the channels of its image,
            recorded in the result.

    Returns:
        The boxes and scores of the cells that pass the screening.
    """
    prepared = _prepare_for_detection(image)

    result = get_sliced_prediction(
        prepared,
        model,
        slice_height=config.tile_size,
        slice_width=config.tile_size,
        overlap_height_ratio=config.overlap_ratio,
        overlap_width_ratio=config.overlap_ratio,
        postprocess_type="GREEDYNMM",
        postprocess_match_metric="IOS",
        postprocess_match_threshold=0.5,
        # Without this sahi swaps the merge for NMS when the confidence threshold is under 0.1.
        force_postprocess_type=True,
    )

    filtered = screen_predictions(
        result.object_prediction_list,
        area_threshold=config.area_threshold,
        eccentricity_threshold=config.eccentricity_threshold,
        image=prepared,
    )

    boxes = [obj.bbox.to_xyxy() for obj in filtered]
    scores = [obj.score.value for obj in filtered]

    height, width = image.shape[:2]
    return DetectionResult(
        boxes=boxes,
        scores=scores,
        image_width=width,
        image_height=height,
        channel_index=channel_index,
        model_name=config.model_name,
        confidence_threshold=config.confidence_threshold,
        eccentricity_filter_version=ECCENTRICITY_FILTER_VERSION,
    )


def create_detection_model(
    model_path: str | Path,
    config: DetectionConfig,
) -> DetectionModel:
    """Create and configure a SAHI detection model.

    Args:
        model_path: Path to the YOLO model weights.
        config: Supplies the confidence threshold.

    Returns:
        Configured detection model ready for inference. A run that was
        cancelled stops before the next tile is given to it.
    """
    device: str = preferred_device()
    if device == "cuda":
        device = "cuda:0"

    logger.info("Using device: %s, model: %s", device, model_path)

    model = AutoDetectionModel.from_pretrained(
        model_type="yolov8",
        model_path=str(model_path),
        confidence_threshold=config.confidence_threshold,
        device=device,
    )
    infer = model.perform_inference

    def infer_tile(*args: Any, **kwargs: Any) -> None:
        may_stop()
        infer(*args, **kwargs)

    # SAHI slices the image and calls the model once for each tile; it offers no other
    # point between two tiles.
    setattr(model, "perform_inference", infer_tile)  # noqa: B010
    return model


def export_bboxes(image: NDArray, boxes: list[list[float]], output_path: Path) -> None:
    """Draw bounding boxes on an image and save to disk.

    The file is in its place whole or not at all, as
    `belljar.io.atomic.write_whole` puts it there.

    Args:
        image: Input image (BGR uint8).
        boxes: Bounding boxes, each ``[x1, y1, x2, y2]`` in pixels.
        output_path: Path to save the annotated image; its extension names
            the format.

    Raises:
        ValueError: If the image cannot be encoded in that format.
        OSError: If the file cannot be written.
    """
    result = image.copy()
    for box in boxes:
        x1, y1, x2, y2 = [int(b) for b in box]
        cv2.rectangle(result, (x1, y1), (x2, y2), (0, 0, 255), 2)
    encoded, data = cv2.imencode(output_path.suffix, result)
    if not encoded:
        raise ValueError(
            f"an image of {result.dtype} with shape {result.shape} has no "
            f"{output_path.suffix} form"
        )
    write_whole(output_path, data.tobytes())
