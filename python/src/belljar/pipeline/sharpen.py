"""Image sharpening pipeline step.

Applies CLAHE contrast enhancement, unsharp masking, and white tophat
filtering to the image cells are detected in.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

import cv2
import numpy as np
from skimage.filters import unsharp_mask
from skimage.morphology import disk, white_tophat

from belljar.io.atomic import written_whole
from belljar.io.formats import check_unique_stems, is_tiff, list_images, section_stem
from belljar.io.tiff_files import read_tiff, write_tiff
from belljar.pipeline.base import PipelineStep
from belljar.pipeline.params import SharpenParams, SharpenProjectParams, expect
from belljar.types import StepResult

if TYPE_CHECKING:
    from pathlib import Path

    from numpy.typing import NDArray

    from belljar.pipeline.params import ProjectStepParams
    from belljar.pipeline.progress import Progress
    from belljar.pipeline.project_run import Planned, ProjectRun

logger = logging.getLogger(__name__)


def enhance_contrast(image: NDArray, saturation_level: float = 0.05) -> NDArray:
    """Enhance contrast by saturating a percentage of pixels at both ends.

    Args:
        image: Input image (integer dtype).
        saturation_level: Fraction of pixels to saturate (0-100 scale).

    Returns:
        Contrast-enhanced image with same dtype.
    """
    saturation_point = saturation_level / 100.0
    flat = image.ravel()

    low = np.percentile(flat, saturation_point)
    high = np.percentile(flat, 100.0 - saturation_point)
    clipped = np.clip(flat, low, high)

    if np.issubdtype(image.dtype, np.integer):
        dtype_min = np.iinfo(image.dtype).min
        dtype_max = np.iinfo(image.dtype).max
    else:
        dtype_min = float(np.finfo(image.dtype).min)
        dtype_max = float(np.finfo(image.dtype).max)

    rescaled = np.interp(clipped, (clipped.min(), clipped.max()), (dtype_min, dtype_max))
    return rescaled.reshape(image.shape).astype(image.dtype)


def _read(path: Path) -> NDArray:
    """Read an image of any kind a project takes as one grey plane, keeping its depth."""
    if is_tiff(path):
        return read_tiff(path)
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise FileNotFoundError(f"Failed to read image: {path}")
    return img if img.ndim == 2 else cv2.cvtColor(img[:, :, :3], cv2.COLOR_BGR2GRAY)


def sharpen_image(
    img: NDArray,
    *,
    equalize: bool = False,
    radius: float = 3.0,
    amount: float = 2.0,
    tophat_radius: int = 15,
) -> NDArray:
    """Apply sharpening pipeline to a single image.

    Args:
        img: Input image (uint8 or uint16), or its channels as planes,
            each sharpened on its own.
        equalize: Whether to apply CLAHE + contrast enhancement first.
        radius: Unsharp mask radius.
        amount: Unsharp mask amount.
        tophat_radius: Disk radius for white tophat.

    Returns:
        Sharpened image with original dtype.
    """
    if img.ndim == 3:
        planes = [
            sharpen_image(
                plane, equalize=equalize, radius=radius, amount=amount, tophat_radius=tophat_radius
            )
            for plane in img
        ]
        return np.stack(planes)
    original_dtype = img.dtype

    if equalize:
        clahe = cv2.createCLAHE(clipLimit=4.0, tileGridSize=(8, 8))
        img = enhance_contrast(np.asarray(clahe.apply(img)))

    sharpened = unsharp_mask(img, radius=radius, amount=amount, preserve_range=True)
    result = np.asarray(white_tophat(sharpened, disk(tophat_radius)))

    return result.astype(original_dtype)


class SharpenStep(PipelineStep[SharpenParams]):
    """Sharpen the images cells are detected in."""

    @property
    def name(self) -> str:
        return "Sharpen"

    def run(self, progress: Progress, params: SharpenParams) -> StepResult:
        input_dir = params.input_dir
        output_dir = params.output_dir
        output_dir.mkdir(parents=True, exist_ok=True)

        equalize = params.equalize
        radius = params.radius
        amount = params.amount

        files = list_images(input_dir)
        if not files:
            return StepResult(
                success=False,
                errors=["No supported image files found in input directory"],
            )
        try:
            check_unique_stems(files)
        except ValueError as e:
            return StepResult(success=False, errors=[str(e)])

        warnings: list[str] = []
        processed = 0

        for i, file_path in enumerate(files):
            progress.raise_if_cancelled()
            section = section_stem(file_path)
            progress.report(i, len(files), f"Sharpening {file_path.name}", section=section)
            try:
                img = _read(file_path)
                result = sharpen_image(img, equalize=equalize, radius=radius, amount=amount)
                with written_whole(output_dir / f"{section}.tif") as part:
                    write_tiff(part, result)
                processed += 1
            except Exception as e:
                warnings.append(f"Failed to process {file_path.name}: {e}")
                logger.warning("Failed to process %s: %s", file_path.name, e)

        progress.report(len(files), len(files), "Done")

        return StepResult(
            success=processed > 0,
            output_path=str(output_dir),
            metrics={"files_processed": processed, "files_total": len(files)},
            warnings=warnings,
        )

    def run_in_project(
        self, progress: Progress, params: ProjectStepParams, run: ProjectRun
    ) -> StepResult:
        asked = expect(params, SharpenProjectParams)

        def sharpen(planned: Planned) -> dict[str, Any]:
            img = _read(planned.inputs["image"])
            result = sharpen_image(
                img, equalize=asked.equalize, radius=asked.radius, amount=asked.amount
            )
            with written_whole(planned.output) as part:
                write_tiff(part, result)
            return {"height": result.shape[-2], "width": result.shape[-1]}

        run.each(progress, "Sharpening", sharpen)
        return run.result(output_path=run.project.folder / "sharpened_detection")
