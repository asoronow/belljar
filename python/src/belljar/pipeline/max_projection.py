"""Max projection pipeline step.

Collapses z-stack images to a single YX plane per file, using the TIFF's
axis metadata to decide which dimensions are stack dimensions.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

import numpy as np
import tifffile as tiff

from belljar.io.atomic import written_whole
from belljar.io.formats import (
    KNOWN_AXES,
    UNLABELED_AXES,
    check_unique_stems,
    list_tiffs,
    section_stem,
)
from belljar.pipeline.base import PipelineStep
from belljar.pipeline.params import MaxProjectionParams
from belljar.types import StepResult

if TYPE_CHECKING:
    from pathlib import Path

    from numpy.typing import NDArray

    from belljar.pipeline.params import ProjectStepParams
    from belljar.pipeline.progress import Progress
    from belljar.pipeline.project_run import Planned, ProjectRun

logger = logging.getLogger(__name__)


def max_project(img: NDArray, axes: str, name: str, *, per_channel: bool = False) -> NDArray:
    """Collapse an image to a single YX plane, or to one such plane per channel.

    With axis metadata, every Z, C and S axis is max-projected away. Without
    it, a 2-D image is returned as is and a 3-D image is projected over its
    first axis, which must be the smallest.

    With ``per_channel``, a C axis is kept and comes first in what is
    returned, and an image without metadata has its channels along its
    first axis: a 3-D one is returned as is, and a 4-D one has the planes of
    each channel along its second.

    Raises:
        ValueError: If the layout cannot be determined from metadata or shape.
    """
    if set(axes) <= KNOWN_AXES and "Y" in axes and "X" in axes:
        kept = "CYX" if per_channel and "C" in axes else "YX"
        stack_axes = tuple(i for i, axis in enumerate(axes) if axis not in kept)
        flat = np.max(img, axis=stack_axes) if stack_axes else img
        if "C" in kept:
            flat = np.moveaxis(flat, [axis for axis in axes if axis in kept].index("C"), 0)
        return flat
    if not set(axes) <= KNOWN_AXES | UNLABELED_AXES:
        raise ValueError(
            f"{name} has unsupported axes '{axes}'; only Z, C and S stack axes can be projected"
        )
    if img.ndim == 2 or (per_channel and img.ndim == 3):
        return img
    if img.ndim == 3 and img.shape[0] == min(img.shape):
        return np.max(img, axis=0)
    if per_channel and img.ndim == 4:
        return np.max(img, axis=1)
    raise ValueError(
        f"{name} has shape {img.shape} and no axis metadata; "
        "a stack must be ZYX with Z as the smallest dimension"
    )


def max_project_file(path: Path, *, per_channel: bool = False) -> NDArray:
    """Read a TIFF and collapse it as :func:`max_project` does, keeping its dtype."""
    with tiff.TiffFile(str(path)) as handle:
        series = handle.series[0]
        return max_project(series.asarray(), series.axes, path.name, per_channel=per_channel)


def _holds(path: Path, image: NDArray) -> bool:
    """Whether the TIFF at ``path`` holds exactly ``image``."""
    try:
        held = tiff.imread(path)
    except Exception:
        return False
    return bool(held.dtype == image.dtype and np.array_equal(held, image))


class MaxProjectionStep(PipelineStep[MaxProjectionParams]):
    """Collapse z-stack images via max-intensity projection."""

    @property
    def name(self) -> str:
        return "Max Projection"

    def run(self, progress: Progress, params: MaxProjectionParams) -> StepResult:
        input_dir = params.input_dir
        output_dir = params.output_dir
        output_dir.mkdir(parents=True, exist_ok=True)

        files = list_tiffs(input_dir)
        if not files:
            return StepResult(
                success=False,
                errors=["No TIFF files found in input directory"],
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
            progress.report(i, len(files), f"Processing {file_path.name}", section=section)
            try:
                projected = max_project_file(file_path)
                with written_whole(output_dir / f"{section}.tif") as part:
                    tiff.imwrite(part, projected)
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
        outputs = {
            "image": lambda stem: run.project.output_path("max_projection", stem),
            "detection": run.project.detection_max_path,
        }

        multichannel = run.project.state.settings.detection_multichannel

        def project(planned: Planned) -> dict[str, Any]:
            summary: dict[str, Any] = {}
            for what, source in planned.inputs.items():
                projected = max_project_file(
                    source, per_channel=what == "detection" and multichannel
                )
                output = outputs[what](planned.stem)
                output.parent.mkdir(parents=True, exist_ok=True)
                # A projection that is there already keeps its file, so that the steps
                # that read it do not find another and take the section up again.
                if not (output.is_file() and _holds(output, projected)):
                    with written_whole(output) as part:
                        if projected.ndim == 3:
                            # Named, so that whatever reads the file by its axes finds channels
                            # and not a stack of planes.
                            tiff.imwrite(
                                part,
                                projected,
                                photometric="minisblack",
                                metadata={"axes": "CYX"},
                            )
                        else:
                            tiff.imwrite(part, projected)
                if what == "image" or "height" not in summary:
                    summary.update(height=projected.shape[-2], width=projected.shape[-1])
            return summary

        run.each(progress, "Processing", project)
        return run.result(output_path=run.project.folder / "max")
