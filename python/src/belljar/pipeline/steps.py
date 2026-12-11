"""The steps of the pipeline, each declared once.

A step is declared with what a run needs to know of it before any of its
code is loaded: the model its requests are checked against, the files it
reads for a section, the settings that decide what it writes, and where its
class is. The module of a step is imported when the class is first asked
for: the steps bring in torch, OpenCV and the other libraries they compute
with, which a caller that plans a run or checks a request has no use for.

The steps depend on one another through the files they read:

```
max_projection  the image as it was read, where it has more planes than one
sharpen         the detection image: its max projection when it is a stack
estimate        the alignment image: its max projection when it is a stack
align           the same image, the estimate of the section, and its painted mask
                when it has one
detect          the sharpened detection image, else the image sharpen reads
count           the detections and the annotation of every section that the
                review of the alignment has not flagged
```

A stack is read by no step but ``max_projection``: a step that reads an image
is refused for a section whose image is a stack with no max projection. No
step waits on ``sharpen``.
"""

from __future__ import annotations

import importlib
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from belljar.io.label_edits import label_edits_path
from belljar.io.painted_masks import painted_mask_path
from belljar.io.positions import estimate_file
from belljar.io.review import read_alignment_review
from belljar.io.verified_files import file_identity
from belljar.pipeline.params import (
    AlignParams,
    CountParams,
    DetectParams,
    EstimateParams,
    MaxProjectionParams,
    SharpenParams,
    StepParams,
)
from belljar.pipeline.progress import (
    INPUT_MISSING,
    NO_DETECTION_IMAGE,
    NOT_A_STACK,
    NOT_PROJECTED,
    StepError,
)
from belljar.pipeline.step_settings import (
    count_options,
    detection_in_force,
    detection_weights,
    sharpen_options,
)
from belljar.viewer.tile_status import best_image

if TYPE_CHECKING:
    from collections.abc import Callable

    from belljar.config import BelljarConfig
    from belljar.io.project import Project, Section
    from belljar.pipeline.base import PipelineStep

__all__ = ["STEP_NAMES", "StepSpec", "params_model", "step_class", "step_spec"]


def _source_image(project: Project, section: Section) -> dict[str, Path]:
    return {"image": Path(section.source)}


def _no_settings(config: BelljarConfig, project: Project, params: Any) -> dict[str, Any]:
    return {}


def _fixed_output(project: Project, section: Section, inputs: dict[str, Path]) -> Path | None:
    return None


def _nothing_else(project: Project, stem: str) -> list[Path]:
    return []


def _nothing_left_out(project: Project) -> dict[str, str]:
    return {}


@dataclass(frozen=True)
class StepSpec:
    """What a run knows of a step without loading it.

    Attributes:
        name: The name of the step, in requests and in the state of a
            project.
        params: The model its requests are checked against.
        module: The module of its class.
        class_name: The name of its class.
        inputs: Gives the files it reads for a section, by what each is; it
            raises `StepError` when one is known not to be there.
        reads: The steps whose output it reads; a section they do again is
            one it has to do again.
        version: Raised when what the step writes changes, so that every
            section is done again.
        whole_project: Whether it works on the sections of a project
            together: when one of them is to do, all are.
        for_detection_images: Whether it is refused in a project that has no
            detection image.
        not_for: The reason code and the sentence of a section it is not
            for.
        settings: Gives the parameters and settings that decide what it
            writes.
        output: Gives where it leaves its output for a section, when that
            is not the fixed path of the step.
        also_reads: Gives the files that decide its output for a section
            and may be absent.
        left_out: Gives the sections it passes over, each with the sentence
            that says why.
        imported_inputs: Gives the files an output that was brought in, not
            made by a run, stands for.
    """

    name: str
    params: type[StepParams]
    module: str
    class_name: str
    inputs: Callable[[Project, Section, Any], dict[str, Path]]
    reads: tuple[str, ...] = ()
    version: int = 1
    whole_project: bool = False
    for_detection_images: bool = False
    not_for: tuple[str, str] = (NO_DETECTION_IMAGE, "The section has no detection image.")
    settings: Callable[[BelljarConfig, Project, Any], dict[str, Any]] = _no_settings
    output: Callable[[Project, Section, dict[str, Path]], Path | None] = _fixed_output
    also_reads: Callable[[Project, str], list[Path]] = _nothing_else
    left_out: Callable[[Project], dict[str, str]] = _nothing_left_out
    imported_inputs: Callable[[Project, Section], dict[str, Path]] = _source_image


def _stacks(project: Project, section: Section, params: MaxProjectionParams) -> dict[str, Path]:
    inputs = {}
    if section.planes > 1:
        inputs["image"] = Path(section.source)
    if section.detection is not None and section.detection.planes > 1:
        inputs["detection"] = Path(section.detection.source)
    return inputs


def _projection_settings(
    config: BelljarConfig, project: Project, params: MaxProjectionParams
) -> dict[str, Any]:
    if project.state.settings.detection_multichannel:
        # Stated only when set, so that the digest of a project without the setting holds no key
        # for it.
        return {"detection_multichannel": True}
    return {}


def _projection_output(
    project: Project, section: Section, inputs: dict[str, Path]
) -> Path | None:
    return None if "image" in inputs else project.detection_max_path(section.stem)


def _detection_image(project: Project, section: Section, params: StepParams) -> dict[str, Path]:
    """Return the flat detection image of a section.

    Raises:
        StepError: If it is a stack that has no max projection.
    """
    if section.detection is None:
        raise StepError("The section has no detection image.", NO_DETECTION_IMAGE, skip=True)
    source = Path(section.detection.source)
    flat = project.detection_max(section.stem)
    if section.detection.planes > 1 and flat is None:
        raise StepError(f"Run max projection first: {source.name} is a stack", NOT_PROJECTED)
    return {"image": flat or source}


def _image_to_detect_in(
    project: Project, section: Section, params: DetectParams
) -> dict[str, Path]:
    inputs = _detection_image(project, section, params)
    if project.is_done("sharpen", section.stem):
        return {"image": project.output_path("sharpen", section.stem)}
    return inputs


def _alignment_image(project: Project, section: Section, params: StepParams) -> dict[str, Path]:
    """Return the flat alignment image of a section.

    Raises:
        StepError: If it is a stack that has no max projection, or is not
            there.
    """
    source = Path(section.source)
    if section.planes > 1 and not project.is_done("max_projection", section.stem):
        raise StepError(f"Run max projection first: {source.name} is a stack", NOT_PROJECTED)
    try:
        return {"image": best_image(project, section).path}
    except FileNotFoundError:
        raise StepError("The image of the section is not there.", INPUT_MISSING) from None


def _image_and_estimate(
    project: Project, section: Section, params: AlignParams
) -> dict[str, Path]:
    inputs = _alignment_image(project, section, params)
    given = {alignment.section_name for alignment in params.alignments or []}
    if section.stem not in given:
        inputs["estimate"] = estimate_file(project, section.stem)
    mask = painted_mask_path(project, section.stem)
    if mask.is_file():
        # Stated only when there is one, so that the digest of a section without a mask is
        # the one it was aligned under.
        inputs["mask"] = mask
    return inputs


def _detections_and_annotation(
    project: Project, section: Section, params: CountParams
) -> dict[str, Path]:
    return {
        "detections": project.output_path("detect", section.stem),
        "annotation": project.output_path("align", section.stem),
    }


def _sharpen_settings(
    config: BelljarConfig, project: Project, params: SharpenParams
) -> dict[str, Any]:
    return sharpen_options(project, params).model_dump()


def _estimate_settings(
    config: BelljarConfig, project: Project, params: EstimateParams
) -> dict[str, Any]:
    return {
        "estimation": config.estimation.model_dump(mode="json"),
        "hemispheres": project.state.settings.hemispheres,
        "uncertainty": params.uncertainty,
        "model": file_identity(params.model_path),
        # Part of the digest of estimates that projects hold: without the key they would all
        # read as out of date.
        "gcs_model_uri": None,
    }


# Settings no run reads, each at the one value the digests of aligned sections hold for it:
# without them every such section would read as out of date.
_CLASSICAL_REGISTRATION = {
    "affine_iterations": 100,
    "affine_step_length": 1.0,
    "bspline_grid_size": 10,
    "bspline_iterations": 200,
    "bspline_learning_rate": 0.0001,
    "histogram_levels": 1024,
    "histogram_match_points": 10,
    "processing_resolution": 512,
    "rigid_iterations": 200,
    "rigid_step_length": 2.0,
}


def _atlas_settings(config: BelljarConfig) -> dict[str, Any]:
    # "use_legacy" is no setting, and is part of the digest of every step that projects hold:
    # without the key at this value every section would read as out of date.
    return {**config.atlas.model_dump(mode="json"), "use_legacy": False}


def _align_settings(
    config: BelljarConfig, project: Project, params: AlignParams
) -> dict[str, Any]:
    # Imported here: the registry of weight files is of no use to a request that plans no
    # alignment.
    from belljar.io.model_files import REGISTRATION_WEIGHTS

    given = params.alignments or []
    return {
        "atlas": _atlas_settings(config),
        "registration": _CLASSICAL_REGISTRATION,
        "dense_registration": config.dense_registration.model_dump(mode="json"),
        "atlas_cut": config.atlas_cut.model_dump(mode="json"),
        "align": {**config.align.model_dump(mode="json"), "classical_fallback": True},
        "polarity": params.polarity or project.state.settings.image_type,
        "positions_atlas": params.positions_atlas,
        "alignments": {alignment.section_name: alignment for alignment in given},
        "weights": [
            file_identity(config.models_dir / weight.file_name) for weight in REGISTRATION_WEIGHTS
        ],
    }


def _detect_settings(
    config: BelljarConfig, project: Project, params: DetectParams
) -> dict[str, Any]:
    name, given = detection_weights(config, project, params)
    return {
        "detection": detection_in_force(config, project, params).model_dump(mode="json"),
        "model": file_identity(given or config.models_dir / name),
    }


def _count_settings(
    config: BelljarConfig, project: Project, params: CountParams
) -> dict[str, Any]:
    of_the_project = project.state.settings
    options = count_options(project, params)
    return {
        "atlas": _atlas_settings(config),
        "pixel_size_um": params.pixel_size_um or of_the_project.pixel_size_um,
        "detection_pixel_size_um": of_the_project.detection_pixel_size_um,
        "include_layers": options.include_layers,
        "colocalization_method": options.colocalization_method,
        "colocalization_threshold": options.colocalization_threshold_in_use,
        "tables": "counts",
    }


def _label_edits(project: Project, stem: str) -> list[Path]:
    return [label_edits_path(project, stem)]


def _flagged(project: Project) -> dict[str, str]:
    return {
        stem: "The section is flagged in the review of the alignment."
        for stem, mark in read_alignment_review(project).items()
        if mark == "flagged"
    }


def _raw_detection_image(project: Project, section: Section) -> dict[str, Path]:
    if section.detection is not None:
        return {"image": Path(section.detection.source)}
    return _source_image(project, section)


def _image_and_estimate_brought_in(project: Project, section: Section) -> dict[str, Path]:
    return {**_source_image(project, section), "estimate": estimate_file(project, section.stem)}


def _counted_files_brought_in(project: Project, section: Section) -> dict[str, Path]:
    return {
        **_source_image(project, section),
        "detections": project.output_path("detect", section.stem),
        "annotation": project.output_path("align", section.stem),
    }


_SPECS = (
    StepSpec(
        "max_projection",
        MaxProjectionParams,
        "belljar.pipeline.max_projection",
        "MaxProjectionStep",
        not_for=(NOT_A_STACK, "The section has no planes to project."),
        inputs=_stacks,
        settings=_projection_settings,
        output=_projection_output,
    ),
    StepSpec(
        "sharpen",
        SharpenParams,
        "belljar.pipeline.sharpen",
        "SharpenStep",
        reads=("max_projection",),
        for_detection_images=True,
        inputs=_detection_image,
        settings=_sharpen_settings,
        imported_inputs=_raw_detection_image,
    ),
    StepSpec(
        "estimate",
        EstimateParams,
        "belljar.pipeline.estimate",
        "EstimateStep",
        reads=("max_projection",),
        whole_project=True,
        inputs=_alignment_image,
        settings=_estimate_settings,
    ),
    StepSpec(
        "align",
        AlignParams,
        "belljar.pipeline.align",
        "AlignStep",
        reads=("max_projection", "estimate"),
        inputs=_image_and_estimate,
        settings=_align_settings,
        imported_inputs=_image_and_estimate_brought_in,
    ),
    StepSpec(
        "detect",
        DetectParams,
        "belljar.pipeline.detect",
        "DetectStep",
        reads=("max_projection", "sharpen"),
        for_detection_images=True,
        inputs=_image_to_detect_in,
        settings=_detect_settings,
        imported_inputs=_raw_detection_image,
    ),
    StepSpec(
        "count",
        CountParams,
        "belljar.pipeline.count",
        "CountStep",
        reads=("align", "detect"),
        whole_project=True,
        for_detection_images=True,
        inputs=_detections_and_annotation,
        settings=_count_settings,
        also_reads=_label_edits,
        left_out=_flagged,
        imported_inputs=_counted_files_brought_in,
    ),
)
_BY_NAME = {spec.name: spec for spec in _SPECS}

STEP_NAMES = tuple(_BY_NAME)
"""The steps in the order they run, which is that of `belljar.io.project.STEPS`."""


def step_spec(step_name: str) -> StepSpec:
    """Return what is declared of a step, without importing the step.

    Raises:
        KeyError: If there is no step of that name.
    """
    return _BY_NAME[step_name]


def params_model(step_name: str) -> type[StepParams]:
    """Return the model the requests of a step are checked against, without importing the step.

    Raises:
        KeyError: If there is no step of that name.
    """
    return _BY_NAME[step_name].params


def step_class(step_name: str) -> type[PipelineStep[Any]]:
    """Return the class of a step, importing its module on first use.

    Raises:
        KeyError: If there is no step of that name.
    """
    spec = _BY_NAME[step_name]
    return getattr(importlib.import_module(spec.module), spec.class_name)
