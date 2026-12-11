"""The settings a step of a project runs by.

A project states how its detection images are sharpened, how its cells are
detected and how they are counted, in the ``sharpen``, ``detect`` and
``count`` settings of its ``project.json``. A request for a step may state
an option of its own, which then stands for that run in place of what the
project states. An option of the detection that neither states is the one of
the application settings.

The digest of a step and the step itself both read the settings from here,
so a section is done again exactly when what it would be made by changes.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, TypeVar

from pydantic import BaseModel, ValidationError

from belljar.io.project import ProjectError
from belljar.pipeline.params import DETECTOR_FILES

if TYPE_CHECKING:
    from pathlib import Path

    from belljar.config import BelljarConfig, DetectionConfig
    from belljar.io.project import Project
    from belljar.pipeline.params import (
        CountOptions,
        CountParams,
        DetectOptions,
        DetectorChoice,
        DetectParams,
        DetectSettings,
        SharpenOptions,
        SharpenParams,
    )

__all__ = [
    "count_options",
    "detection_config",
    "detection_in_force",
    "detection_weights",
    "sharpen_options",
    "step_settings",
]

_Options = TypeVar("_Options", bound=BaseModel)


def _stated(stored: _Options, asked: BaseModel, **changes: Any) -> _Options:
    """Return the options of a project with those a request states laid over them.

    Raises:
        ProjectError: If an option of the request does not go with those of
            the project.
    """
    given = {
        name: getattr(asked, name)
        for name in type(stored).model_fields
        if name in asked.model_fields_set
    }
    try:
        return type(stored).model_validate({**stored.model_dump(), **changes, **given})
    except ValidationError as error:
        problems = "; ".join(str(problem["msg"]) for problem in error.errors())
        raise ProjectError(
            f"the options asked for do not go with those of the project: {problems}"
        ) from error


def sharpen_options(project: Project, params: SharpenParams) -> SharpenOptions:
    """Return how a run of the sharpen step sharpens the images of a project."""
    return _stated(project.state.settings.sharpen, params)


def count_options(project: Project, params: CountParams) -> CountOptions:
    """Return how a run of the count step counts the cells of a project.

    A request that names a colocalization rule and no threshold takes the
    threshold the rule has without one, not the one the project keeps for
    its own rule.
    """
    asked = params.model_fields_set
    if "colocalization_method" in asked and "colocalization_threshold" not in asked:
        return _stated(project.state.settings.count, params, colocalization_threshold=None)
    return _stated(project.state.settings.count, params)


def _detect_settings(project: Project, params: DetectParams | None) -> DetectSettings:
    stored = project.state.settings.detect
    return stored if params is None else _stated(stored, params)


def detection_config(
    base: DetectionConfig, options: DetectOptions, model: DetectorChoice | None = None
) -> DetectionConfig:
    """Return detection settings with the options that are stated laid over them.

    Args:
        base: The detection settings of the application.
        options: The options of a project or a request; one left at None
            leaves the setting as it is.
        model: The model of the app to use; the one ``base`` names when
            None.
    """
    stated = {
        "confidence_threshold": options.confidence,
        "tile_size": options.tile_size,
        "area_threshold": options.min_area,
        "eccentricity_threshold": options.max_eccentricity,
        "model_name": None if model is None else DETECTOR_FILES[model],
    }
    return base.model_copy(
        update={name: value for name, value in stated.items() if value is not None}
    )


def detection_in_force(
    config: BelljarConfig, project: Project, params: DetectParams | None = None
) -> DetectionConfig:
    """Return the detection settings a run of the detect step works by.

    Args:
        config: The application settings.
        project: The project.
        params: What the run is asked for; nothing beyond the project when
            None.
    """
    settings = _detect_settings(project, params)
    return detection_config(config.detection, settings, settings.model)


def detection_weights(
    config: BelljarConfig, project: Project, params: DetectParams | None = None
) -> tuple[str, Path | None]:
    """Return the detection model of a run: its file in the models folder, and a file given.

    The file given, by the request or else by the project, is the one used
    when there is one.
    """
    given = _detect_settings(project, params).model_path
    return detection_in_force(config, project, params).model_name, given


def step_settings(project: Project, config: BelljarConfig) -> dict[str, dict[str, Any]]:
    """Return the settings each step of a project runs by, with nothing left unstated.

    Returns:
        ``{"sharpen": {...}, "detect": {...}, "count": {...}}``, each with
        the fields of the setting of that name in the project. A detection
        option the project leaves unstated has the value of the application
        settings, ``model`` is None when those name a file that is not one
        of the models of the app, and ``colocalization_threshold`` is the
        one in use.
    """
    settings = project.state.settings
    detection = detection_in_force(config, project)
    choices = {file: choice for choice, file in DETECTOR_FILES.items()}
    given = settings.detect.model_path
    return {
        "sharpen": settings.sharpen.model_dump(mode="json"),
        "detect": {
            "model": choices.get(detection.model_name),
            "model_path": None if given is None else str(given),
            "confidence": detection.confidence_threshold,
            "tile_size": detection.tile_size,
            "min_area": detection.area_threshold,
            "max_eccentricity": detection.eccentricity_threshold,
        },
        "count": {
            **settings.count.model_dump(mode="json"),
            "colocalization_threshold": settings.count.colocalization_threshold_in_use,
        },
    }
