"""The steps of the pipeline by name.

Each step is registered with the params model its requests are checked
against and with where its class is. The module of a step is imported when
the class is first asked for: the steps bring in torch, OpenCV and the other
libraries they compute with, which a caller that only checks params has no
use for.
"""

from __future__ import annotations

import importlib
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from belljar.pipeline.params import (
    AlignParams,
    AlignProjectParams,
    CollateParams,
    CollateProjectParams,
    CountParams,
    CountProjectParams,
    DetectParams,
    DetectProjectParams,
    EstimateParams,
    EstimateProjectParams,
    MaxProjectionParams,
    MaxProjectionProjectParams,
    ProjectStepParams,
    SharpenParams,
    SharpenProjectParams,
    StepParams,
)

if TYPE_CHECKING:
    from belljar.pipeline.base import PipelineStep

__all__ = ["STEP_NAMES", "params_model", "project_params_model", "step_class"]


@dataclass(frozen=True)
class _Registered:
    params: type[StepParams]
    module: str
    class_name: str
    in_project: type[ProjectStepParams]


_STEPS = {
    "max_projection": _Registered(
        MaxProjectionParams,
        "belljar.pipeline.max_projection",
        "MaxProjectionStep",
        MaxProjectionProjectParams,
    ),
    "sharpen": _Registered(
        SharpenParams, "belljar.pipeline.sharpen", "SharpenStep", SharpenProjectParams
    ),
    "estimate": _Registered(
        EstimateParams, "belljar.pipeline.estimate", "EstimateStep", EstimateProjectParams
    ),
    "align": _Registered(AlignParams, "belljar.pipeline.align", "AlignStep", AlignProjectParams),
    "detect": _Registered(
        DetectParams, "belljar.pipeline.detect", "DetectStep", DetectProjectParams
    ),
    "count": _Registered(CountParams, "belljar.pipeline.count", "CountStep", CountProjectParams),
    "collate": _Registered(
        CollateParams, "belljar.pipeline.collate", "CollateStep", CollateProjectParams
    ),
}

STEP_NAMES = tuple(_STEPS)


def params_model(step_name: str) -> type[StepParams]:
    """Return the params model of a step, without importing the step.

    Raises:
        KeyError: If there is no step of that name.
    """
    return _STEPS[step_name].params


def project_params_model(step_name: str) -> type[ProjectStepParams]:
    """Return the params model of a step run in a project, without importing the step.

    Raises:
        KeyError: If there is no step of that name.
    """
    return _STEPS[step_name].in_project


def step_class(step_name: str) -> type[PipelineStep[Any]]:
    """Return the class of a step, importing its module on first use.

    Raises:
        KeyError: If there is no step of that name.
    """
    registered = _STEPS[step_name]
    return getattr(importlib.import_module(registered.module), registered.class_name)
