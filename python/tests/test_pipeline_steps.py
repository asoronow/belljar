"""The steps by name, the params each is registered with, and what the params check on disk."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import get_args, get_origin

import pytest

import belljar
from belljar.pipeline.align import AlignStep
from belljar.pipeline.base import PipelineStep
from belljar.pipeline.collate import CollateStep
from belljar.pipeline.count import CountStep
from belljar.pipeline.detect import DetectStep
from belljar.pipeline.estimate import EstimateStep
from belljar.pipeline.max_projection import MaxProjectionStep
from belljar.pipeline.params import (
    AlignParams,
    CollateParams,
    CountParams,
    DetectParams,
    EstimateParams,
    MaxProjectionParams,
    SharpenParams,
)
from belljar.pipeline.sharpen import SharpenStep
from belljar.pipeline.steps import STEP_NAMES, params_model, step_class

STEPS = [
    ("max_projection", MaxProjectionStep, MaxProjectionParams),
    ("sharpen", SharpenStep, SharpenParams),
    ("estimate", EstimateStep, EstimateParams),
    ("align", AlignStep, AlignParams),
    ("detect", DetectStep, DetectParams),
    ("count", CountStep, CountParams),
    ("collate", CollateStep, CollateParams),
]


@pytest.mark.parametrize("name,step_cls,params_cls", STEPS)
def test_each_step_is_registered_with_the_params_its_run_takes(
    name: str, step_cls: type, params_cls: type
) -> None:
    assert step_class(name) is step_cls
    assert params_model(name) is params_cls
    (base,) = step_cls.__orig_bases__
    assert get_origin(base) is PipelineStep
    assert get_args(base) == (params_cls,)


def test_no_other_step_is_registered() -> None:
    assert sorted(STEP_NAMES) == sorted(name for name, _, _ in STEPS)
    with pytest.raises(KeyError):
        params_model("nonsense")
    with pytest.raises(KeyError):
        step_class("nonsense")


def test_params_of_a_step_are_had_and_checked_without_importing_a_step() -> None:
    checking = (
        "import json, sys\n"
        "from belljar.pipeline.steps import STEP_NAMES, params_model\n"
        "errors = params_model('align')(input_dir='/absent', output_dir='/o', alignments=[])"
        ".input_errors()\n"
        "steps = sorted(name for name in sys.modules if name.startswith('belljar.pipeline.'))\n"
        "heavy = sorted({'torch', 'cv2', 'numpy', 'tifffile', 'skimage'} & set(sys.modules))\n"
        "print(json.dumps([len(STEP_NAMES), errors, steps, heavy]))\n"
    )

    done = subprocess.run(
        [sys.executable, "-c", checking],
        capture_output=True,
        text=True,
        env={**os.environ, "PYTHONPATH": str(Path(belljar.__file__).parents[1])},
        timeout=60,
    )

    assert done.returncode == 0, done.stderr
    assert json.loads(done.stdout) == [
        7,
        ["Input directory does not exist: /absent", "alignments list is empty"],
        ["belljar.pipeline.params", "belljar.pipeline.steps"],
        [],
    ]


def test_inputs_that_are_not_there_are_named_one_message_each(tmp_path: Path) -> None:
    absent = tmp_path / "absent"

    assert AlignParams(input_dir=absent, output_dir=tmp_path, alignments=[]).input_errors() == [
        f"Input directory does not exist: {absent}",
        "alignments list is empty",
    ]
    assert EstimateParams(
        input_dir=tmp_path, output_dir=tmp_path, model_path=absent
    ).input_errors() == [f"Model file not found: {absent}"]
    assert DetectParams(
        input_dir=tmp_path, output_dir=tmp_path, model_path=absent
    ).input_errors() == [f"Model file does not exist: {absent}"]
    assert CountParams(
        predictions_dir=absent, annotations_dir=absent, output_dir=tmp_path, pixel_size_um=0.65
    ).input_errors() == [
        f"Predictions directory does not exist: {absent}",
        f"Annotations directory does not exist: {absent}",
    ]
    assert CollateParams(input_csv=absent, output_dir=tmp_path).input_errors() == [
        f"Input CSV does not exist: {absent}"
    ]
    assert MaxProjectionParams(input_dir=absent, output_dir=tmp_path).input_errors() == [
        f"Input directory does not exist: {absent}"
    ]
    assert SharpenParams(input_dir=tmp_path, output_dir=absent).input_errors() == []
