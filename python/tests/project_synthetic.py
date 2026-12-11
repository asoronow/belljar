"""Projects at a chosen stage of the work, made of small images without running a model."""

from __future__ import annotations

import json
from dataclasses import asdict
from typing import TYPE_CHECKING, Literal, get_args

from belljar.config import BelljarConfig
from belljar.io.project import Project, StepName
from belljar.pipeline.project_run import plan
from belljar.pipeline.steps import step_spec
from belljar.types import ADULT_POSITION_ATLAS
from tests import count_synthetic
from tests.project_images import write_tiff

if TYPE_CHECKING:
    from pathlib import Path

Stage = Literal["images", "created", "estimated", "aligned"]
STAGES: tuple[Stage, ...] = get_args(Stage)
"""The stages a project can be made at, each holding what the ones before it hold."""


def write_estimates(folder: Path, stems: list[str]) -> Path:
    """Write estimates as the estimate step does, for the sections named."""
    path = folder / "estimates" / "estimates.json"
    path.parent.mkdir(exist_ok=True)
    alignments = [
        {
            "section_name": stem,
            "ap_position": 400.0 + 50 * index,
            "x_angle": 2.0,
            "y_angle": -1.5,
            "z_angle": 0.0,
            "region": "A",
            "hemisphere": "W",
            "linked": True,
            "anchoring_vectors": {"ox": 1.0},
            "uncertainty": [0.5],
        }
        for index, stem in enumerate(stems)
    ]
    for alignment in alignments:
        section = {"alignment": alignment, "positions_atlas": asdict(ADULT_POSITION_ATLAS)}
        (path.parent / f"{alignment['section_name']}.json").write_text(json.dumps(section))
    path.write_text(json.dumps({"alignments": alignments, "metadata": {"total_sections": 2}}))
    return path


def mark_done(project: Project, step: StepName, home_dir: Path) -> None:
    """Mark a step done for every section whose output is there, as a run of it would.

    The mark of a section holds the digest of what the step read, the files
    under ``home_dir`` among them, so the step stands for a server of that
    home until one of those files or a setting changes.
    """
    config = BelljarConfig(home_dir=home_dir)
    run = plan(step, project, config, step_spec(step).params(project=project.folder))
    project.mark_many(
        step,
        {
            planned.stem: ("done", {"digest": planned.digest})
            for planned in run.planned
            if planned.output.is_file()
        },
    )


def make(
    folder: Path,
    stage: Stage,
    home_dir: Path,
    *,
    sections: int = 3,
    planes: int = 1,
    width: int = 64,
    height: int = 48,
) -> dict[str, object]:
    """Make the images of a project in ``folder/images`` and, past the first stage, the project.

    Args:
        folder: An empty folder; the project is made in ``folder/project``.
        stage: ``"images"`` writes the images only, ``"created"`` makes the
            project of them, ``"estimated"`` gives every section an estimate
            and ``"aligned"`` gives every section but the last its labels.
        home_dir: The ``.belljar`` folder of the server the project is for;
            nothing is written there.
        sections: Number of sections, named ``s1``, ``s2`` and so on.
        planes: Planes of each image; more than one makes it a stack.
        width: Width of each image in pixels.
        height: Height of each image in pixels.

    Returns:
        ``{"images": str, "project": str | None, "sections": [str]}``.
    """
    images = folder / "images"
    images.mkdir(parents=True)
    stems = [f"s{number}" for number in range(1, sections + 1)]
    for stem in stems:
        write_tiff(images / f"{stem}.tif", width, height, planes=planes)
    made: dict[str, object] = {"images": str(images), "project": None, "sections": stems}
    if stage == "images":
        return made
    project = Project.create(folder / "project", images)
    made["project"] = str(project.folder)
    if stage == "created":
        return made
    write_estimates(project.folder, stems)
    mark_done(project, "estimate", home_dir)
    if stage == "estimated":
        return made
    annotations = project.folder / "annotations"
    annotations.mkdir(exist_ok=True)
    for stem in stems[:-1]:
        count_synthetic.write_labels(annotations, stem, count_synthetic.labels())
    mark_done(project, "align", home_dir)
    return made
