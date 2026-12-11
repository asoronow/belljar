"""The answers of the project methods as the desktop shell reads them.

The answers the server gives for one small project are kept in a file that the
tests of the shell read too. A change to what the server answers fails here
until the file is written again, and the shell is then tested against the new
answers. Write it again by running this test with ``BELLJAR_WRITE_FIXTURES=1``.
"""

from __future__ import annotations

import base64
import io
import json
import os
import re
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest
from PIL import Image

from belljar.config import BelljarConfig
from belljar.io.project import Project
from belljar.server import BelljarServer
from tests.count_synthetic import write_labels
from tests.project_images import write_folder, write_tiff
from tests.server_client import Client

if TYPE_CHECKING:
    from collections.abc import Iterator

FIXTURE = Path(__file__).parents[2] / "shell" / "__tests__" / "fixtures" / "project-contract.json"
MOMENT = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(\.\d+)?([+-]\d{2}:\d{2}|Z)$")


@pytest.fixture
def client(tmp_path: Path) -> Iterator[Client]:
    with Client(BelljarServer(BelljarConfig(home_dir=tmp_path / "home"))) as client:
        yield client


def _steady(value: Any, roots: tuple[str, ...]) -> Any:
    """Put a fixed folder and a fixed moment where an answer names those of this run."""
    if isinstance(value, dict):
        return {key: _steady(item, roots) for key, item in value.items()}
    if isinstance(value, list):
        return [_steady(item, roots) for item in value]
    if isinstance(value, str):
        if MOMENT.match(value):
            return "2026-01-01T00:00:00+00:00"
        for root in roots:
            if value.startswith(root):
                return "/fixture" + value[len(root) :].replace(os.sep, "/")
    return value


def _answers(client: Client, tmp_path: Path) -> dict[str, Any]:
    images = write_folder(tmp_path / "raw", ["s1.png", "s2.png", "s3.png"])
    folder = tmp_path / "brain"
    project = Project.create(folder, images, name="Brain 6", detection_images=images)
    for stem in ("s1", "s2", "s3"):
        project.mark("max_projection", stem, "done", {})
    project.mark("sharpen", "s1", "done", {})
    project.mark("sharpen", "s2", "failed", {"error": "no tissue found"})
    gone = tmp_path / "gone"
    Project.create(gone, images)

    def result(method: str, params: dict[str, Any] | None = None) -> Any:
        response = client.call(method, params)
        assert "error" not in response, response
        return response["result"]

    result("project.open", {"folder": str(gone)})
    (gone / "project.json").unlink()
    answers = {
        "project.open": result("project.open", {"folder": str(folder), "sections": False}),
        "project.status": result("project.status", {"folder": str(folder)}),
        "projects.recent": result("projects.recent"),
    }
    (folder / "estimates").mkdir(exist_ok=True)
    for stem, plane in (("s1", 400.0), ("s2", 450.0), ("s3", 500.0)):
        alignment = {"section_name": stem, "ap_position": plane, "x_angle": 2.0, "y_angle": -1.5}
        (folder / "estimates" / f"{stem}.json").write_text(
            json.dumps({"alignment": alignment}), encoding="utf-8"
        )
    answers["review.positions.get"] = result("review.positions.get", {"folder": str(folder)})
    answers["review.positions.set"] = result(
        "review.positions.set",
        {
            "folder": str(folder),
            "sections": [
                {
                    "section": "s2",
                    "ap": 460.0,
                    "angle_x": 2.0,
                    "angle_y": -1.5,
                    "angles_linked": False,
                    "region": "C",
                }
            ],
        },
    )
    cells = tmp_path / "cells"
    cells.mkdir()
    for name in ("c1.tif", "c2.tif", "c3.tif"):
        write_tiff(cells / name, 64, 48, planes=2)
    answers["project.preview"] = result(
        "project.preview", {"images": str(images), "detection_images": str(cells)}
    )
    edit = {"folder": str(folder), "detection_images": str(cells)}
    answers["project.preview_edit"] = result(
        "project.preview_edit", {**edit, "settings": {"hemispheres": "left"}}
    )
    answers["project.set_detection_images"] = result("project.set_detection_images", edit)
    answers["project.set_settings"] = result(
        "project.set_settings", {"folder": str(folder), "settings": {"pixel_size_um": 0.65}}
    )
    creating = client.request(
        "project.create", {"folder": str(tmp_path / "made"), "images": str(images)}
    )
    created = client.response()
    assert created["id"] == creating, created
    assert "error" not in created, created
    answers["project.create"] = created["result"]
    # How long the rest will take differs from run to run; that a frame tells it does not.
    answers["project.create progress"] = [
        {**told, "eta_seconds": None if told["eta_seconds"] is None else 0.0}
        for told in [*client.starts(creating), *client.progress(creating)]
    ]
    # The folders of an older version, of which one holds a file of a section and a stray.
    projected = tmp_path / "old-max"
    projected.mkdir()
    for name in ("s1.tif", "other.tif"):
        write_tiff(projected / name)
    imported = result(
        "project.import_legacy",
        {
            "folder": str(tmp_path / "imported"),
            "sources": {"images": str(images), "max": str(projected)},
        },
    )
    # The digest is of the files of this run.
    for section in imported["sections"]:
        for state in section["steps"].values():
            state["summary"]["digest"] = "0" * len(state["summary"]["digest"])
    answers["project.import_legacy"] = imported
    # A step run in a project, with one section whose image has gone.
    stacks = tmp_path / "stacks-raw"
    stacks.mkdir()
    planes = [write_tiff(stacks / f"{stem}.tif", planes=2) for stem in ("s1", "s2", "s3")]
    Project.create(tmp_path / "stacks", planes)
    planes[1].unlink()
    running = client.request("pipeline.max_projection", {"project": str(tmp_path / "stacks")})
    ran = client.response()
    assert ran["id"] == running and "error" not in ran, ran
    answers["pipeline.max_projection in a project"] = ran["result"]
    answers["pipeline.max_projection in a project progress"] = [
        {**told, "eta_seconds": None if told["eta_seconds"] is None else 0.0}
        for told in [*client.starts(running), *client.progress(running)]
    ]
    # The review of an alignment: one section aligned, then accepted.
    reviewed = Project.open(tmp_path / "stacks")
    labels = np.zeros((6, 8), dtype=np.uint32)
    labels[:, 4:] = 7
    (reviewed.folder / "annotations").mkdir(exist_ok=True)
    write_labels(reviewed.folder / "annotations", "s1", labels)
    reviewed.mark("align", "s1", "done", {})
    stacked = {"project": str(tmp_path / "stacks")}
    answers["review.alignment.get"] = result("review.alignment.get", stacked)
    answers["review.alignment.set"] = result(
        "review.alignment.set", {**stacked, "sections": {"s1": "accepted", "s3": "flagged"}}
    )
    answers["view.label_outlines"] = result("view.label_outlines", {**stacked, "section": "s1"})
    answers["review.labels.set"] = result(
        "review.labels.set",
        {
            **stacked,
            "section": "s1",
            "edits": [{"kind": "erase", "polygon": [[4, 0], [8, 0], [8, 3], [4, 3]]}],
        },
    )
    # The recent projects name a folder by its real path, the project by the path given.
    return _steady(answers, (os.path.realpath(tmp_path), str(tmp_path)))


def _pictures(value: Any) -> Any:
    """Put its pixels where an answer carries a PNG.

    The same picture is written as other bytes by another build of the
    compression library, so the bytes of a PNG are not what an answer says.
    """
    if isinstance(value, dict):
        return {
            key: _pixels(item) if key.endswith("_png") else _pictures(item)
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [_pictures(item) for item in value]
    return value


def _pixels(png: Any) -> dict[str, Any]:
    assert isinstance(png, str), png
    with Image.open(io.BytesIO(base64.b64decode(png, validate=True))) as picture:
        assert picture.format == "PNG"
        return {"mode": picture.mode, "size": picture.size, "pixels": picture.tobytes().hex()}


def test_answers_the_shell_reads_are_those_of_the_fixture(client: Client, tmp_path: Path) -> None:
    answers = _answers(client, tmp_path)

    if os.environ.get("BELLJAR_WRITE_FIXTURES") == "1":
        FIXTURE.parent.mkdir(parents=True, exist_ok=True)
        FIXTURE.write_text(json.dumps(answers, indent=2) + "\n", encoding="utf-8")

    assert FIXTURE.is_file(), f"{FIXTURE} is missing; run with BELLJAR_WRITE_FIXTURES=1"
    assert _pictures(json.loads(FIXTURE.read_text(encoding="utf-8"))) == _pictures(answers)
