"""The edits of the labels of a section: kept beside the labels, shown and counted."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest

from belljar.atlas import factory
from belljar.config import BelljarConfig
from belljar.io.label_edits import LabelEdit, apply_label_edits, label_edits_path
from belljar.io.label_files import RIGHT_SIDE, UNKNOWN_SIDE
from belljar.io.project import Project
from belljar.pipeline.progress import NoProgress
from belljar.pipeline.project_run import run_in_project
from belljar.pipeline.steps import project_params_model, step_class
from belljar.server import BelljarServer
from tests import count_synthetic as synthetic
from tests.project_images import write_png
from tests.server_client import Client

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

ERASE_B = {"kind": "erase", "polygon": [[200, 0], [250, 0], [250, 100], [200, 100]]}
LAYER_1_TO_B = {
    "kind": "repaint",
    "region": synthetic.AREA_B,
    "polygon": [[0, 0], [100, 0], [100, 100], [0, 100]],
}


@pytest.fixture
def aligned(tmp_path: Path) -> Path:
    """A project of two sections, both aligned and with detections."""
    raw = tmp_path / "raw"
    raw.mkdir()
    stems = ["s1", "s2"]
    project = Project.create(tmp_path / "brain", [write_png(raw / f"{stem}.png") for stem in stems])
    for folder in ("detections", "annotations"):
        (project.folder / folder).mkdir(exist_ok=True)
    for stem in stems:
        synthetic.write_labels(project.folder / "annotations", stem, synthetic.labels())
        synthetic.write_detections(project.folder / "detections", stem, synthetic.detections())
        project.mark("align", stem, "done", {})
    return project.folder


@pytest.fixture
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Client]:
    monkeypatch.setattr(factory, "create_atlas_provider", lambda config: synthetic.atlas())
    with Client(BelljarServer(BelljarConfig(home_dir=tmp_path / "home"))) as client:
        yield client


def _result(client: Client, method: str, params: dict[str, Any]) -> Any:
    response = client.call(method, params)
    assert "error" not in response, response
    return response["result"]


def test_edits_apply_in_order_and_leave_the_labels_given_as_they_were() -> None:
    labels = synthetic.labels()
    edits = [LabelEdit.model_validate(LAYER_1_TO_B), LabelEdit.model_validate(ERASE_B)]

    sides = np.full(labels.shape, RIGHT_SIDE, dtype=np.uint8)

    edited, sided = apply_label_edits(labels, edits, sides)

    assert np.array_equal(labels, synthetic.labels())
    assert edited[50, 50] == synthetic.AREA_B
    assert edited[50, 225] == 0
    assert edited[50, 125] == synthetic.LAYER_2
    assert sided is not None and (sided[50, 50], sided[50, 225]) == (RIGHT_SIDE, UNKNOWN_SIDE)
    assert int(sides.min()) == RIGHT_SIDE
    assert apply_label_edits(labels, [])[0] is labels


def test_edits_are_kept_per_section_and_the_screen_is_shown_the_edited_labels(
    client: Client, aligned: Path
) -> None:
    section = {"project": str(aligned), "section": "s1"}

    before = _result(client, "review.labels.get", section)
    saved = _result(client, "review.labels.set", {**section, "edits": [ERASE_B, LAYER_1_TO_B]})

    assert (before["width"], before["height"], before["edits"]) == (300, 100, [])
    assert saved["edits"] == [ERASE_B, LAYER_1_TO_B]
    assert _result(client, "review.labels.get", section) == saved
    kept = json.loads(label_edits_path(Project.open(aligned), "s1").read_text(encoding="utf-8"))
    assert kept == {"version": 1, "edits": [ERASE_B, LAYER_1_TO_B]}
    assert _result(client, "view.label_at", {**section, "x": 225, "y": 10})["id"] == 0
    assert _result(client, "view.label_at", {**section, "x": 50, "y": 10})["acronym"] == "B"
    other = {**section, "section": "s2"}
    assert _result(client, "view.label_at", {**other, "x": 225, "y": 10})["acronym"] == "B"
    history = (aligned / "history.jsonl").read_text(encoding="utf-8").splitlines()
    assert json.loads(history[-1])["of"] == "labels"
    regions = _result(client, "view.regions", {"project": str(aligned)})["regions"]
    assert {"id": synthetic.AREA_B, "acronym": "B", "name": "Area B"} in regions


@pytest.mark.parametrize(
    "edit",
    [
        {"kind": "erase", "polygon": [[0, 0], [10, 0]]},
        {"kind": "erase", "polygon": [[0, 0], [301, 0], [10, 10]]},
        {"kind": "erase", "region": synthetic.AREA_B, "polygon": [[0, 0], [10, 0], [10, 10]]},
        {"kind": "repaint", "polygon": [[0, 0], [10, 0], [10, 10]]},
        {"kind": "repaint", "region": 4242, "polygon": [[0, 0], [10, 0], [10, 10]]},
        {"kind": "smear", "polygon": [[0, 0], [10, 0], [10, 10]]},
    ],
    ids=["two corners", "outside", "erased region", "no region", "unknown region", "kind"],
)
def test_an_edit_that_cannot_be_applied_is_refused_and_nothing_is_kept(
    client: Client, aligned: Path, edit: dict[str, Any]
) -> None:
    section = {"project": str(aligned), "section": "s1"}

    refused = client.call("review.labels.set", {**section, "edits": [edit]})

    assert refused["error"]["code"] == -32602
    assert not label_edits_path(Project.open(aligned), "s1").exists()


def test_count_reads_the_edited_labels_and_falls_due_when_they_change(aligned: Path) -> None:
    def count() -> dict[str, list[dict[str, str]]]:
        params = project_params_model("count").model_validate(
            {"project": aligned, "pixel_size_um": synthetic.PIXEL_SIZE_UM}
        )
        run_in_project(
            "count",
            BelljarConfig(home_dir=aligned.parent / "home"),
            params,
            NoProgress(),
            lambda config: step_class("count")(config, atlas_provider=synthetic.atlas()),
        )
        rows = synthetic.read_table(aligned / "counts" / "count_results.csv")
        return {stem: [row for row in rows if row["section"] == stem] for stem in ("s1", "s2")}

    before = count()
    path = label_edits_path(Project.open(aligned), "s1")
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({"version": 1, "edits": [ERASE_B]}), encoding="utf-8")
    after = count()

    assert after["s1"] != before["s1"]
    assert after["s2"] == before["s2"]
    assert any("B" in row.values() for row in before["s1"])
    assert not any("B" in row.values() for row in after["s1"])
