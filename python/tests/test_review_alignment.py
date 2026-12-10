"""The review of the alignment: its verdicts in the project, the outlines shown, and the count."""

from __future__ import annotations

import base64
import io
import json
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest
from PIL import Image

from belljar.atlas import factory
from belljar.config import BelljarConfig
from belljar.io.project import Project
from belljar.io.review import alignment_review_path, read_alignment_review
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

STEMS = ["s1", "s2", "s3"]


@pytest.fixture
def aligned(tmp_path: Path) -> Path:
    """A project of three sections, the first two aligned and with detections."""
    raw = tmp_path / "raw"
    raw.mkdir()
    project = Project.create(tmp_path / "brain", [write_png(raw / f"{stem}.png") for stem in STEMS])
    for folder in ("detections", "annotations"):
        (project.folder / folder).mkdir(exist_ok=True)
    for stem in STEMS[:2]:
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


def test_review_tells_of_every_section_whether_it_is_aligned_and_keeps_the_verdicts(
    client: Client, aligned: Path
) -> None:
    project = {"project": str(aligned)}

    before = _result(client, "review.alignment.get", project)
    after = _result(
        client, "review.alignment.set", {**project, "sections": {"s1": "accepted", "s2": "flagged"}}
    )
    cleared = _result(client, "review.alignment.set", {**project, "sections": {"s1": None}})

    assert before == {
        "sections": [
            {"section": "s1", "aligned": True, "review": None},
            {"section": "s2", "aligned": True, "review": None},
            {"section": "s3", "aligned": False, "review": None},
        ]
    }
    assert [told["review"] for told in after["sections"]] == ["accepted", "flagged", None]
    assert [told["review"] for told in cleared["sections"]] == [None, "flagged", None]
    assert _result(client, "review.alignment.get", project) == cleared
    assert json.loads(alignment_review_path(Project.open(aligned)).read_text()) == {
        "sections": {"s2": "flagged"}
    }
    history = [json.loads(line) for line in (aligned / "history.jsonl").read_text().splitlines()]
    assert [line["sections"] for line in history if line["event"] == "review"] == [
        {"s1": "accepted", "s2": "flagged"},
        {"s1": None},
    ]


def test_verdict_that_is_none_of_the_two_and_unknown_section_are_refused(
    client: Client, aligned: Path
) -> None:
    project = {"project": str(aligned)}

    wrong = client.call("review.alignment.set", {**project, "sections": {"s1": "fine"}})
    unknown = client.call("review.alignment.set", {**project, "sections": {"s9": "flagged"}})

    assert (wrong["error"]["code"], unknown["error"]["code"]) == (-32602, -32602)
    assert read_alignment_review(Project.open(aligned)) == {}


def test_outlines_of_the_labels_come_clear_but_for_the_borders_and_the_pointer_names_a_region(
    client: Client, aligned: Path
) -> None:
    section = {"project": str(aligned), "section": "s1"}
    labels = synthetic.labels()

    told = _result(client, "view.label_outlines", {**section, "max_size": 4096})
    small = _result(client, "view.label_outlines", {**section, "max_size": 64})
    inside = _result(client, "view.label_at", {**section, "x": 10, "y": 60})
    unaligned = client.call("view.label_outlines", {**section, "section": "s3"})
    outside = client.call("view.label_at", {**section, "x": -1, "y": 0})

    image = Image.open(io.BytesIO(base64.b64decode(told["outlines_png"])))
    pixels = np.asarray(image)
    assert (told["label_width"], told["label_height"]) == labels.shape[::-1] == image.size
    assert image.mode == "RGBA" and 0 < (pixels[..., 3] == 255).mean() < 0.2
    assert set(np.unique(pixels[..., 3])) == {0, 255}
    assert max(small["width"], small["height"]) == 64
    assert small["label_width"] == told["label_width"]
    assert inside["id"] == int(labels[60, 10])
    assert inside["acronym"] == synthetic.STRUCTURES[inside["id"]]["acronym"]
    assert (unaligned["error"]["code"], outside["error"]["code"]) == (-32602, -32602)


def test_count_leaves_a_flagged_section_out_and_says_so(client: Client, aligned: Path) -> None:
    project = {"project": str(aligned)}

    def count() -> Any:
        params = project_params_model("count").model_validate(
            {"project": aligned, "pixel_size_um": synthetic.PIXEL_SIZE_UM}
        )
        return run_in_project(
            "count",
            BelljarConfig(home_dir=aligned.parent / "home"),
            params,
            NoProgress(),
            lambda config: step_class("count")(config, atlas_provider=synthetic.atlas()),
        )

    def counted() -> set[str]:
        rows = synthetic.read_table(aligned / "counts" / "count_results.csv")
        return {row["section"] for row in rows}

    count()
    both = counted()
    _result(client, "review.alignment.set", {**project, "sections": {"s2": "flagged"}})
    result = count()

    assert both == {"s1", "s2"} and counted() == {"s1"}
    assert result.sections is not None
    assert result.sections[1] == {
        "section": "s2",
        "outcome": "skipped",
        "reason": "flagged",
        "error": "The section is flagged in the review of the alignment.",
    }
    assert result.metrics["sections_flagged"] == 1
    assert "1 flagged section is left out: s2" in result.warnings
    _result(client, "review.alignment.set", {**project, "sections": {"s2": "accepted"}})
    count()
    assert counted() == {"s1", "s2"}
