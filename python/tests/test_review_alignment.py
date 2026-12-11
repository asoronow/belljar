"""The review of the alignment: its verdicts in the project, the outlines shown, and the count."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

import pytest

from belljar.atlas import factory
from belljar.config import BelljarConfig
from belljar.io.project import Project
from belljar.io.review import alignment_review_path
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
    images = [write_png(raw / f"{stem}.png") for stem in STEMS]
    project = Project.create(tmp_path / "brain", images, detection_images=images)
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
            {"section": "s1", "aligned": True, "review": None, "region": "A"},
            {"section": "s2", "aligned": True, "review": None, "region": "A"},
            {"section": "s3", "aligned": False, "review": None, "region": "A"},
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
