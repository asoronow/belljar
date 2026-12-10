"""What the methods that review the positions of the sections take and answer."""

from __future__ import annotations

import json
from dataclasses import asdict
from typing import TYPE_CHECKING, Any

import pytest

from belljar.config import BelljarConfig
from belljar.io.project import HISTORY_FILE, Project
from belljar.pipeline.project_run import estimate_file
from belljar.server import BelljarServer
from belljar.types import (
    ADULT_FIRST_PLANE,
    ADULT_LAST_PLANE,
    ADULT_POSITION_ATLAS,
    SliceAlignment,
)
from tests.project_images import write_folder
from tests.server_client import Client

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

INVALID_PARAMS = -32602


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


@pytest.fixture
def client(tmp_path: Path) -> Iterator[Client]:
    with Client(BelljarServer(BelljarConfig(home_dir=tmp_path / "home"))) as client:
        yield client


@pytest.fixture
def folder(tmp_path: Path) -> Path:
    images = write_folder(tmp_path / "raw", ["s1.png", "s2.png", "s3.png"])
    Project.create(tmp_path / "project", images)
    return tmp_path / "project"


def _result(client: Client, method: str, params: dict[str, Any]) -> Any:
    response = client.call(method, params)
    assert "error" not in response, response
    return response["result"]


def _refused(client: Client, method: str, params: Any) -> str:
    response = client.call(method, params)
    assert response["error"]["code"] == INVALID_PARAMS, response
    return response["error"]["message"]


def _position(section: str, ap: float, x: float = 2.0, y: float = -1.5) -> dict[str, Any]:
    return {"section": section, "ap": ap, "angle_x": x, "angle_y": y, "angles_linked": True}


def test_get_tells_the_estimated_positions_in_the_order_of_the_project(
    client: Client, folder: Path
) -> None:
    write_estimates(folder, ["s2", "s1"])

    got = _result(client, "review.positions.get", {"folder": str(folder)})

    assert got == {
        "sections": [
            {
                "section": "s1",
                "ap": 450.0,
                "angle_x": 2.0,
                "angle_y": -1.5,
                "angles_linked": True,
                "hemisphere": "W",
                "tilt_model": "rotation",
                "source": "estimated",
            },
            {
                "section": "s2",
                "ap": 400.0,
                "angle_x": 2.0,
                "angle_y": -1.5,
                "angles_linked": True,
                "hemisphere": "W",
                "tilt_model": "rotation",
                "source": "estimated",
            },
        ],
        "ap_range": [ADULT_FIRST_PLANE, ADULT_LAST_PLANE],
        "angle_range": [-30.0, 30.0],
        "reviewed": False,
    }


def test_set_writes_the_positions_the_align_step_reads_and_marks_them_reviewed(
    client: Client, folder: Path
) -> None:
    path = write_estimates(folder, ["s1", "s2"])
    history_before = (folder / HISTORY_FILE).read_text().splitlines()
    untouched = (folder / "estimates" / "s2.json").read_bytes()

    answered = _result(
        client,
        "review.positions.set",
        {"folder": str(folder), "sections": [_position("s1", 410.5, 3.0), _position("s2", 450.0)]},
    )

    assert [(row["section"], row["ap"], row["source"]) for row in answered["sections"]] == [
        ("s1", 410.5, "edited"),
        ("s2", 450.0, "estimated"),
    ]
    assert answered["reviewed"] is True
    assert answered == _result(client, "review.positions.get", {"folder": str(folder)})
    written = json.loads(path.read_text())
    assert written["metadata"] == {"total_sections": 2}
    assert [row["ap_position"] for row in written["alignments"]] == [410.5, 450.0]
    assert json.loads((folder / "estimates" / "review.json").read_text())["edited"] == ["s1"]
    assert (folder / "estimates" / "s2.json").read_bytes() == untouched
    placed = json.loads(estimate_file(Project.open(folder), "s1").read_text())
    assert placed["positions_atlas"] == asdict(ADULT_POSITION_ATLAS)
    first = SliceAlignment(**placed["alignment"])
    assert (first.ap_position, first.x_angle, first.anchoring_vectors) == (410.5, 3.0, None)
    history = (folder / HISTORY_FILE).read_text().splitlines()
    assert len(history) == len(history_before) + 1
    assert {**json.loads(history[-1]), "time": None} == {
        "time": None,
        "event": "positions",
        "sections": 2,
        "edited": 1,
    }


@pytest.mark.parametrize(
    ("sections", "said"),
    [
        ([_position("s3", 400.0)], "s3 has no estimated position"),
        ([_position("s1", 400.0), _position("s1", 401.0)], "named twice"),
        ([_position("s1", -1.0)], "outside the brain"),
        ([_position("s1", 1e9)], "outside the brain"),
        ([_position("s1", 400.0, 31.0)], "beyond 30"),
        ([_position("s1", 400.0, 0.0, -30.5)], "beyond 30"),
        ([{**_position("s1", 400.0), "ap": "front"}], "ap"),
        ([{**_position("s1", 400.0), "region": "A"}], "region"),
    ],
)
def test_set_refuses_what_does_not_fit_and_writes_nothing(
    client: Client, folder: Path, sections: list[dict[str, Any]], said: str
) -> None:
    write_estimates(folder, ["s1", "s2"])
    path = folder / "estimates" / "s1.json"
    before = path.read_bytes()
    history = (folder / HISTORY_FILE).read_bytes()

    message = _refused(
        client, "review.positions.set", {"folder": str(folder), "sections": sections}
    )

    assert said in message
    assert path.read_bytes() == before
    assert (folder / HISTORY_FILE).read_bytes() == history


def test_project_without_estimates_or_with_unreadable_ones_is_refused(
    client: Client, folder: Path
) -> None:
    params = {"folder": str(folder)}

    assert "have not been estimated" in _refused(client, "review.positions.get", params)
    (folder / "estimates").mkdir(exist_ok=True)
    (folder / "estimates" / "s1.json").write_text('{"alignment": {"section_name": 1}}')
    assert "not a file of estimates" in _refused(client, "review.positions.get", params)
    assert "not a file of estimates" in _refused(
        client, "review.positions.set", {**params, "sections": []}
    )
