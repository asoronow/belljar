"""What the server remembers of the projects it opened or made."""

from __future__ import annotations

import json
import os
import shutil
from datetime import datetime
from typing import TYPE_CHECKING, Any

import pytest

from belljar.config import BelljarConfig
from belljar.io import recent_projects
from belljar.io.project import PROJECT_FILE, Project
from belljar.io.recent_projects import BAD_SUFFIX, RECENT_FILE, RECENT_LIMIT
from belljar.server import BelljarServer
from tests.project_images import write_folder
from tests.server_client import Client

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

INVALID_PARAMS = -32602
CANCELLED = -32800


@pytest.fixture
def home(tmp_path: Path) -> Path:
    return tmp_path / "home"


@pytest.fixture
def server(home: Path) -> BelljarServer:
    return BelljarServer(BelljarConfig(home_dir=home))


@pytest.fixture
def client(server: BelljarServer) -> Iterator[Client]:
    with Client(server) as client:
        yield client


@pytest.fixture
def images(tmp_path: Path) -> Path:
    return write_folder(tmp_path / "raw", ["s2.png", "s1.png"])


def _project(tmp_path: Path, images: Path, name: str) -> Path:
    Project.create(tmp_path / name, images)
    return tmp_path / name


def _recent(client: Client) -> list[dict[str, Any]]:
    response = client.call("projects.recent")
    assert "error" not in response, response
    return response["result"]["projects"]


def _open(client: Client, folder: Path) -> None:
    assert "result" in client.call("project.open", {"folder": str(folder)})


def test_no_project_is_recent_before_one_is_opened_and_no_file_is_made(
    client: Client, home: Path
) -> None:
    assert _recent(client) == []
    assert not home.exists()


def test_opening_a_project_records_its_folder_name_and_time(
    client: Client, tmp_path: Path, images: Path, home: Path
) -> None:
    folder = _project(tmp_path, images, "brain 1")

    _open(client, folder)

    (entry,) = _recent(client)
    assert entry["folder"] == os.path.realpath(folder)
    assert entry["name"] == "brain 1"
    assert entry["missing"] is False
    assert datetime.fromisoformat(entry["last_opened"]).utcoffset() is not None
    assert sorted(path.name for path in home.iterdir()) == [RECENT_FILE]


def test_creating_a_project_records_it_under_the_name_it_was_given(
    client: Client, tmp_path: Path, images: Path
) -> None:
    folder = tmp_path / "made"

    response = client.call(
        "project.create", {"folder": str(folder), "images": str(images), "name": "Cohort A"}
    )

    assert "result" in response, response
    assert [(entry["folder"], entry["name"]) for entry in _recent(client)] == [
        (os.path.realpath(folder), "Cohort A")
    ]


def test_creation_that_is_refused_records_nothing(
    client: Client, tmp_path: Path, images: Path, home: Path
) -> None:
    folder = _project(tmp_path, images, "taken")

    response = client.call("project.create", {"folder": str(folder), "images": str(images)})

    assert response["error"]["code"] == INVALID_PARAMS
    assert _recent(client) == []
    assert not home.exists()


def test_creation_that_is_cancelled_records_nothing(
    server: BelljarServer,
    client: Client,
    tmp_path: Path,
    images: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from belljar.io import project as project_module

    request_id = None
    read_section = project_module._read_section

    def cancel_then_read(source: Path) -> Any:
        client.request("cancel", {"id": request_id})
        return read_section(source)

    monkeypatch.setattr(project_module, "_read_section", cancel_then_read)
    request_id = client.request(
        "project.create", {"folder": str(tmp_path / "made"), "images": str(images)}
    )

    responses = [client.response(), client.response()]

    cancelled = next(response for response in responses if response["id"] == request_id)
    assert cancelled["error"]["code"] == CANCELLED
    assert _recent(client) == []


def test_opening_that_is_refused_records_nothing(client: Client, tmp_path: Path) -> None:
    (tmp_path / "empty").mkdir()

    response = client.call("project.open", {"folder": str(tmp_path / "empty")})

    assert response["error"]["code"] == INVALID_PARAMS
    assert _recent(client) == []


def test_projects_are_listed_newest_first_and_one_opened_again_moves_to_the_head_once(
    client: Client, tmp_path: Path, images: Path
) -> None:
    folders = [_project(tmp_path, images, name) for name in ("a", "b", "c")]
    for folder in folders:
        _open(client, folder)

    _open(client, folders[0])

    assert [entry["name"] for entry in _recent(client)] == ["a", "c", "b"]


def test_folder_written_another_way_is_the_same_project(
    client: Client, tmp_path: Path, images: Path
) -> None:
    folder = _project(tmp_path, images, "a")
    _open(client, folder)

    _open(client, tmp_path / "raw" / ".." / "a")

    assert len(_recent(client)) == 1


def test_project_opened_through_a_link_is_the_one_entry_of_its_real_folder(
    client: Client, tmp_path: Path, images: Path
) -> None:
    folder = _project(tmp_path, images, "a")
    link = tmp_path / "link"
    link.symlink_to(folder, target_is_directory=True)

    _open(client, link)
    _open(client, folder)
    _open(client, link)

    assert [entry["folder"] for entry in _recent(client)] == [os.path.realpath(folder)]
    assert client.call("projects.forget", {"folder": str(link)})["result"] == {"forgotten": True}
    assert _recent(client) == []


def test_folder_spelled_in_another_case_is_the_same_project_where_the_disk_says_so(
    client: Client, tmp_path: Path, images: Path
) -> None:
    folder = _project(tmp_path, images, "Brain")
    other = tmp_path / "BRAIN"
    if not other.exists():
        pytest.skip("the filesystem tells names apart by their case")

    _open(client, folder)
    _open(client, other)

    assert len(_recent(client)) == 1
    assert client.call("projects.forget", {"folder": str(folder)})["result"] == {"forgotten": True}
    assert _recent(client) == []


def test_list_keeps_the_fifty_opened_last(home: Path, tmp_path: Path) -> None:
    for index in range(RECENT_LIMIT + 3):
        recent_projects.record(home, tmp_path / f"p{index}", f"p{index}")

    names = [entry["name"] for entry in recent_projects.listed(home)]

    assert len(names) == RECENT_LIMIT
    assert names[0] == f"p{RECENT_LIMIT + 2}"
    assert names[-1] == "p3"


def test_project_whose_file_is_gone_stays_on_the_list_marked_missing(
    client: Client, tmp_path: Path, images: Path
) -> None:
    kept = _project(tmp_path, images, "kept")
    deleted = _project(tmp_path, images, "deleted")
    emptied = _project(tmp_path, images, "emptied")
    for folder in (kept, deleted, emptied):
        _open(client, folder)

    shutil.rmtree(deleted)
    (emptied / PROJECT_FILE).unlink()

    assert [(entry["name"], entry["missing"]) for entry in _recent(client)] == [
        ("emptied", True),
        ("deleted", True),
        ("kept", False),
    ]


def test_listing_reads_no_project_and_lists_no_folder(
    client: Client, tmp_path: Path, images: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = _project(tmp_path, images, "a")
    _open(client, folder)
    (folder / PROJECT_FILE).write_text("not a project any more", encoding="utf-8")

    def refuse(*args: object, **kwargs: object) -> None:
        raise AssertionError("a folder was listed")

    monkeypatch.setattr(os, "scandir", refuse)
    monkeypatch.setattr(os, "listdir", refuse)
    monkeypatch.setattr(Project, "open", refuse)

    assert [(entry["name"], entry["missing"]) for entry in _recent(client)] == [("a", False)]


def test_forgetting_takes_the_folder_off_the_list_and_touches_nothing_in_it(
    client: Client, tmp_path: Path, images: Path
) -> None:
    kept = _project(tmp_path, images, "kept")
    forgotten = _project(tmp_path, images, "forgotten")
    _open(client, kept)
    _open(client, forgotten)
    before = sorted(path.name for path in forgotten.iterdir())

    response = client.call("projects.forget", {"folder": str(forgotten)})

    assert response["result"] == {"forgotten": True}
    assert [entry["name"] for entry in _recent(client)] == ["kept"]
    assert sorted(path.name for path in forgotten.iterdir()) == before


def test_forgetting_a_project_that_is_missing_works_and_one_never_listed_is_told_so(
    client: Client, tmp_path: Path, images: Path
) -> None:
    folder = _project(tmp_path, images, "gone")
    _open(client, folder)
    shutil.rmtree(folder)

    assert client.call("projects.forget", {"folder": str(folder)})["result"] == {"forgotten": True}
    assert client.call("projects.forget", {"folder": str(folder)})["result"] == {"forgotten": False}
    assert _recent(client) == []


@pytest.mark.parametrize("params", [{}, {"folder": "relative/folder"}, {"folder": 3}, None])
def test_forgetting_needs_an_absolute_folder(client: Client, params: Any) -> None:
    assert client.call("projects.forget", params)["error"]["code"] == INVALID_PARAMS


@pytest.mark.parametrize(
    "content",
    ["not json", "[]", '{"schema_version": 1, "projects": "none"}', ""],
    ids=["not json", "not an object", "no list", "empty"],
)
def test_file_that_is_no_list_is_moved_aside_before_a_new_list_is_written(
    client: Client, tmp_path: Path, images: Path, home: Path, content: str
) -> None:
    home.mkdir()
    (home / RECENT_FILE).write_text(content, encoding="utf-8")
    folder = _project(tmp_path, images, "a")

    assert _recent(client) == []
    assert (home / RECENT_FILE).read_text(encoding="utf-8") == content
    _open(client, folder)

    assert [entry["name"] for entry in _recent(client)] == ["a"]
    assert (home / (RECENT_FILE + BAD_SUFFIX)).read_text(encoding="utf-8") == content


def test_list_that_cannot_be_read_is_not_written_over(
    client: Client, tmp_path: Path, images: Path, home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    kept = _project(tmp_path, images, "kept")
    _open(client, kept)
    before = (home / RECENT_FILE).read_bytes()
    read_bytes = type(home).read_bytes

    def refuse(path: Path) -> bytes:
        if path.name == RECENT_FILE:
            raise PermissionError(13, "Permission denied", str(path))
        return read_bytes(path)

    monkeypatch.setattr(type(home), "read_bytes", refuse)
    opened = client.call("project.open", {"folder": str(_project(tmp_path, images, "other"))})
    listing = client.call("projects.recent")
    forgetting = client.call("projects.forget", {"folder": str(kept)})
    monkeypatch.undo()

    assert opened["result"]["name"] == "other"
    assert listing["error"]["message"] == "The list of recent projects cannot be read"
    assert forgetting["error"]["message"] == "The list of recent projects cannot be read"
    assert (home / RECENT_FILE).read_bytes() == before
    assert not (home / (RECENT_FILE + BAD_SUFFIX)).exists()
    assert [entry["name"] for entry in _recent(client)] == ["kept"]


def test_list_of_a_newer_version_is_read_and_its_unknown_fields_kept(
    client: Client, tmp_path: Path, images: Path, home: Path
) -> None:
    old = _project(tmp_path, images, "old")
    home.mkdir()
    newer = {
        "schema_version": 2,
        "pinned": [str(old)],
        "projects": [
            {
                "folder": str(old),
                "name": "old",
                "last_opened": "2026-01-01T00:00:00+00:00",
                "colour": "teal",
            }
        ],
    }
    (home / RECENT_FILE).write_text(json.dumps(newer), encoding="utf-8")

    assert [entry["name"] for entry in _recent(client)] == ["old"]
    _open(client, _project(tmp_path, images, "new"))

    written = json.loads((home / RECENT_FILE).read_text(encoding="utf-8"))
    assert written["schema_version"] == 2
    assert written["pinned"] == [str(old)]
    assert [entry["name"] for entry in written["projects"]] == ["new", "old"]
    assert written["projects"][1]["colour"] == "teal"
    assert not (home / (RECENT_FILE + BAD_SUFFIX)).exists()


def test_entry_that_makes_no_sense_is_passed_over_and_the_others_kept(
    client: Client, tmp_path: Path, home: Path
) -> None:
    home.mkdir()
    good = [
        {"folder": str(tmp_path / name), "name": name, "last_opened": "2026-01-01T00:00:00+00:00"}
        for name in ("a", "b")
    ]
    entries = [good[0], {"folder": 3, "name": "bad"}, "text", good[1]]
    (home / RECENT_FILE).write_text(json.dumps({"projects": entries}), encoding="utf-8")

    assert [entry["name"] for entry in _recent(client)] == ["a", "b"]
    assert not (home / (RECENT_FILE + BAD_SUFFIX)).exists()


def test_forgetting_says_plainly_when_the_list_cannot_be_written(
    client: Client, tmp_path: Path, images: Path, home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = _project(tmp_path, images, "a")
    _open(client, folder)

    def refuse(*args: object, **kwargs: object) -> None:
        raise PermissionError(13, "Permission denied")

    monkeypatch.setattr("belljar.io.atomic.os.replace", refuse)
    response = client.call("projects.forget", {"folder": str(folder)})
    monkeypatch.undo()

    assert response["error"]["message"] == "The list of recent projects cannot be written"
    assert [entry["name"] for entry in _recent(client)] == ["a"]


def test_list_is_written_whole_and_leaves_no_part_file(
    client: Client, tmp_path: Path, images: Path, home: Path
) -> None:
    for name in ("a", "b"):
        _open(client, _project(tmp_path, images, name))

    assert sorted(path.name for path in home.iterdir()) == [RECENT_FILE]
    assert json.loads((home / RECENT_FILE).read_text(encoding="utf-8"))["schema_version"] == 1


def test_project_opens_when_the_list_cannot_be_written(
    client: Client, tmp_path: Path, images: Path, home: Path
) -> None:
    home.write_text("a file where the home should be", encoding="utf-8")
    folder = _project(tmp_path, images, "a")

    response = client.call("project.open", {"folder": str(folder)})

    assert response["result"]["name"] == "a"
    assert home.read_text(encoding="utf-8") == "a file where the home should be"


def test_list_follows_the_home_the_settings_name(
    client: Client, tmp_path: Path, images: Path, home: Path
) -> None:
    _open(client, _project(tmp_path, images, "a"))
    other = tmp_path / "other home"

    client.call("config.set", {"home_dir": str(other)})

    assert _recent(client) == []
    _open(client, _project(tmp_path, images, "b"))
    assert [entry["name"] for entry in _recent(client)] == ["b"]
    assert (other / RECENT_FILE).is_file()
