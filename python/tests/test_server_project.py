"""What the project methods of the JSON-RPC server take and answer."""

from __future__ import annotations

import json
import threading
from typing import TYPE_CHECKING, Any

import pytest

from belljar import server as server_module
from belljar.config import BelljarConfig
from belljar.io import project as project_module
from belljar.io.project import HISTORY_FILE, PROJECT_FILE, STEPS, Project
from belljar.server import BelljarServer
from tests.project_images import write_folder
from tests.server_client import TIME_LIMIT, Client, HeldJob

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

INVALID_PARAMS = -32602

DEFAULT_SETTINGS = {
    "pixel_size_um": None,
    "detection_pixel_size_um": None,
    "age": "adult",
    "image_type": "auto",
    "hemispheres": "whole",
}


@pytest.fixture
def server(tmp_path: Path) -> BelljarServer:
    # Opening or making a project writes the recent projects into the home of the server.
    return BelljarServer(BelljarConfig(home_dir=tmp_path / "home"))


@pytest.fixture
def client(server: BelljarServer) -> Iterator[Client]:
    with Client(server) as client:
        yield client


@pytest.fixture
def images(tmp_path: Path) -> Path:
    return write_folder(tmp_path / "raw", ["s10.png", "s2.png", "s1.png"])


@pytest.fixture
def folder(tmp_path: Path, images: Path) -> Path:
    Project.create(tmp_path / "project", images)
    return tmp_path / "project"


class HeldRead:
    """Holds the reading of one image until the test lets it go on.

    Attributes:
        release: Set by the test to let the reading go on.
        read: The names of the images whose reading was started, in order.
    """

    def __init__(self, name: str) -> None:
        self._name = name
        self._held = threading.Event()
        self._read_section = project_module._read_section
        self.release = threading.Event()
        self.read: list[str] = []

    def read_section(self, source: Path) -> Any:
        self.read.append(source.name)
        if source.name == self._name:
            self._held.set()
            assert self.release.wait(TIME_LIMIT), "the test never released the reading"
        return self._read_section(source)

    def wait_until_held(self) -> None:
        assert self._held.wait(TIME_LIMIT), "the image was never read"


@pytest.fixture
def held_at_s2(monkeypatch: pytest.MonkeyPatch) -> HeldRead:
    held = HeldRead("s2.png")
    monkeypatch.setattr(project_module, "_read_section", held.read_section)
    return held


def _result(client: Client, method: str, params: dict[str, Any]) -> Any:
    response = client.call(method, params)
    assert "error" not in response, response
    return response["result"]


def _refused(client: Client, method: str, params: Any) -> dict[str, Any]:
    response = client.call(method, params)
    assert response["error"]["code"] == INVALID_PARAMS, response
    return response["error"]


class TestCreate:
    def test_create_from_a_folder_of_images_returns_the_project(
        self, client: Client, tmp_path: Path, images: Path
    ) -> None:
        folder = tmp_path / "p"

        created = _result(client, "project.create", {"folder": str(folder), "images": str(images)})

        assert created["folder"] == str(folder)
        assert created["schema_version"] == 2
        assert created["name"] == "p"
        assert created["settings"] == DEFAULT_SETTINGS
        assert [section["stem"] for section in created["sections"]] == ["s1", "s2", "s10"]
        assert created["sections"][0] == {
            "stem": "s1",
            "source": str(images / "s1.png"),
            "width": 8,
            "height": 6,
            "channels": 1,
            "bit_depth": 8,
            "planes": 1,
            "size_bytes": (images / "s1.png").stat().st_size,
            "detection": None,
            "steps": {},
        }
        assert (folder / PROJECT_FILE).is_file()

    def test_create_from_a_list_of_images_with_a_name_and_settings(
        self, client: Client, tmp_path: Path, images: Path
    ) -> None:
        created = _result(
            client,
            "project.create",
            {
                "folder": str(tmp_path / "p"),
                "images": [str(images / "s10.png"), str(images / "s2.png")],
                "name": "Pilot",
                "settings": {
                    "pixel_size_um": 0.65,
                    "age": "p7_10",
                    "image_type": "fluorescence",
                    "hemispheres": "left",
                },
            },
        )

        assert created["name"] == "Pilot"
        assert [section["stem"] for section in created["sections"]] == ["s2", "s10"]
        assert created["settings"] == {
            "pixel_size_um": 0.65,
            "detection_pixel_size_um": None,
            "age": "p7_10",
            "image_type": "fluorescence",
            "hemispheres": "left",
        }

    @pytest.mark.parametrize(
        ("change", "named"),
        [
            ({"images": None}, "images"),
            ({"folder": None}, "folder"),
            ({"colour": "red"}, "colour"),
            ({"settings": {"hemispheres": "middle"}}, "settings.hemispheres"),
            ({"settings": {"atlas": "allen"}}, "settings.atlas"),
            ({"settings": {"pixel_size_um": -1}}, "settings.pixel_size_um"),
        ],
    )
    def test_params_that_do_not_fit_are_invalid_params_and_make_nothing(
        self, client: Client, tmp_path: Path, images: Path, change: dict, named: str
    ) -> None:
        params = {"folder": str(tmp_path / "p"), "images": str(images), **change}
        params = {key: value for key, value in params.items() if value is not None}

        error = _refused(client, "project.create", params)

        assert named in error["message"]
        assert named in error["data"]
        assert not (tmp_path / "p").exists()

    def test_folder_that_holds_a_project_is_invalid_params(
        self, client: Client, folder: Path, images: Path
    ) -> None:
        error = _refused(client, "project.create", {"folder": str(folder), "images": str(images)})

        assert "already holds a project" in error["message"]

    def test_images_that_are_not_there_are_invalid_params(
        self, client: Client, tmp_path: Path
    ) -> None:
        error = _refused(
            client,
            "project.create",
            {"folder": str(tmp_path / "p"), "images": str(tmp_path / "nowhere")},
        )

        assert "does not exist" in error["message"]


class TestCreateAsAJob:
    def test_each_image_is_reported_under_the_id_of_the_request(
        self, client: Client, tmp_path: Path, images: Path
    ) -> None:
        request_id = client.request(
            "project.create", {"folder": str(tmp_path / "p"), "images": str(images)}
        )
        response = client.response()

        assert response["id"] == request_id
        assert [
            (sent["current"], sent["total"], sent["message"], sent["section"])
            for sent in client.progress(request_id)
        ] == [
            (0, 3, "Reading s1.png", "s1"),
            (1, 3, "Reading s2.png", "s2"),
            (2, 3, "Reading s10.png", "s10"),
            (3, 3, "Project created", None),
        ]

    def test_create_without_an_id_is_not_run(
        self, client: Client, tmp_path: Path, images: Path
    ) -> None:
        client.notify("project.create", {"folder": str(tmp_path / "p"), "images": str(images)})

        assert client.response()["error"]["code"] == -32600
        assert client.call("ping")["result"] == "pong"
        assert not (tmp_path / "p").exists()

    def test_control_methods_are_answered_while_the_images_are_read(
        self, client: Client, tmp_path: Path, images: Path, held_at_s2: HeldRead
    ) -> None:
        request_id = client.request(
            "project.create", {"folder": str(tmp_path / "p"), "images": str(images)}
        )
        held_at_s2.wait_until_held()

        assert client.call("ping")["result"] == "pong"
        held_at_s2.release.set()

        assert client.response()["id"] == request_id
        assert (tmp_path / "p" / PROJECT_FILE).is_file()

    def test_cancelled_create_stops_before_the_next_image_and_leaves_nothing(
        self, client: Client, tmp_path: Path, images: Path, held_at_s2: HeldRead
    ) -> None:
        request_id = client.request(
            "project.create", {"folder": str(tmp_path / "deep" / "p"), "images": str(images)}
        )
        held_at_s2.wait_until_held()

        assert client.call("cancel", {"id": request_id})["result"] == {"cancelled": True}
        held_at_s2.release.set()
        response = client.response()

        assert response["id"] == request_id
        assert response["error"] == {"code": -32800, "message": "Request cancelled"}
        assert held_at_s2.read == ["s1.png", "s2.png"]
        assert not (tmp_path / "deep").exists()

    def test_image_that_cannot_be_read_is_invalid_params_and_leaves_nothing(
        self, client: Client, tmp_path: Path, images: Path
    ) -> None:
        (images / "s5.png").write_bytes(b"not a png")

        error = _refused(
            client, "project.create", {"folder": str(tmp_path / "p"), "images": str(images)}
        )

        assert "s5.png cannot be read as an image" in error["message"]
        assert not (tmp_path / "p").exists()

    def test_create_that_cannot_be_written_is_an_internal_error_and_leaves_nothing(
        self, client: Client, tmp_path: Path, images: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def fail(self: Project, *args: object, **kwargs: object) -> None:
            raise OSError("the disk is full")

        monkeypatch.setattr(project_module, "_append", fail)

        response = client.call(
            "project.create", {"folder": str(tmp_path / "p"), "images": str(images)}
        )

        assert response["error"]["code"] == -32603
        assert response["error"]["message"] == "the disk is full"
        assert not (tmp_path / "p").exists()


class TestOpen:
    def test_open_returns_the_content_of_the_project_file(
        self, client: Client, folder: Path
    ) -> None:
        Project.open(folder).mark("align", "s2", "done", {"overlap": 0.5})

        opened = _result(client, "project.open", {"folder": str(folder)})

        assert opened == {"folder": str(folder), **json.loads((folder / PROJECT_FILE).read_text())}
        assert opened["sections"][1]["steps"] == {
            "align": {"status": "done", "summary": {"overlap": 0.5}}
        }

    def test_open_leaves_the_sections_out_when_they_are_not_wanted(
        self, client: Client, folder: Path
    ) -> None:
        whole = _result(client, "project.open", {"folder": str(folder)})

        short = _result(client, "project.open", {"folder": str(folder), "sections": False})

        assert "sections" not in short
        assert short == {key: value for key, value in whole.items() if key != "sections"}
        assert _result(client, "project.open", {"folder": str(folder), "sections": True}) == whole

    def test_sections_that_are_no_yes_or_no_are_invalid_params(
        self, client: Client, folder: Path
    ) -> None:
        _refused(client, "project.open", {"folder": str(folder), "sections": "none"})

    def test_folder_without_a_project_is_invalid_params(
        self, client: Client, tmp_path: Path
    ) -> None:
        error = _refused(client, "project.open", {"folder": str(tmp_path)})

        assert "holds no project" in error["message"]

    def test_folder_that_is_a_file_is_invalid_params(self, client: Client, tmp_path: Path) -> None:
        (tmp_path / "p").write_text("")

        error = _refused(client, "project.open", {"folder": str(tmp_path / "p")})

        assert "holds no project" in error["message"]

    def test_project_file_that_cannot_be_read_is_invalid_params(
        self, client: Client, tmp_path: Path
    ) -> None:
        (tmp_path / PROJECT_FILE).mkdir()

        error = _refused(client, "project.open", {"folder": str(tmp_path)})

        assert "project.json cannot be read" in error["message"]

    def test_newer_schema_version_is_refused_with_a_clear_message(
        self, client: Client, folder: Path
    ) -> None:
        written = json.loads((folder / PROJECT_FILE).read_text())
        written["schema_version"] = 3
        (folder / PROJECT_FILE).write_text(json.dumps(written))

        error = _refused(client, "project.open", {"folder": str(folder)})

        assert "written by a newer Belljar (schema version 3)" in error["message"]
        assert "up to schema version 2" in error["message"]

    def test_unknown_field_in_the_project_file_is_refused(
        self, client: Client, folder: Path
    ) -> None:
        written = json.loads((folder / PROJECT_FILE).read_text())
        written["colour"] = "red"
        (folder / PROJECT_FILE).write_text(json.dumps(written))

        error = _refused(client, "project.open", {"folder": str(folder)})

        assert "colour: Extra inputs are not permitted" in error["message"]

    @pytest.mark.parametrize("params", [{}, {"folder": 3}, {"folder": "/p", "deep": True}, [1]])
    def test_params_that_do_not_fit_are_invalid_params(self, client: Client, params: Any) -> None:
        _refused(client, "project.open", params)

    def test_server_goes_on_after_a_refusal(self, client: Client, tmp_path: Path) -> None:
        _refused(client, "project.open", {"folder": str(tmp_path)})

        assert client.call("ping")["result"] == "pong"


class TestStatus:
    def test_status_counts_the_sections_of_each_step(self, client: Client, folder: Path) -> None:
        project = Project.open(folder)
        project.mark("sharpen", "s1", "done")
        project.mark("sharpen", "s2", "done")
        project.mark("align", "s1", "failed", {"error": "no tissue found"})

        status = _result(client, "project.status", {"folder": str(folder)})

        untouched = {"pending": 3, "done": 0, "failed": 0}
        assert status == {
            "folder": str(folder),
            "name": "project",
            "section_count": 3,
            "steps": {
                "max_projection": untouched,
                "sharpen": {"pending": 1, "done": 2, "failed": 0},
                "estimate": untouched,
                "align": {"pending": 2, "done": 0, "failed": 1},
                "detect": untouched,
                "count": untouched,
            },
        }

    def test_status_by_section_gives_every_step_of_every_section_in_order(
        self, client: Client, folder: Path
    ) -> None:
        Project.open(folder).mark("align", "s2", "done", {"overlap": 0.5})

        status = _result(client, "project.status", {"folder": str(folder), "sections": True})

        pending = {"status": "pending", "summary": {}}
        assert status["sections"] == [
            {"stem": "s1", "steps": dict.fromkeys(STEPS, pending)},
            {
                "stem": "s2",
                "steps": {
                    **dict.fromkeys(STEPS, pending),
                    "align": {"status": "done", "summary": {"overlap": 0.5}},
                },
            },
            {"stem": "s10", "steps": dict.fromkeys(STEPS, pending)},
        ]

    def test_status_tells_what_the_file_says_though_no_output_is_there(
        self, client: Client, folder: Path
    ) -> None:
        Project.open(folder).mark("sharpen", "s1", "done")

        status = _result(client, "project.status", {"folder": str(folder)})

        assert status["steps"]["sharpen"]["done"] == 1

    def test_sections_that_is_not_a_boolean_is_invalid_params(
        self, client: Client, folder: Path
    ) -> None:
        error = _refused(client, "project.status", {"folder": str(folder), "sections": "some"})

        assert "sections" in error["data"]


class TestSetOrder:
    def test_order_is_set_and_written(self, client: Client, folder: Path) -> None:
        order = ["s10", "s1", "s2"]

        result = _result(client, "project.set_order", {"folder": str(folder), "order": order})

        assert result == {"order": order}
        assert [section.stem for section in Project.open(folder).state.sections] == order
        last = json.loads((folder / HISTORY_FILE).read_text().splitlines()[-1])
        assert (last["event"], last["order"]) == ("order", order)

    @pytest.mark.parametrize(
        ("order", "problem"),
        [
            (["s1", "s2"], "left out: s10"),
            (["s1", "s2", "s10", "s3"], "not in the project: s3"),
            (["s1", "s1", "s2", "s10"], "named more than once"),
        ],
    )
    def test_order_that_is_not_every_section_once_is_invalid_params(
        self, client: Client, folder: Path, order: list[str], problem: str
    ) -> None:
        before = (folder / PROJECT_FILE).read_bytes()

        error = _refused(client, "project.set_order", {"folder": str(folder), "order": order})

        assert problem in error["message"]
        assert (folder / PROJECT_FILE).read_bytes() == before

    def test_order_that_is_not_a_list_of_stems_is_invalid_params(
        self, client: Client, folder: Path
    ) -> None:
        error = _refused(client, "project.set_order", {"folder": str(folder), "order": [1, 2, 3]})

        assert "order.0" in error["data"]


class TestSetSettings:
    def test_partial_update_is_merged_into_the_settings(self, client: Client, folder: Path) -> None:
        first = _result(
            client,
            "project.set_settings",
            {"folder": str(folder), "settings": {"pixel_size_um": 0.65}},
        )
        second = _result(
            client,
            "project.set_settings",
            {"folder": str(folder), "settings": {"age": "p28_55"}},
        )

        assert first == {**DEFAULT_SETTINGS, "pixel_size_um": 0.65}
        assert second == {
            **DEFAULT_SETTINGS,
            "pixel_size_um": 0.65,
            "age": "p28_55",
        }
        assert Project.open(folder).state.settings.model_dump(mode="json") == second

    @pytest.mark.parametrize(
        ("settings", "named"),
        [
            ({"image_type": "darkfield"}, "image_type"),
            ({"atlas": "allen"}, "atlas"),
            ({"pixel_size_um": 0}, "pixel_size_um"),
            ({"age": {"min_days": 4, "max_days": 14}}, "age"),
            ({"age": "p3"}, "age"),
        ],
    )
    def test_settings_that_do_not_fit_are_invalid_params_and_change_nothing(
        self, client: Client, folder: Path, settings: dict, named: str
    ) -> None:
        before = (folder / PROJECT_FILE).read_bytes()

        error = _refused(
            client, "project.set_settings", {"folder": str(folder), "settings": settings}
        )

        assert named in error["data"]
        assert (folder / PROJECT_FILE).read_bytes() == before


class TestAbsolutePaths:
    @pytest.mark.parametrize(
        "method",
        [
            "project.create",
            "project.open",
            "project.status",
            "project.set_order",
            "project.set_settings",
            "project.check",
        ],
    )
    @pytest.mark.parametrize("given", ["", ".", "project", "../project"])
    def test_folder_that_is_empty_or_relative_is_invalid_params(
        self,
        client: Client,
        folder: Path,
        images: Path,
        monkeypatch: pytest.MonkeyPatch,
        method: str,
        given: str,
    ) -> None:
        monkeypatch.chdir(folder.parent)
        params = {
            "project.create": {"images": str(images)},
            "project.set_order": {"order": ["s10", "s2", "s1"]},
            "project.set_settings": {"settings": {"hemispheres": "left"}},
        }.get(method, {})
        before = (folder / PROJECT_FILE).read_bytes()

        error = _refused(client, method, {"folder": given, **params})

        assert "folder: Value error, an absolute path is required" in error["data"]
        assert (folder / PROJECT_FILE).read_bytes() == before

    @pytest.mark.parametrize("images", ["", "raw", ["raw/s1.png"], ["/raw/s1.png", "s2.png"]])
    def test_images_that_are_empty_or_relative_are_invalid_params(
        self, client: Client, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, images: Any
    ) -> None:
        write_folder(tmp_path / "raw", ["s1.png", "s2.png"])
        monkeypatch.chdir(tmp_path)

        error = _refused(
            client, "project.create", {"folder": str(tmp_path / "p"), "images": images}
        )

        assert "an absolute path is required" in error["data"]
        assert not (tmp_path / "p").exists()


class TestCheckOfSharedOutputs:
    def test_missing_output_that_sections_share_is_one_mismatch_without_a_section(
        self, client: Client, folder: Path
    ) -> None:
        project = Project.open(folder)
        for stem in ("s1", "s2", "s10"):
            project.mark("count", stem, "done")

        checked = _result(client, "project.check", {"folder": str(folder)})

        assert checked["mismatches"] == [
            {
                "kind": "output_missing",
                "section": None,
                "step": "count",
                "path": str(folder / "counts" / "count_results.csv"),
            }
        ]


class TestLock:
    @pytest.mark.parametrize(
        ("method", "change"),
        [
            ("project.set_order", {"order": ["s10", "s2", "s1"]}),
            ("project.set_settings", {"settings": {"hemispheres": "left"}}),
        ],
    )
    def test_change_is_read_and_written_under_the_lock_of_the_folder(
        self,
        client: Client,
        folder: Path,
        monkeypatch: pytest.MonkeyPatch,
        method: str,
        change: dict[str, Any],
    ) -> None:
        events: list[str] = []
        lock = project_module.project_lock(folder)
        opened = Project.open
        save = Project._save

        class Recording:
            def __enter__(self) -> None:
                lock.acquire()
                events.append("locked")

            def __exit__(self, *exc_info: object) -> None:
                events.append("unlocked")
                lock.release()

        def recording_open(folder: Path) -> Project:
            events.append("read")
            return opened(folder)

        def recording_save(self: Project) -> None:
            events.append("written")
            save(self)

        monkeypatch.setattr(server_module, "project_lock", lambda folder: Recording())
        monkeypatch.setattr(Project, "open", recording_open)
        monkeypatch.setattr(Project, "_save", recording_save)
        _result(client, method, {"folder": str(folder), **change})

        assert events == ["locked", "read", "written", "unlocked"]


class TestCheck:
    def test_project_whose_files_agree_with_it_is_consistent(
        self, client: Client, folder: Path
    ) -> None:
        assert _result(client, "project.check", {"folder": str(folder)}) == {
            "consistent": True,
            "mismatches": [],
        }

    def test_mismatches_are_reported_and_nothing_is_changed(
        self, client: Client, folder: Path, images: Path
    ) -> None:
        Project.open(folder).mark("sharpen", "s1", "done")
        (folder / "detections" / "s2.pkl").write_bytes(b"")
        (images / "s10.png").unlink()
        state = (folder / PROJECT_FILE).read_bytes()
        history = (folder / HISTORY_FILE).read_bytes()

        checked = _result(client, "project.check", {"folder": str(folder)})

        assert checked == {
            "consistent": False,
            "mismatches": [
                {
                    "kind": "output_missing",
                    "section": "s1",
                    "step": "sharpen",
                    "path": str(folder / "sharpened" / "s1.tif"),
                },
                {
                    "kind": "output_unrecorded",
                    "section": "s2",
                    "step": "detect",
                    "path": str(folder / "detections" / "s2.pkl"),
                },
                {
                    "kind": "source_missing",
                    "section": "s10",
                    "step": None,
                    "path": str(images / "s10.png"),
                },
            ],
        }
        assert (folder / PROJECT_FILE).read_bytes() == state
        assert (folder / HISTORY_FILE).read_bytes() == history


class TestControl:
    def test_project_methods_are_answered_while_a_job_runs(
        self, server: BelljarServer, client: Client, folder: Path
    ) -> None:
        job = HeldJob()
        server.register_job("test.held", job.accept)
        held = client.request("test.held")
        job.wait_until_held()

        status = _result(client, "project.status", {"folder": str(folder)})
        job.release.set()

        assert status["section_count"] == 3
        assert client.response()["id"] == held

    def test_notification_is_carried_out_and_not_answered(
        self, client: Client, folder: Path
    ) -> None:
        client.notify("project.set_order", {"folder": str(folder), "order": ["s10", "s2", "s1"]})

        assert client.call("ping")["result"] == "pong"
        assert [section.stem for section in Project.open(folder).state.sections] == [
            "s10",
            "s2",
            "s1",
        ]
