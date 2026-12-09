"""What the project methods of the JSON-RPC server take and answer."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

import pytest

from belljar.io.project import HISTORY_FILE, PROJECT_FILE, STEPS, Project
from belljar.server import BelljarServer
from tests.project_images import write_folder
from tests.server_client import Client, HeldJob

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

INVALID_PARAMS = -32602

DEFAULT_SETTINGS = {
    "pixel_size_um": None,
    "age": "adult",
    "image_type": "auto",
    "hemispheres": "both",
}


@pytest.fixture
def server() -> BelljarServer:
    return BelljarServer()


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
        assert created["schema_version"] == 1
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
                    "age": {"min_days": 4, "max_days": 14},
                    "image_type": "fluorescence",
                    "hemispheres": "one",
                },
            },
        )

        assert created["name"] == "Pilot"
        assert [section["stem"] for section in created["sections"]] == ["s2", "s10"]
        assert created["settings"] == {
            "pixel_size_um": 0.65,
            "age": {"min_days": 4, "max_days": 14},
            "image_type": "fluorescence",
            "hemispheres": "one",
        }

    @pytest.mark.parametrize(
        ("change", "named"),
        [
            ({"images": None}, "images"),
            ({"folder": None}, "folder"),
            ({"colour": "red"}, "colour"),
            ({"settings": {"hemispheres": "left"}}, "settings.hemispheres"),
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

    def test_folder_without_a_project_is_invalid_params(
        self, client: Client, tmp_path: Path
    ) -> None:
        error = _refused(client, "project.open", {"folder": str(tmp_path)})

        assert "holds no project" in error["message"]

    def test_newer_schema_version_is_refused_with_a_clear_message(
        self, client: Client, folder: Path
    ) -> None:
        written = json.loads((folder / PROJECT_FILE).read_text())
        written["schema_version"] = 3
        (folder / PROJECT_FILE).write_text(json.dumps(written))

        error = _refused(client, "project.open", {"folder": str(folder)})

        assert "written by a newer Belljar (schema version 3)" in error["message"]
        assert "up to schema version 1" in error["message"]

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
            {"folder": str(folder), "settings": {"age": {"min_days": 4, "max_days": 14}}},
        )

        assert first == {**DEFAULT_SETTINGS, "pixel_size_um": 0.65}
        assert second == {
            **DEFAULT_SETTINGS,
            "pixel_size_um": 0.65,
            "age": {"min_days": 4, "max_days": 14},
        }
        assert Project.open(folder).state.settings.model_dump(mode="json") == second

    def test_one_end_of_an_age_range_can_be_set_alone(self, client: Client, folder: Path) -> None:
        params = {"folder": str(folder), "settings": {"age": {"min_days": 4, "max_days": 14}}}
        _result(client, "project.set_settings", params)

        settings = _result(
            client,
            "project.set_settings",
            {"folder": str(folder), "settings": {"age": {"max_days": 28}}},
        )

        assert settings["age"] == {"min_days": 4, "max_days": 28}

    @pytest.mark.parametrize(
        ("settings", "named"),
        [
            ({"image_type": "darkfield"}, "image_type"),
            ({"atlas": "allen"}, "atlas"),
            ({"pixel_size_um": 0}, "pixel_size_um"),
            ({"age": {"min_days": 14}}, "age"),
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
