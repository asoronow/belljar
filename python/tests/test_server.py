"""How the JSON-RPC server reads, runs jobs, cancels and shuts down; what it says of the machine."""

from __future__ import annotations

import json
import sys
import threading
import types
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest
import tifffile as tiff

from belljar.atlas.files import ATLAS_FILES
from belljar.config import AtlasConfig, BelljarConfig
from belljar.io import model_files
from belljar.io.model_files import ANKOU, CHAOSDRUID, PREDICTOR, REGISTRATION_WEIGHTS
from belljar.io.project import Project
from belljar.pipeline import max_projection
from belljar.server import BelljarServer
from tests.server_client import TIME_LIMIT, Client, HeldJob

if TYPE_CHECKING:
    from collections.abc import Iterator

    from belljar.atlas.files import AtlasFile
    from belljar.io.model_files import WeightFile
    from tests.weights_source import LocalSource

CANCELLED = {"code": -32800, "message": "Request cancelled"}
CREDITS = Path(__file__).parents[2] / "shell" / "credits.json"
NOT_RECORDED = "not recorded"


@pytest.fixture
def server(tmp_path: Path) -> BelljarServer:
    return BelljarServer(BelljarConfig(home_dir=tmp_path / "home"))


@pytest.fixture
def client(server: BelljarServer) -> Iterator[Client]:
    with Client(server) as client:
        yield client


def _held(server: BelljarServer, method: str, result: Any = "done") -> HeldJob:
    job = HeldJob(result)
    server.register_job(method, job.accept)
    return job


def _result(request_id: Any, result: Any) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "result": result, "id": request_id}


def _error(request_id: Any, error: dict[str, Any]) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "error": error, "id": request_id}


def _download(file_name: str, received: int, size: int) -> dict:
    return {
        "current": received,
        "total": size,
        "message": f"Downloading {file_name}",
        "section": None,
        "eta_seconds": None,
    }


def _decode(file_name: str, done: int, needed: int) -> dict:
    return {
        "current": done,
        "total": needed,
        "message": f"Decoding {file_name} into the cache",
        "section": None,
        "eta_seconds": None,
    }


def _torch(*, cuda: bool, name: str = "", mps: bool = False) -> types.ModuleType:
    """A stand-in for torch that has only what telling of a GPU takes."""
    torch = types.ModuleType("torch")
    torch.cuda = types.SimpleNamespace(
        is_available=lambda: cuda, get_device_name=lambda index: name
    )
    torch.backends = types.SimpleNamespace(mps=types.SimpleNamespace(is_available=lambda: mps))
    return torch


class TestProtocol:
    def test_line_that_is_not_json_is_a_parse_error_with_a_null_id(self, client: Client) -> None:
        client.send_line("{not json")
        response = client.response()

        assert response["error"]["code"] == -32700
        assert response["error"]["message"].startswith("Parse error: ")
        assert response["id"] is None

    def test_unknown_method_is_method_not_found(self, client: Client) -> None:
        response = client.call("pipeline.nonsense")

        assert response["error"] == {
            "code": -32601,
            "message": "Method not found: pipeline.nonsense",
        }

    def test_collating_is_no_method_of_the_server(self, client: Client, tmp_path: Path) -> None:
        response = client.call("pipeline.collate", {"project": str(tmp_path)})

        assert response["error"] == {
            "code": -32601,
            "message": "Method not found: pipeline.collate",
        }

    def test_params_that_do_not_fit_are_invalid_params_with_a_line_per_problem(
        self, client: Client
    ) -> None:
        response = client.call("pipeline.sharpen", {"radius": "wide"})

        assert response["error"]["code"] == -32602
        assert response["error"]["message"] == (
            "Invalid params for pipeline.sharpen: project: Field required; radius: Input "
            "should be a valid number, unable to parse string as a number"
        )
        assert response["error"]["data"].splitlines() == [
            "project: Field required",
            "radius: Input should be a valid number, unable to parse string as a number",
        ]

    @pytest.mark.parametrize(
        "request_,problem",
        [
            ({"id": 1, "method": "ping"}, 'jsonrpc must be "2.0"'),
            ({"jsonrpc": "2.0", "id": 1}, "method must be a string"),
        ],
    )
    def test_object_that_is_not_a_request_is_an_invalid_request_under_its_id(
        self, client: Client, request_: dict[str, Any], problem: str
    ) -> None:
        assert client.exchange(request_) == _error(
            1, {"code": -32600, "message": f"Invalid Request: {problem}"}
        )

    def test_notification_gets_no_response(self, client: Client) -> None:
        client.notify("ping")
        client.notify("pipeline.nonsense")
        request_id = client.request("ping")
        assert client.read() == {"jsonrpc": "2.0", "result": "pong", "id": request_id}


class TestConfig:
    def test_set_partial_update(self, server: BelljarServer, client: Client) -> None:
        response = client.call("config.set", {"dense_registration": {"field_iterations": 7}})
        assert response["result"]["dense_registration"]["field_iterations"] == 7
        assert server.config.dense_registration.field_iterations == 7
        assert server.config.dense_registration.polish_iterations == 40

    def test_set_unknown_key_is_invalid_params(self, client: Client) -> None:
        response = client.call("config.set", {"dense_registration": {"rigid_learning_rate": 1.0}})
        assert response["error"]["code"] == -32602
        assert "rigid_learning_rate" in response["error"]["message"]


class TestJobs:
    @pytest.fixture
    def stacks(self, tmp_path: Path) -> Path:
        """A project of three stacks of two planes."""
        raw = tmp_path / "raw"
        raw.mkdir()
        images = []
        for name in ("s1", "s2", "s3"):
            images.append(raw / f"{name}.tif")
            tiff.imwrite(images[-1], np.ones((2, 8, 8), dtype=np.uint8))
        return Project.create(tmp_path / "stacks", images).folder

    def test_step_reports_each_section_by_name_with_the_time_left_once_one_has_finished(
        self, client: Client, stacks: Path
    ) -> None:
        response = client.call("pipeline.max_projection", {"project": str(stacks)})

        assert response["result"]["metrics"] == {
            "sections_done": 3,
            "sections_skipped": 0,
            "sections_failed": 0,
        }
        sent = client.progress(response["id"])
        assert [(report["current"], report["total"], report["section"]) for report in sent] == [
            (0, 3, "s1"),
            (1, 3, "s2"),
            (2, 3, "s3"),
            (3, 3, None),
        ]
        assert [report["message"] for report in sent] == [
            "Processing s1",
            "Processing s2",
            "Processing s3",
            "Done",
        ]
        assert sent[0]["eta_seconds"] is None
        assert all(
            isinstance(report["eta_seconds"], float) and report["eta_seconds"] >= 0
            for report in sent[1:3]
        )
        assert sent[3]["eta_seconds"] is None

    def test_cancel_of_a_running_step_stops_it_before_its_next_section(
        self, client: Client, stacks: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        in_the_second = threading.Event()
        go_on = threading.Event()
        project = max_projection.max_project_file

        def stopping_in_the_second(path: Path, **how: Any) -> Any:
            if path.name == "s2.tif":
                in_the_second.set()
                assert go_on.wait(TIME_LIMIT)
            return project(path, **how)

        monkeypatch.setattr(max_projection, "max_project_file", stopping_in_the_second)
        out = stacks / "max"
        job_id = client.request("pipeline.max_projection", {"project": str(stacks)})
        assert in_the_second.wait(TIME_LIMIT)

        cancel_id = client.request("cancel", {"id": job_id})
        cancelled = client.response()
        go_on.set()
        stopped = client.response()

        assert cancelled == _result(cancel_id, {"cancelled": True})
        outcomes = [told["outcome"] for told in stopped["error"].pop("data")["sections"]]
        assert outcomes == ["done", "done", "cancelled"]
        assert stopped == _error(job_id, CANCELLED)
        assert [report["section"] for report in client.progress(job_id)] == ["s1", "s2"]
        assert sorted(path.name for path in out.iterdir()) == ["s1.tif", "s2.tif"]
        assert tiff.imread(out / "s2.tif").shape == (8, 8)
        assert client.call("cancel", {"id": job_id})["result"] == {"cancelled": False}

    def test_shutdown_answers_then_cancels_the_running_job_and_drops_the_queued_ones(
        self, server: BelljarServer
    ) -> None:
        running = _held(server, "test.running")
        queued = _held(server, "test.queued")
        client = Client(server).__enter__()
        running_id = client.request("test.running")
        running.wait_until_held()
        queued_ids = [client.request("test.queued"), client.request("test.queued")]

        shutdown_id = client.request("shutdown")
        frames = [client.response() for _ in range(3)]
        client.request("ping")
        running.release.set()
        last = client.response()
        client.wait_until_stopped()

        assert frames == [
            _result(shutdown_id, None),
            _error(queued_ids[0], CANCELLED),
            _error(queued_ids[1], CANCELLED),
        ]
        assert last == _error(running_id, CANCELLED)
        assert running.finished is False
        assert queued.ran is False
        client.assert_nothing_more_was_written()


class TestMachine:
    @pytest.fixture
    def models_dir(self, tmp_path: Path) -> Path:
        return tmp_path / "home" / "models"

    def test_cuda_device_is_reported_with_its_name(
        self, client: Client, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setitem(sys.modules, "torch", _torch(cuda=True, name="Tesla T4"))

        assert client.call("system.status")["result"]["gpu"] == {
            "available": True,
            "kind": "cuda",
            "name": "Tesla T4",
        }

    def test_status_describes_every_weight_file(
        self,
        small_registry: tuple[WeightFile, WeightFile],
        weights_source: LocalSource,
        client: Client,
        models_dir: Path,
    ) -> None:
        sam, dinov2 = small_registry

        response = client.call("models.status")

        assert response["result"]["models_dir"] == str(models_dir)
        assert response["result"]["files"][0] == {
            "name": "sam_small",
            "title": "Test weights sam_small.pth",
            "file_name": "sam_small.pth",
            "path": str(models_dir / "sam_small.pth"),
            "state": "missing",
            "size": sam.size,
            "size_on_disk": None,
            "sha256": sam.sha256,
            "url": sam.url,
            "licence": "Apache-2.0",
        }
        assert [file["name"] for file in response["result"]["files"]] == [
            "sam_small",
            "dinov2_small",
        ]
        assert weights_source.requests == []

    def test_status_lists_the_pipeline_weights_after_those_of_the_registration(
        self,
        small_registry: tuple[WeightFile, WeightFile],
        monkeypatch: pytest.MonkeyPatch,
        client: Client,
    ) -> None:
        monkeypatch.setattr(model_files, "PIPELINE_WEIGHTS", (PREDICTOR, CHAOSDRUID, ANKOU))

        files = client.call("models.status")["result"]["files"]

        assert [file["name"] for file in files] == [
            *(weight.name for weight in small_registry),
            "predictor",
            "chaosdruid",
            "ankou",
        ]
        assert [file["state"] for file in files] == ["missing"] * 5
        url = "https://storage.googleapis.com/belljar_updates/models/chaosdruid.pt"
        assert files[3]["url"] == url

    def test_fetch_downloads_the_files_and_reports_their_status(
        self,
        small_registry: tuple[WeightFile, WeightFile],
        client: Client,
        models_dir: Path,
    ) -> None:
        sam, dinov2 = small_registry

        response = client.call("models.fetch")

        result = response["result"]
        assert result["success"] is True
        assert result["errors"] == []
        assert result["models_dir"] == str(models_dir)
        assert [file["state"] for file in result["files"]] == ["verified", "verified"]
        assert [file["size_on_disk"] for file in result["files"]] == [sam.size, dinov2.size]
        assert (models_dir / dinov2.file_name).stat().st_size == dinov2.size

    def test_fetch_reports_a_file_it_could_not_get_and_fetches_the_others(
        self,
        weights_source: LocalSource,
        monkeypatch: pytest.MonkeyPatch,
        client: Client,
    ) -> None:
        absent = weights_source.unserved_weight(b"not served", "absent.pth")
        served = weights_source.weight(b"served", "served.safetensors")
        monkeypatch.setattr(model_files, "REGISTRATION_WEIGHTS", (absent, served))

        response = client.call("models.fetch")

        result = response["result"]
        assert result["success"] is False
        assert len(result["errors"]) == 1
        assert "absent.pth could not be downloaded" in result["errors"][0]
        assert [file["state"] for file in result["files"]] == ["missing", "verified"]


class TestAtlas:
    @pytest.fixture
    def atlas_files_dir(self, tmp_path: Path) -> Path:
        return tmp_path / "home" / "nrrd"

    @pytest.fixture
    def atlas_cache_dir(self, tmp_path: Path) -> Path:
        return tmp_path / "home" / "atlas_cache"

    @pytest.fixture
    def server(self, tmp_path: Path) -> BelljarServer:
        return BelljarServer(
            BelljarConfig(
                home_dir=tmp_path / "home", atlas=AtlasConfig(atlas_name="allen_ccfv3_2022_10um")
            )
        )

    def test_fetch_downloads_and_decodes_the_files_and_reports_their_status(
        self,
        small_atlas_files: tuple[AtlasFile, AtlasFile, AtlasFile],
        client: Client,
        atlas_files_dir: Path,
        atlas_cache_dir: Path,
    ) -> None:
        annotation, averaged, _ = small_atlas_files

        response = client.call("atlas.fetch")

        result = response["result"]
        assert result["success"] is True
        assert result["errors"] == []
        assert result["atlas_files_dir"] == str(atlas_files_dir)
        assert [file["state"] for file in result["files"]] == ["verified", "verified"]
        assert [file["size_on_disk"] for file in result["files"]] == [
            annotation.size,
            averaged.size,
        ]
        assert [file["cache_built"] for file in result["files"]] == [True, True]
        assert sorted(file["cache_path"] for file in result["files"]) == sorted(
            str(path) for path in atlas_cache_dir.iterdir()
        )
        assert all(
            sent["method"] == "progress" and "id" not in sent for sent in client.notifications
        )
        assert len(client.notifications) == 9
        assert client.progress(response["id"]) == [
            _download("annotation_small.nrrd", 0, annotation.size),
            _download("annotation_small.nrrd", annotation.size, annotation.size),
            _download("averaged_small.nrrd", 0, averaged.size),
            _download("averaged_small.nrrd", averaged.size, averaged.size),
            _decode("annotation_small.nrrd", 0, 1),
            _decode("annotation_small.nrrd", 1, 1),
            _decode("averaged_small.nrrd", 0, 1),
            _decode("averaged_small.nrrd", 1, 1),
        ]


def _credited() -> dict[str, dict[str, Any]]:
    data = json.loads(CREDITS.read_text(encoding="utf-8"))["data"]
    return {entry["id"]: entry for entry in data}


def _letters(text: str) -> str:
    """The letters and digits of a licence, so "CC-BY-4.0" and "CC BY 4.0" read the same."""
    return "".join(character for character in text.lower() if character.isalnum())


@pytest.mark.parametrize(
    "registered", (*ATLAS_FILES, *REGISTRATION_WEIGHTS), ids=lambda registered: registered.name
)
def test_a_credit_states_the_licence_of_its_registration(registered: Any) -> None:
    entry = _credited()[registered.name]

    if registered.licence == NOT_RECORDED:
        assert entry["licence"] is None
        assert entry["source"] is None
    else:
        assert entry["licence"] is not None
        assert _letters(registered.licence) in _letters(entry["licence"])
