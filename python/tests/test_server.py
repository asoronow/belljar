"""What the methods of the JSON-RPC server take and answer.

How the server reads, queues, cancels and shuts down is in
``test_server_conformance.py``.
"""

import dataclasses
import shutil
import subprocess
import sys
import types
from collections.abc import Iterator
from pathlib import Path

import pytest

from belljar.atlas.files import AtlasFile
from belljar.config import AtlasConfig, BelljarConfig
from belljar.pipeline.align import AlignStep
from belljar.pipeline.params import AlignParams
from belljar.registration.device import preferred_device
from belljar.registration.weights import WeightFile
from belljar.server import BelljarServer
from belljar.types import PositionAtlas, StepResult
from tests.atlas_source import BrainGlobe
from tests.server_client import Client
from tests.weights_source import LocalSource


@pytest.fixture
def server() -> BelljarServer:
    return BelljarServer()


@pytest.fixture
def client(server: BelljarServer) -> Iterator[Client]:
    with Client(server) as client:
        yield client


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


class TestInvalidParams:
    def test_missing_field_is_invalid_params(self, client: Client) -> None:
        response = client.call("pipeline.count", {"predictions_dir": "/p", "output_dir": "/o"})
        assert response["error"]["code"] == -32602
        assert "annotations_dir" in response["error"]["message"]
        assert "annotations_dir" in response["error"]["data"]

    @pytest.mark.parametrize("stated", [{}, {"pixel_size_um": 0}, {"pixel_size_um": None}])
    def test_count_without_a_pixel_size_above_zero_is_invalid_params(
        self, client: Client, stated: dict
    ) -> None:
        response = client.call(
            "pipeline.count",
            {"predictions_dir": "/p", "annotations_dir": "/a", "output_dir": "/o", **stated},
        )
        assert response["error"]["code"] == -32602
        assert response["error"]["data"].startswith("pixel_size_um: ")
        assert client.notifications == []

    def test_unknown_field_is_invalid_params(self, client: Client) -> None:
        response = client.call(
            "pipeline.count",
            {
                "predictions_dir": "/p",
                "annotations_dir": "/a",
                "output_dir": "/o",
                "pixel_size_um": 0.65,
                "structure_map": {},
            },
        )
        assert response["error"]["code"] == -32602
        assert "structure_map" in response["error"]["message"]

    def test_non_object_params_is_invalid_params(self, client: Client) -> None:
        response = client.call("pipeline.count", ["/p", "/a", "/o"])
        assert response["error"]["code"] == -32602

    def test_params_are_refused_when_the_request_is_read_and_no_progress_is_sent(
        self, client: Client
    ) -> None:
        client.call("pipeline.count", {})
        assert client.notifications == []


class TestMethodDispatch:
    def test_unknown_method(self, client: Client) -> None:
        request_id = client.request("pipeline.nonsense", {})
        response = client.response()
        assert response["error"]["code"] == -32601
        assert response["id"] == request_id

    def test_ping(self, client: Client) -> None:
        request_id = client.request("ping")
        assert client.response() == {"jsonrpc": "2.0", "result": "pong", "id": request_id}

    def test_notification_gets_no_response(self, client: Client) -> None:
        client.notify("ping")
        client.notify("pipeline.nonsense")
        request_id = client.request("ping")
        assert client.read() == {"jsonrpc": "2.0", "result": "pong", "id": request_id}


class TestValidate:
    def test_validate_reports_model_errors(self, client: Client) -> None:
        response = client.call(
            "pipeline.validate", {"step": "count", "params": {"output_dir": "/o"}}
        )
        result = response["result"]
        assert result["valid"] is False
        assert any("annotations_dir" in e for e in result["errors"])

    def test_validate_reports_filesystem_errors(self, client: Client, tmp_path) -> None:
        response = client.call(
            "pipeline.validate",
            {
                "step": "count",
                "params": {
                    "predictions_dir": str(tmp_path / "nope"),
                    "annotations_dir": str(tmp_path),
                    "output_dir": str(tmp_path / "out"),
                    "pixel_size_um": 0.65,
                },
            },
        )
        result = response["result"]
        assert result["valid"] is False
        assert any("does not exist" in e for e in result["errors"])

    def test_validate_passes_params_whose_inputs_are_there(self, client: Client, tmp_path) -> None:
        response = client.call(
            "pipeline.validate",
            {
                "step": "sharpen",
                "params": {"input_dir": str(tmp_path), "output_dir": str(tmp_path / "out")},
            },
        )
        assert response["result"] == {"valid": True, "errors": []}

    def test_validate_unknown_step_is_invalid_params(self, client: Client) -> None:
        response = client.call("pipeline.validate", {"step": "nonsense", "params": {}})
        assert response["error"]["code"] == -32602


class TestConfig:
    def test_set_partial_update(self, server: BelljarServer, client: Client) -> None:
        response = client.call("config.set", {"registration": {"rigid_iterations": 7}})
        assert response["result"]["registration"]["rigid_iterations"] == 7
        assert server.config.registration.rigid_iterations == 7
        assert server.config.registration.affine_iterations == 100

    def test_set_unknown_key_is_invalid_params(self, client: Client) -> None:
        response = client.call("config.set", {"registration": {"rigid_learning_rate": 1.0}})
        assert response["error"]["code"] == -32602
        assert "rigid_learning_rate" in response["error"]["message"]

    def test_get_returns_the_settings_as_they_were_set(self, client: Client) -> None:
        changed = client.call("config.set", {"align": {"torch_threads": 2}})
        assert client.call("config.get")["result"] == changed["result"]
        assert changed["result"]["align"]["torch_threads"] == 2


class TestAlign:
    """What ``pipeline.align`` takes beside its directories and alignments."""

    ROW = {"section_name": "s0", "ap_position": 10, "x_angle": 0.0, "y_angle": 0.0}

    @pytest.fixture
    def runs(self, monkeypatch: pytest.MonkeyPatch) -> list[tuple[BelljarConfig, AlignParams]]:
        """The settings and the params of every run of the align step, which does nothing."""
        seen: list[tuple[BelljarConfig, AlignParams]] = []

        def run(step: AlignStep, progress: object, params: AlignParams) -> StepResult:
            seen.append((step.config, params))
            return StepResult(success=True)

        monkeypatch.setattr(AlignStep, "run", run)
        return seen

    def _align(self, client: Client, **more: object) -> dict:
        params = {"input_dir": "/i", "output_dir": "/o", "alignments": [self.ROW], **more}
        return client.call("pipeline.align", params)

    def test_align_with_its_former_params_leaves_the_polarity_to_each_image(
        self, client: Client, runs: list[tuple[BelljarConfig, AlignParams]]
    ) -> None:
        response = self._align(client)

        assert response["result"]["success"] is True
        ((config, params),) = runs
        assert params.polarity == "auto"
        assert params.alignments[0].tilt_model == "rotation"
        assert config.align.fetch_weights is True

    def test_align_with_its_former_params_names_no_atlas_for_its_positions(
        self, client: Client, runs: list[tuple[BelljarConfig, AlignParams]]
    ) -> None:
        self._align(client)

        ((_, params),) = runs
        assert params.positions_atlas is None

    def test_align_takes_the_atlas_its_positions_are_stated_in(
        self, client: Client, runs: list[tuple[BelljarConfig, AlignParams]]
    ) -> None:
        stated = {
            "name": "demba_allen_seg_dev_mouse_p4_20um",
            "planes": 705,
            "first_plane": 69,
            "last_plane": 575,
        }

        response = self._align(client, positions_atlas=stated)

        assert response["result"]["success"] is True
        ((_, params),) = runs
        assert params.positions_atlas == PositionAtlas(
            "demba_allen_seg_dev_mouse_p4_20um", 705, 69, 575
        )

    def test_atlas_of_the_positions_without_its_planes_is_invalid_params(
        self, client: Client, runs: list[tuple[BelljarConfig, AlignParams]]
    ) -> None:
        response = self._align(client, positions_atlas={"name": "some_atlas"})

        assert response["error"]["code"] == -32602
        assert "positions_atlas" in response["error"]["message"]
        assert runs == []

    def test_align_takes_the_polarity_of_the_project_and_the_tilt_model_of_an_alignment(
        self, client: Client, runs: list[tuple[BelljarConfig, AlignParams]]
    ) -> None:
        response = client.call(
            "pipeline.align",
            {
                "input_dir": "/i",
                "output_dir": "/o",
                "alignments": [{**self.ROW, "tilt_model": "linear", "hemisphere": "L"}],
                "polarity": "brightfield",
            },
        )

        assert response["result"]["success"] is True
        ((_, params),) = runs
        assert params.polarity == "brightfield"
        assert params.alignments[0].tilt_model == "linear"

    def test_polarity_that_does_not_exist_is_invalid_params(
        self, client: Client, runs: list[tuple[BelljarConfig, AlignParams]]
    ) -> None:
        response = self._align(client, polarity="darkfield")

        assert response["error"]["code"] == -32602
        assert "polarity" in response["error"]["message"]
        assert runs == []

    def test_fetching_of_the_weights_is_switched_off_through_the_settings(
        self, client: Client, runs: list[tuple[BelljarConfig, AlignParams]]
    ) -> None:
        changed = client.call("config.set", {"align": {"fetch_weights": False}})
        self._align(client)

        assert changed["result"]["align"] == {
            "fetch_weights": False,
            "classical_fallback": True,
            "torch_threads": 4,
        }
        ((config, _),) = runs
        assert config.align.fetch_weights is False

    def test_step_is_kept_between_runs_and_made_again_when_the_settings_change(
        self, client: Client, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        steps: list[AlignStep] = []

        def run(step: AlignStep, progress: object, params: AlignParams) -> StepResult:
            steps.append(step)
            return StepResult(success=True)

        monkeypatch.setattr(AlignStep, "run", run)

        self._align(client)
        self._align(client)
        client.call("config.set", {"align": {"torch_threads": 2}})
        self._align(client)

        assert steps[0] is steps[1]
        assert steps[2] is not steps[0]
        assert [step.config.align.torch_threads for step in steps] == [4, 4, 2]

    def test_step_and_its_atlas_are_kept_when_the_settings_are_set_to_what_they_were(
        self, client: Client, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        steps: list[AlignStep] = []

        def run(step: AlignStep, progress: object, params: AlignParams) -> StepResult:
            steps.append(step)
            return StepResult(success=True)

        monkeypatch.setattr(AlignStep, "run", run)

        self._align(client)
        atlas = steps[0].atlas_provider
        client.call("config.set", {"align": {"torch_threads": 4}})
        client.call("config.set", {})
        self._align(client)
        client.call("config.set", {"align": {"torch_threads": 2}})
        client.call("config.set", {"align": {"torch_threads": 4}})
        self._align(client)

        assert steps[0] is steps[1] is steps[2]
        assert steps[2].atlas_provider is atlas

    def test_metrics_that_json_has_no_form_for_are_sent_as_built_in_numbers_and_null(
        self, client: Client, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import numpy as np

        def run(step: AlignStep, progress: object, params: AlignParams) -> StepResult:
            return StepResult(
                success=True,
                metrics={"dice": np.float32(0.5), "offset": float("nan"), "count": np.int64(3)},
            )

        monkeypatch.setattr(AlignStep, "run", run)

        assert self._align(client)["result"]["metrics"] == {
            "dice": 0.5,
            "offset": None,
            "count": 3,
        }


def _torch(*, cuda: bool, name: str = "", mps: bool = False) -> types.ModuleType:
    """A stand-in for torch that has only what telling of a GPU takes."""
    torch = types.ModuleType("torch")
    torch.cuda = types.SimpleNamespace(
        is_available=lambda: cuda, get_device_name=lambda index: name
    )
    torch.backends = types.SimpleNamespace(mps=types.SimpleNamespace(is_available=lambda: mps))
    return torch


NO_GPU = {"available": False, "kind": None, "name": None}


def _sysctl(monkeypatch: pytest.MonkeyPatch, answer: object) -> list[list[str]]:
    """Answer the question for the chip's name; an exception given is raised instead."""
    asked: list[list[str]] = []

    def run(command: list[str], **options: object) -> object:
        asked.append(command)
        if isinstance(answer, BaseException):
            raise answer
        return answer

    monkeypatch.setattr(subprocess, "run", run)
    return asked


class TestSystemStatus:
    @pytest.fixture
    def server(self, tmp_path: Path) -> BelljarServer:
        return BelljarServer(BelljarConfig(home_dir=tmp_path / "home"))

    def test_cuda_device_is_reported_with_its_name(
        self, client: Client, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setitem(sys.modules, "torch", _torch(cuda=True, name="Tesla T4"))

        assert client.call("system.status")["result"]["gpu"] == {
            "available": True,
            "kind": "cuda",
            "name": "Tesla T4",
        }

    def test_machine_without_cuda_has_no_gpu(
        self, client: Client, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setitem(sys.modules, "torch", _torch(cuda=False))

        assert client.call("system.status")["result"]["gpu"] == NO_GPU

    def test_apple_gpu_is_reported_with_the_name_of_its_chip(
        self, client: Client, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setitem(sys.modules, "torch", _torch(cuda=False, mps=True))
        told = subprocess.CompletedProcess([], 0, stdout="Apple M2 Pro\n", stderr="")
        asked = _sysctl(monkeypatch, told)

        assert client.call("system.status")["result"]["gpu"] == {
            "available": True,
            "kind": "mps",
            "name": "Apple M2 Pro",
        }
        assert asked == [["/usr/sbin/sysctl", "-n", "machdep.cpu.brand_string"]]

    @pytest.mark.parametrize(
        "answer",
        [
            subprocess.CompletedProcess([], 0, stdout="Intel(R) Core(TM) i9\n", stderr=""),
            subprocess.CompletedProcess([], 1, stdout="Apple M2\n", stderr="unknown oid"),
            subprocess.TimeoutExpired("sysctl", 2),
            FileNotFoundError("sysctl"),
        ],
        ids=["intel", "failed", "hung", "absent"],
    )
    def test_apple_gpu_whose_chip_is_not_told_has_a_general_name(
        self, client: Client, monkeypatch: pytest.MonkeyPatch, answer: object
    ) -> None:
        monkeypatch.setitem(sys.modules, "torch", _torch(cuda=False, mps=True))
        _sysctl(monkeypatch, answer)

        assert client.call("system.status")["result"]["gpu"] == {
            "available": True,
            "kind": "mps",
            "name": "Apple GPU",
        }

    @pytest.mark.parametrize(
        ("mps", "cuda", "kind"),
        [(True, True, "mps"), (True, False, "mps"), (False, True, "cuda"), (False, False, None)],
    )
    def test_gpu_told_of_is_the_device_the_registration_models_pick(
        self,
        client: Client,
        monkeypatch: pytest.MonkeyPatch,
        mps: bool,
        cuda: bool,
        kind: str | None,
    ) -> None:
        monkeypatch.setitem(sys.modules, "torch", _torch(cuda=cuda, name="T4", mps=mps))
        _sysctl(monkeypatch, FileNotFoundError("sysctl"))

        gpu = client.call("system.status")["result"]["gpu"]

        assert gpu["kind"] == kind
        assert (kind or "cpu") == preferred_device()

    def test_backend_that_raises_when_asked_is_no_gpu_and_no_error(
        self, client: Client, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def raises() -> bool:
            raise RuntimeError("MPS backend out of order")

        torch = _torch(cuda=True, name="Tesla T4")
        torch.backends.mps.is_available = raises
        monkeypatch.setitem(sys.modules, "torch", torch)

        assert client.call("system.status")["result"]["gpu"] == NO_GPU

    def test_torch_that_cannot_be_imported_is_no_gpu_and_no_error(
        self, client: Client, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setitem(sys.modules, "torch", None)

        assert client.call("system.status")["result"]["gpu"] == NO_GPU

    def test_torch_whose_import_fails_in_a_library_is_no_gpu_and_no_error(
        self, client: Client, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        class BrokenInstall:
            def find_spec(self, name: str, path: object = None, target: object = None) -> None:
                if name == "torch":
                    raise OSError("libcudnn.so.8: cannot open shared object file")

        monkeypatch.delitem(sys.modules, "torch", raising=False)
        monkeypatch.setattr(sys, "meta_path", [BrokenInstall(), *sys.meta_path])

        response = client.call("system.status")

        assert response["result"]["gpu"] == NO_GPU
        assert isinstance(response["result"]["disk"]["free_bytes"], int)

    @pytest.mark.parametrize("failing", ["is_available", "get_device_name"])
    def test_driver_that_raises_when_asked_is_no_gpu_and_no_error(
        self, client: Client, monkeypatch: pytest.MonkeyPatch, failing: str
    ) -> None:
        def raises(*args: object) -> None:
            raise RuntimeError("CUDA driver initialization failed")

        torch = _torch(cuda=True, name="Tesla T4")
        setattr(torch.cuda, failing, raises)
        monkeypatch.setitem(sys.modules, "torch", torch)

        assert client.call("system.status")["result"]["gpu"] == NO_GPU

    def test_free_space_is_that_of_the_nearest_directory_that_exists(
        self, client: Client, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setitem(sys.modules, "torch", _torch(cuda=False))
        asked: list[Path] = []
        usage = shutil.disk_usage(tmp_path)

        def disk_usage(path: Path) -> object:
            asked.append(Path(path))
            if not Path(path).exists():
                raise FileNotFoundError(path)
            return usage._replace(free=123_456)

        monkeypatch.setattr(shutil, "disk_usage", disk_usage)

        assert client.call("system.status")["result"]["disk"] == {
            "path": str(tmp_path / "home"),
            "free_bytes": 123_456,
        }
        assert asked == [tmp_path / "home", tmp_path]

    def test_free_space_that_cannot_be_told_is_null(
        self, client: Client, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setitem(sys.modules, "torch", _torch(cuda=False))

        def disk_usage(path: Path) -> object:
            raise PermissionError(path)

        monkeypatch.setattr(shutil, "disk_usage", disk_usage)

        assert client.call("system.status")["result"]["disk"]["free_bytes"] is None

    def test_params_are_not_needed_and_none_are_looked_at(
        self, client: Client, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setitem(sys.modules, "torch", _torch(cuda=False))

        assert "result" in client.call("system.status", {})


class TestInvalidRequest:
    def test_non_string_method_is_invalid_request_and_server_survives(self, client: Client) -> None:
        refused = client.exchange({"jsonrpc": "2.0", "id": 1, "method": ["x"]})
        request_id = client.request("ping")

        assert refused["error"]["code"] == -32600
        assert refused["id"] == 1
        assert client.response() == {"jsonrpc": "2.0", "result": "pong", "id": request_id}

    def test_missing_method_is_invalid_request(self, client: Client) -> None:
        response = client.exchange({"jsonrpc": "2.0", "id": 1})
        assert response["error"]["code"] == -32600

    def test_scalar_params_is_invalid_request(self, client: Client) -> None:
        response = client.call("ping", params=5)
        assert response["error"]["code"] == -32600

    def test_non_object_request_is_invalid_request(self, client: Client) -> None:
        client.send_line("[1, 2]")
        response = client.response()
        assert response["error"]["code"] == -32600
        assert response["id"] is None


class TestInternalValidationError:
    def test_validation_error_inside_run_is_internal_error(
        self, server: BelljarServer, client: Client
    ) -> None:
        from pydantic import BaseModel

        class Inner(BaseModel):
            n: int

        def broken(progress: object) -> None:
            Inner(n="not an int")

        server.register_job("pipeline.broken", lambda params: broken)
        response = client.call("pipeline.broken", {})
        assert response["error"]["code"] == -32603
        assert response["error"]["data"]["type"] == "ValidationError"


class TestModels:
    @pytest.fixture
    def models_dir(self, tmp_path: Path) -> Path:
        return tmp_path / "home" / "models"

    @pytest.fixture
    def server(self, tmp_path: Path) -> BelljarServer:
        return BelljarServer(BelljarConfig(home_dir=tmp_path / "home"))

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

    def test_fetch_sends_progress_notifications_counting_bytes_under_the_id_of_the_request(
        self,
        small_registry: tuple[WeightFile, WeightFile],
        client: Client,
    ) -> None:
        sam, dinov2 = small_registry

        response = client.call("models.fetch")

        assert all(
            sent["method"] == "progress" and "id" not in sent for sent in client.notifications
        )
        assert len(client.notifications) == 5
        assert len(client.starts(response["id"])) == 1
        assert client.progress(response["id"]) == [
            _download("sam_small.pth", 0, sam.size),
            _download("sam_small.pth", sam.size, sam.size),
            _download("dinov2_small.safetensors", 0, dinov2.size),
            _download("dinov2_small.safetensors", dinov2.size, dinov2.size),
        ]

    def test_fetch_reports_a_file_it_could_not_get_and_fetches_the_others(
        self,
        weights_source: LocalSource,
        monkeypatch: pytest.MonkeyPatch,
        client: Client,
    ) -> None:
        from belljar.registration import weights

        absent = weights_source.unserved_weight(b"not served", "absent.pth")
        served = weights_source.weight(b"served", "served.safetensors")
        monkeypatch.setattr(weights, "REGISTRATION_WEIGHTS", (absent, served))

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

    def test_status_describes_the_files_of_the_configured_reference(
        self,
        small_atlas_files: tuple[AtlasFile, AtlasFile, AtlasFile],
        weights_source: LocalSource,
        client: Client,
        atlas_files_dir: Path,
        atlas_cache_dir: Path,
    ) -> None:
        annotation, _, _ = small_atlas_files

        response = client.call("atlas.status")

        result = response["result"]
        assert result["atlas_name"] == "allen_ccfv3_2022_10um"
        assert result["reference_name"] == "default"
        assert result["age_range"] == "adult"
        assert result["selected_atlas_name"] == "allen_ccfv3_2022_10um"
        assert result["selected_reference_name"] == "averaged_nissl"
        assert result["atlas_files_dir"] == str(atlas_files_dir)
        assert result["atlas_cache_dir"] == str(atlas_cache_dir)
        assert result["files"][0] == {
            "name": "annotation_small",
            "title": "Test atlas annotation_small.nrrd",
            "file_name": "annotation_small.nrrd",
            "path": str(atlas_files_dir / "annotation_small.nrrd"),
            "state": "missing",
            "size": annotation.size,
            "size_on_disk": None,
            "sha256": annotation.sha256,
            "url": annotation.url,
            "licence": "CC-BY-4.0",
            "cache_path": str(
                atlas_cache_dir / f"annotation_small.{annotation.sha256}.c-order.npy"
            ),
            "cache_built": False,
        }
        assert [file["name"] for file in result["files"]] == [
            "annotation_small",
            "averaged_small",
        ]
        assert weights_source.requests == []

    def test_status_returns_the_credit_of_a_file_that_has_one(
        self,
        small_atlas_files: tuple[AtlasFile, AtlasFile, AtlasFile],
        monkeypatch: pytest.MonkeyPatch,
        client: Client,
    ) -> None:
        from belljar.atlas import files as atlas_files

        _, averaged, single = small_atlas_files
        credited = dataclasses.replace(averaged, credit="Made by A and B, CC BY 4.0, cut to size.")
        monkeypatch.setattr(
            atlas_files,
            "REFERENCE_FILES",
            {"averaged_nissl": credited, "single_brain_nissl": single},
        )

        response = client.call("atlas.status")

        annotation_file, reference_file = response["result"]["files"]
        assert "credit" not in annotation_file
        assert reference_file["credit"] == "Made by A and B, CC BY 4.0, cut to size."

    def test_status_follows_a_change_of_reference(
        self,
        small_atlas_files: tuple[AtlasFile, AtlasFile, AtlasFile],
        client: Client,
    ) -> None:
        client.call("config.set", {"atlas": {"reference_name": "single_brain_nissl"}})

        response = client.call("atlas.status")

        assert [file["name"] for file in response["result"]["files"]] == [
            "annotation_small",
            "single_small",
        ]

    def test_setting_only_a_brainglobe_atlas_is_refused_while_a_file_reference_is_chosen(
        self, server: BelljarServer, client: Client
    ) -> None:
        client.call("config.set", {"atlas": {"reference_name": "single_brain_nissl"}})

        response = client.call("config.set", {"atlas": {"atlas_name": "allen_mouse_10um"}})

        assert response["error"]["code"] == -32602
        assert "reference_name is 'single_brain_nissl'" in response["error"]["message"]
        assert "or set reference_name to default" in response["error"]["message"]
        assert server.config.atlas.atlas_name == "allen_ccfv3_2022_10um"
        assert server.config.atlas.reference_name == "single_brain_nissl"

    def test_setting_only_the_file_atlas_is_refused_while_a_brainglobe_reference_is_chosen(
        self, server: BelljarServer, client: Client
    ) -> None:
        brainglobe = {"atlas_name": "allen_mouse_10um", "reference_name": "nissl"}
        client.call("config.set", {"atlas": brainglobe})

        response = client.call("config.set", {"atlas": {"atlas_name": "allen_ccfv3_2022_10um"}})

        assert response["error"]["code"] == -32602
        assert "reference_name is 'nissl'" in response["error"]["message"]
        assert "Its references are default, averaged_nissl" in response["error"]["message"]
        assert server.config.atlas.atlas_name == "allen_mouse_10um"
        assert server.config.atlas.reference_name == "nissl"

    def test_atlas_and_reference_set_together_are_accepted(self, client: Client) -> None:
        brainglobe = {"atlas_name": "allen_mouse_10um", "reference_name": "nissl"}
        files = {"atlas_name": "allen_ccfv3_2022_10um", "reference_name": "single_brain_nissl"}

        there = client.call("config.set", {"atlas": brainglobe})
        back = client.call("config.set", {"atlas": files})

        assert there["result"]["atlas"]["reference_name"] == "nissl"
        assert back["result"]["atlas"]["reference_name"] == "single_brain_nissl"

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

    def test_fetch_of_a_ready_atlas_sends_no_progress(
        self,
        small_atlas_files: tuple[AtlasFile, AtlasFile, AtlasFile],
        client: Client,
    ) -> None:
        client.call("atlas.fetch")
        client.notifications.clear()

        response = client.call("atlas.fetch")

        assert response["result"]["success"] is True
        assert client.progress(response["id"]) == []

    def test_fetch_reports_a_file_that_verifies_and_cannot_be_decoded(
        self,
        small_atlas_files: tuple[AtlasFile, AtlasFile, AtlasFile],
        weights_source: LocalSource,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
        client: Client,
    ) -> None:
        import numpy as np

        from belljar.atlas import files as atlas_files
        from tests.atlas_source import nrrd_bytes, served_atlas_file

        _, _, single = small_atlas_files
        signed = nrrd_bytes(np.zeros((7, 5, 6), dtype=np.int16), tmp_path)
        undecodable = served_atlas_file(weights_source, signed, "signed.nrrd")
        monkeypatch.setattr(
            atlas_files,
            "REFERENCE_FILES",
            {"averaged_nissl": undecodable, "single_brain_nissl": single},
        )

        response = client.call("atlas.fetch")

        result = response["result"]
        assert result["success"] is False
        assert len(result["errors"]) == 1
        assert "signed.nrrd cannot be decoded: its type is 'int16'" in result["errors"][0]
        assert [file["state"] for file in result["files"]] == ["verified", "verified"]
        assert [file["cache_built"] for file in result["files"]] == [True, False]

    def test_fetch_reports_a_file_it_could_not_get_and_fetches_the_others(
        self,
        small_atlas_files: tuple[AtlasFile, AtlasFile, AtlasFile],
        weights_source: LocalSource,
        monkeypatch: pytest.MonkeyPatch,
        client: Client,
    ) -> None:
        from belljar.atlas import files as atlas_files
        from tests.atlas_source import atlas_file

        absent = atlas_file(b"not served", "absent.nrrd", weights_source.url("absent.nrrd"))
        monkeypatch.setattr(atlas_files, "ANNOTATION_2022", absent)

        response = client.call("atlas.fetch")

        result = response["result"]
        assert result["success"] is False
        assert len(result["errors"]) == 1
        assert "absent.nrrd could not be downloaded" in result["errors"][0]
        assert [file["state"] for file in result["files"]] == ["missing", "verified"]
        assert [file["cache_built"] for file in result["files"]] == [False, False]

    def test_brainglobe_atlas_has_no_files_and_is_fetched_through_brainglobe(
        self, weights_source: LocalSource, brainglobe: BrainGlobe, tmp_path: Path
    ) -> None:
        server = BelljarServer(
            BelljarConfig(
                home_dir=tmp_path / "home", atlas=AtlasConfig(atlas_name="allen_mouse_10um")
            )
        )

        with Client(server) as client:
            response = client.call("atlas.fetch")

        assert response["result"]["success"] is True
        assert response["result"]["files"] == []
        assert brainglobe.downloaded == ["allen_mouse_10um"]
        assert weights_source.requests == []

    def test_status_tells_for_every_age_range_whether_its_atlas_is_on_disk(
        self,
        small_atlas_files: tuple[AtlasFile, AtlasFile, AtlasFile],
        brainglobe: BrainGlobe,
        client: Client,
    ) -> None:
        brainglobe.place("demba_allen_seg_dev_mouse_p8_20um")

        result = client.call("atlas.status")["result"]

        assert result["age_ranges"][0] == {
            "age_range": "adult",
            "ages": "P56 and older",
            "atlas_name": "allen_ccfv3_2022_10um",
            "on_disk": False,
        }
        assert [(row["age_range"], row["on_disk"]) for row in result["age_ranges"][1:]] == [
            ("p28_55", False),
            ("p18_27", False),
            ("p11_17", False),
            ("p7_10", True),
            ("p4_6", False),
        ]
        assert brainglobe.loaded == []

    def test_status_of_a_young_age_range_keeps_the_settings_beside_what_they_select(
        self, brainglobe: BrainGlobe, client: Client
    ) -> None:
        client.call("config.set", {"atlas": {"age_range": "p4_6"}})

        result = client.call("atlas.status")["result"]

        assert result["atlas_name"] == "allen_ccfv3_2022_10um"
        assert result["reference_name"] == "default"
        assert result["age_range"] == "p4_6"
        assert result["selected_atlas_name"] == "demba_allen_seg_dev_mouse_p4_20um"
        assert result["selected_reference_name"] == "painted"
        assert result["files"] == []
        assert brainglobe.loaded == []

    def test_fetch_with_an_age_range_downloads_its_atlas_and_leaves_the_settings(
        self, brainglobe: BrainGlobe, server: BelljarServer, client: Client
    ) -> None:
        response = client.call("atlas.fetch", {"age_range": "p11_17"})

        result = response["result"]
        assert result["success"] is True
        assert result["atlas_name"] == "allen_ccfv3_2022_10um"
        assert result["reference_name"] == "default"
        assert result["age_range"] == "p11_17"
        assert result["selected_atlas_name"] == "demba_allen_seg_dev_mouse_p14_20um"
        assert result["selected_reference_name"] == "painted"
        assert result["files"] == []
        assert brainglobe.downloaded == ["demba_allen_seg_dev_mouse_p14_20um"]
        assert server.config.atlas.age_range == "adult"

    def test_fetch_that_cannot_reach_brainglobe_reports_the_atlas_and_the_command(
        self, brainglobe: BrainGlobe, client: Client
    ) -> None:
        brainglobe.online = False

        result = client.call("atlas.fetch", {"age_range": "p28_55"})["result"]

        assert result["success"] is False
        (error,) = result["errors"]
        assert "demba_allen_seg_dev_mouse_p28_20um is not on this machine" in error
        assert "belljar atlas fetch --age-range p28_55" in error

    @pytest.mark.parametrize(
        ("params", "problem"),
        [
            ({"age_range": "p1_3"}, "atlas.age_range"),
            ({"age_range": 4}, "atlas.age_range"),
            ({"age": "p4_6"}, "age: extra inputs are not permitted"),
            ([], "params must be a JSON object"),
        ],
    )
    def test_fetch_refuses_params_it_cannot_take(
        self, params: object, problem: str, brainglobe: BrainGlobe, client: Client
    ) -> None:
        response = client.call("atlas.fetch", params)

        assert response["error"]["code"] == -32602
        assert problem in response["error"]["message"]
        assert brainglobe.loaded == []

    def test_fetch_with_an_age_range_is_refused_beside_a_named_atlas(
        self, brainglobe: BrainGlobe, tmp_path: Path
    ) -> None:
        server = BelljarServer(
            BelljarConfig(
                home_dir=tmp_path / "home", atlas=AtlasConfig(atlas_name="allen_mouse_10um")
            )
        )

        with Client(server) as client:
            response = client.call("atlas.fetch", {"age_range": "p4_6"})

        assert response["error"]["code"] == -32602
        assert "atlas_name is 'allen_mouse_10um'" in response["error"]["message"]

    def test_age_range_is_set_like_any_other_setting(self, client: Client) -> None:
        there = client.call("config.set", {"atlas": {"age_range": "p4_6"}})
        refused = client.call("config.set", {"atlas": {"atlas_name": "allen_mouse_10um"}})
        back = client.call("config.set", {"atlas": {"age_range": "adult"}})

        assert there["result"]["atlas"]["age_range"] == "p4_6"
        assert there["result"]["atlas"]["atlas_name"] == "allen_ccfv3_2022_10um"
        assert refused["error"]["code"] == -32602
        assert "age_range is 'p4_6'" in refused["error"]["message"]
        assert back["result"]["atlas"]["age_range"] == "adult"
