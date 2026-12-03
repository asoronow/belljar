"""Tests for JSON-RPC request handling in the server."""

import dataclasses
import json
from pathlib import Path

import pytest

from belljar.atlas.files import AtlasFile
from belljar.config import AtlasConfig, BelljarConfig
from belljar.pipeline.align import AlignStep
from belljar.pipeline.params import AlignParams
from belljar.registration.weights import WeightFile
from belljar.server import BelljarServer
from belljar.types import StepResult
from tests.weights_source import LocalSource


def _request(method: str, params=None, request_id: int = 1) -> dict:
    request = {"jsonrpc": "2.0", "method": method, "id": request_id}
    if params is not None:
        request["params"] = params
    return request


@pytest.fixture
def server() -> BelljarServer:
    return BelljarServer()


class TestInvalidParams:
    def test_missing_field_is_invalid_params(self, server: BelljarServer) -> None:
        response = server._handle_request(
            _request("pipeline.count", {"predictions_dir": "/p", "output_dir": "/o"})
        )
        assert response is not None
        assert response["error"]["code"] == -32602
        assert "annotations_dir" in response["error"]["message"]
        assert "annotations_dir" in response["error"]["data"]

    def test_unknown_field_is_invalid_params(self, server: BelljarServer) -> None:
        response = server._handle_request(
            _request(
                "pipeline.count",
                {
                    "predictions_dir": "/p",
                    "annotations_dir": "/a",
                    "output_dir": "/o",
                    "structure_map": {},
                },
            )
        )
        assert response is not None
        assert response["error"]["code"] == -32602
        assert "structure_map" in response["error"]["message"]

    def test_non_object_params_is_invalid_params(self, server: BelljarServer) -> None:
        response = server._handle_request(_request("pipeline.count", ["/p", "/a", "/o"]))
        assert response is not None
        assert response["error"]["code"] == -32602

    def test_error_response_is_json_serializable(self, server: BelljarServer) -> None:
        response = server._handle_request(_request("pipeline.count", {}))
        json.dumps(response)


class TestMethodDispatch:
    def test_unknown_method(self, server: BelljarServer) -> None:
        response = server._handle_request(_request("pipeline.nonsense", {}))
        assert response is not None
        assert response["error"]["code"] == -32601
        assert response["id"] == 1

    def test_ping(self, server: BelljarServer) -> None:
        response = server._handle_request(_request("ping"))
        assert response == {"jsonrpc": "2.0", "result": "pong", "id": 1}

    def test_notification_gets_no_response(self, server: BelljarServer) -> None:
        assert server._handle_request({"jsonrpc": "2.0", "method": "ping"}) is None

    def test_parse_error(self, server: BelljarServer, capsys) -> None:
        import io
        import sys

        sys.stdin = io.StringIO("{not json\n")
        try:
            server.run()
        finally:
            sys.stdin = sys.__stdin__
        out = capsys.readouterr().out.strip().splitlines()
        response = json.loads(out[-1])
        assert response["error"]["code"] == -32700
        assert response["id"] is None


class TestValidate:
    def test_validate_reports_model_errors(self, server: BelljarServer) -> None:
        response = server._handle_request(
            _request("pipeline.validate", {"step": "count", "params": {"output_dir": "/o"}})
        )
        assert response is not None
        result = response["result"]
        assert result["valid"] is False
        assert any("annotations_dir" in e for e in result["errors"])

    def test_validate_reports_filesystem_errors(self, server: BelljarServer, tmp_path) -> None:
        response = server._handle_request(
            _request(
                "pipeline.validate",
                {
                    "step": "count",
                    "params": {
                        "predictions_dir": str(tmp_path / "nope"),
                        "annotations_dir": str(tmp_path),
                        "output_dir": str(tmp_path / "out"),
                    },
                },
            )
        )
        assert response is not None
        result = response["result"]
        assert result["valid"] is False
        assert any("does not exist" in e for e in result["errors"])

    def test_validate_unknown_step_is_invalid_params(self, server: BelljarServer) -> None:
        response = server._handle_request(
            _request("pipeline.validate", {"step": "nonsense", "params": {}})
        )
        assert response is not None
        assert response["error"]["code"] == -32602


class TestConfig:
    def test_set_partial_update(self, server: BelljarServer) -> None:
        response = server._handle_request(
            _request("config.set", {"registration": {"rigid_iterations": 7}})
        )
        assert response is not None
        assert response["result"]["registration"]["rigid_iterations"] == 7
        assert server.config.registration.rigid_iterations == 7
        assert server.config.registration.affine_iterations == 100

    def test_set_unknown_key_is_invalid_params(self, server: BelljarServer) -> None:
        response = server._handle_request(
            _request("config.set", {"registration": {"rigid_learning_rate": 1.0}})
        )
        assert response is not None
        assert response["error"]["code"] == -32602
        assert "rigid_learning_rate" in response["error"]["message"]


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

    def _align(self, server: BelljarServer, **more: object) -> dict:
        params = {"input_dir": "/i", "output_dir": "/o", "alignments": [self.ROW], **more}
        response = server._handle_request(_request("pipeline.align", params))
        assert response is not None
        return response

    def test_align_with_its_former_params_leaves_the_polarity_to_each_image(
        self, server: BelljarServer, runs: list[tuple[BelljarConfig, AlignParams]]
    ) -> None:
        response = self._align(server)

        assert response["result"]["success"] is True
        ((config, params),) = runs
        assert params.polarity == "auto"
        assert params.alignments[0].tilt_model == "rotation"
        assert config.align.fetch_weights is True

    def test_align_takes_the_polarity_of_the_project_and_the_tilt_model_of_an_alignment(
        self, server: BelljarServer, runs: list[tuple[BelljarConfig, AlignParams]]
    ) -> None:
        response = server._handle_request(
            _request(
                "pipeline.align",
                {
                    "input_dir": "/i",
                    "output_dir": "/o",
                    "alignments": [{**self.ROW, "tilt_model": "linear", "hemisphere": "L"}],
                    "polarity": "brightfield",
                },
            )
        )

        assert response is not None and response["result"]["success"] is True
        ((_, params),) = runs
        assert params.polarity == "brightfield"
        assert params.alignments[0].tilt_model == "linear"

    def test_polarity_that_does_not_exist_is_invalid_params(
        self, server: BelljarServer, runs: list[tuple[BelljarConfig, AlignParams]]
    ) -> None:
        response = self._align(server, polarity="darkfield")

        assert response["error"]["code"] == -32602
        assert "polarity" in response["error"]["message"]
        assert runs == []

    def test_fetching_of_the_weights_is_switched_off_through_the_settings(
        self, server: BelljarServer, runs: list[tuple[BelljarConfig, AlignParams]]
    ) -> None:
        changed = server._handle_request(
            _request("config.set", {"align": {"fetch_weights": False}})
        )
        self._align(server)

        assert changed is not None and changed["result"]["align"] == {
            "fetch_weights": False,
            "classical_fallback": True,
            "torch_threads": 4,
        }
        ((config, _),) = runs
        assert config.align.fetch_weights is False


class TestInvalidRequest:
    def test_non_string_method_is_invalid_request_and_server_survives(
        self, server: BelljarServer, capsys
    ) -> None:
        import io
        import sys

        sys.stdin = io.StringIO(
            '{"jsonrpc": "2.0", "id": 1, "method": ["x"]}\n'
            '{"jsonrpc": "2.0", "id": 2, "method": "ping"}\n'
        )
        try:
            server.run()
        finally:
            sys.stdin = sys.__stdin__
        lines = [json.loads(line) for line in capsys.readouterr().out.strip().splitlines()]
        assert lines[0]["error"]["code"] == -32600
        assert lines[0]["id"] == 1
        assert lines[1] == {"jsonrpc": "2.0", "result": "pong", "id": 2}

    def test_missing_method_is_invalid_request(self, server: BelljarServer) -> None:
        response = server._handle_request({"jsonrpc": "2.0", "id": 1})
        assert response is not None
        assert response["error"]["code"] == -32600

    def test_scalar_params_is_invalid_request(self, server: BelljarServer) -> None:
        response = server._handle_request(_request("ping", params=5))
        assert response is not None
        assert response["error"]["code"] == -32600

    def test_non_object_request_is_invalid_request(self, server: BelljarServer, capsys) -> None:
        import io
        import sys

        sys.stdin = io.StringIO("[1, 2]\n")
        try:
            server.run()
        finally:
            sys.stdin = sys.__stdin__
        response = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
        assert response["error"]["code"] == -32600


class TestInternalValidationError:
    def test_validation_error_inside_run_is_server_error(self, server: BelljarServer) -> None:
        from pydantic import BaseModel

        class Inner(BaseModel):
            n: int

        def broken(params):
            Inner(n="not an int")

        server._handlers["pipeline.broken"] = broken
        response = server._handle_request(_request("pipeline.broken", {}))
        assert response is not None
        assert response["error"]["code"] == -32000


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
        server: BelljarServer,
        models_dir: Path,
    ) -> None:
        sam, dinov2 = small_registry

        response = server._handle_request(_request("models.status"))

        assert response is not None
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
        json.dumps(response)

    def test_fetch_downloads_the_files_and_reports_their_status(
        self,
        small_registry: tuple[WeightFile, WeightFile],
        server: BelljarServer,
        models_dir: Path,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        sam, dinov2 = small_registry

        response = server._handle_request(_request("models.fetch"))

        assert response is not None
        result = response["result"]
        assert result["success"] is True
        assert result["errors"] == []
        assert result["models_dir"] == str(models_dir)
        assert [file["state"] for file in result["files"]] == ["verified", "verified"]
        assert [file["size_on_disk"] for file in result["files"]] == [sam.size, dinov2.size]
        assert (models_dir / dinov2.file_name).stat().st_size == dinov2.size
        json.dumps(response)

    def test_fetch_sends_progress_notifications_counting_bytes(
        self,
        small_registry: tuple[WeightFile, WeightFile],
        server: BelljarServer,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        sam, dinov2 = small_registry

        server._handle_request(_request("models.fetch"))

        notifications = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
        assert all(sent["method"] == "progress" and "id" not in sent for sent in notifications)
        assert [sent["params"] for sent in notifications] == [
            {"current": 0, "total": sam.size, "message": "Downloading sam_small.pth"},
            {"current": sam.size, "total": sam.size, "message": "Downloading sam_small.pth"},
            {
                "current": 0,
                "total": dinov2.size,
                "message": "Downloading dinov2_small.safetensors",
            },
            {
                "current": dinov2.size,
                "total": dinov2.size,
                "message": "Downloading dinov2_small.safetensors",
            },
        ]

    def test_fetch_reports_a_file_it_could_not_get_and_fetches_the_others(
        self,
        weights_source: LocalSource,
        monkeypatch: pytest.MonkeyPatch,
        server: BelljarServer,
    ) -> None:
        from belljar.registration import weights

        absent = weights_source.unserved_weight(b"not served", "absent.pth")
        served = weights_source.weight(b"served", "served.safetensors")
        monkeypatch.setattr(weights, "REGISTRATION_WEIGHTS", (absent, served))

        response = server._handle_request(_request("models.fetch"))

        assert response is not None
        result = response["result"]
        assert result["success"] is False
        assert len(result["errors"]) == 1
        assert "absent.pth could not be downloaded" in result["errors"][0]
        assert [file["state"] for file in result["files"]] == ["missing", "verified"]
        json.dumps(response)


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
        server: BelljarServer,
        atlas_files_dir: Path,
        atlas_cache_dir: Path,
    ) -> None:
        annotation, _, _ = small_atlas_files

        response = server._handle_request(_request("atlas.status"))

        assert response is not None
        result = response["result"]
        assert result["atlas_name"] == "allen_ccfv3_2022_10um"
        assert result["reference_name"] == "default"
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
        json.dumps(response)

    def test_status_returns_the_credit_of_a_file_that_has_one(
        self,
        small_atlas_files: tuple[AtlasFile, AtlasFile, AtlasFile],
        monkeypatch: pytest.MonkeyPatch,
        server: BelljarServer,
    ) -> None:
        from belljar.atlas import files as atlas_files

        _, averaged, single = small_atlas_files
        credited = dataclasses.replace(averaged, credit="Made by A and B, CC BY 4.0, cut to size.")
        monkeypatch.setattr(
            atlas_files,
            "REFERENCE_FILES",
            {"averaged_nissl": credited, "single_brain_nissl": single},
        )

        response = server._handle_request(_request("atlas.status"))

        assert response is not None
        annotation_file, reference_file = response["result"]["files"]
        assert "credit" not in annotation_file
        assert reference_file["credit"] == "Made by A and B, CC BY 4.0, cut to size."

    def test_status_follows_a_change_of_reference(
        self,
        small_atlas_files: tuple[AtlasFile, AtlasFile, AtlasFile],
        server: BelljarServer,
    ) -> None:
        server._handle_request(
            _request("config.set", {"atlas": {"reference_name": "single_brain_nissl"}})
        )

        response = server._handle_request(_request("atlas.status"))

        assert response is not None
        assert [file["name"] for file in response["result"]["files"]] == [
            "annotation_small",
            "single_small",
        ]

    def test_setting_only_a_brainglobe_atlas_is_refused_while_a_file_reference_is_chosen(
        self, server: BelljarServer
    ) -> None:
        server._handle_request(
            _request("config.set", {"atlas": {"reference_name": "single_brain_nissl"}})
        )

        response = server._handle_request(
            _request("config.set", {"atlas": {"atlas_name": "allen_mouse_10um"}})
        )

        assert response is not None
        assert response["error"]["code"] == -32602
        assert "reference_name is 'single_brain_nissl'" in response["error"]["message"]
        assert "or set reference_name to default" in response["error"]["message"]
        assert server.config.atlas.atlas_name == "allen_ccfv3_2022_10um"
        assert server.config.atlas.reference_name == "single_brain_nissl"

    def test_setting_only_the_file_atlas_is_refused_while_a_brainglobe_reference_is_chosen(
        self, server: BelljarServer
    ) -> None:
        brainglobe = {"atlas_name": "allen_mouse_10um", "reference_name": "nissl"}
        server._handle_request(_request("config.set", {"atlas": brainglobe}))

        response = server._handle_request(
            _request("config.set", {"atlas": {"atlas_name": "allen_ccfv3_2022_10um"}})
        )

        assert response is not None
        assert response["error"]["code"] == -32602
        assert "reference_name is 'nissl'" in response["error"]["message"]
        assert "Its references are default, averaged_nissl" in response["error"]["message"]
        assert server.config.atlas.atlas_name == "allen_mouse_10um"
        assert server.config.atlas.reference_name == "nissl"

    def test_atlas_and_reference_set_together_are_accepted(
        self, server: BelljarServer
    ) -> None:
        brainglobe = {"atlas_name": "allen_mouse_10um", "reference_name": "nissl"}
        files = {"atlas_name": "allen_ccfv3_2022_10um", "reference_name": "single_brain_nissl"}

        there = server._handle_request(_request("config.set", {"atlas": brainglobe}))
        back = server._handle_request(_request("config.set", {"atlas": files}))

        assert there is not None and back is not None
        assert there["result"]["atlas"]["reference_name"] == "nissl"
        assert back["result"]["atlas"]["reference_name"] == "single_brain_nissl"

    def test_fetch_downloads_and_decodes_the_files_and_reports_their_status(
        self,
        small_atlas_files: tuple[AtlasFile, AtlasFile, AtlasFile],
        server: BelljarServer,
        atlas_files_dir: Path,
        atlas_cache_dir: Path,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        annotation, averaged, _ = small_atlas_files

        response = server._handle_request(_request("atlas.fetch"))

        assert response is not None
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
        notifications = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
        assert all(sent["method"] == "progress" and "id" not in sent for sent in notifications)
        assert [sent["params"] for sent in notifications] == [
            {
                "current": 0,
                "total": annotation.size,
                "message": "Downloading annotation_small.nrrd",
            },
            {
                "current": annotation.size,
                "total": annotation.size,
                "message": "Downloading annotation_small.nrrd",
            },
            {"current": 0, "total": averaged.size, "message": "Downloading averaged_small.nrrd"},
            {
                "current": averaged.size,
                "total": averaged.size,
                "message": "Downloading averaged_small.nrrd",
            },
            {"current": 0, "total": 1, "message": "Decoding annotation_small.nrrd into the cache"},
            {"current": 1, "total": 1, "message": "Decoding annotation_small.nrrd into the cache"},
            {"current": 0, "total": 1, "message": "Decoding averaged_small.nrrd into the cache"},
            {"current": 1, "total": 1, "message": "Decoding averaged_small.nrrd into the cache"},
        ]
        json.dumps(response)

    def test_fetch_of_a_ready_atlas_sends_no_progress(
        self,
        small_atlas_files: tuple[AtlasFile, AtlasFile, AtlasFile],
        server: BelljarServer,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        server._handle_request(_request("atlas.fetch"))
        capsys.readouterr()

        response = server._handle_request(_request("atlas.fetch"))

        assert response is not None
        assert response["result"]["success"] is True
        assert capsys.readouterr().out == ""

    def test_fetch_reports_a_file_that_verifies_and_cannot_be_decoded(
        self,
        small_atlas_files: tuple[AtlasFile, AtlasFile, AtlasFile],
        weights_source: LocalSource,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
        server: BelljarServer,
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

        response = server._handle_request(_request("atlas.fetch"))

        assert response is not None
        result = response["result"]
        assert result["success"] is False
        assert len(result["errors"]) == 1
        assert "signed.nrrd cannot be decoded: its type is 'int16'" in result["errors"][0]
        assert [file["state"] for file in result["files"]] == ["verified", "verified"]
        assert [file["cache_built"] for file in result["files"]] == [True, False]
        json.dumps(response)

    def test_fetch_reports_a_file_it_could_not_get_and_fetches_the_others(
        self,
        small_atlas_files: tuple[AtlasFile, AtlasFile, AtlasFile],
        weights_source: LocalSource,
        monkeypatch: pytest.MonkeyPatch,
        server: BelljarServer,
    ) -> None:
        from belljar.atlas import files as atlas_files
        from tests.atlas_source import atlas_file

        absent = atlas_file(b"not served", "absent.nrrd", weights_source.url("absent.nrrd"))
        monkeypatch.setattr(atlas_files, "ANNOTATION_2022", absent)

        response = server._handle_request(_request("atlas.fetch"))

        assert response is not None
        result = response["result"]
        assert result["success"] is False
        assert len(result["errors"]) == 1
        assert "absent.nrrd could not be downloaded" in result["errors"][0]
        assert [file["state"] for file in result["files"]] == ["missing", "verified"]
        assert [file["cache_built"] for file in result["files"]] == [False, False]

    def test_brainglobe_atlas_has_no_files(
        self, weights_source: LocalSource, tmp_path: Path
    ) -> None:
        server = BelljarServer(
            BelljarConfig(
                home_dir=tmp_path / "home", atlas=AtlasConfig(atlas_name="allen_mouse_10um")
            )
        )

        response = server._handle_request(_request("atlas.fetch"))

        assert response is not None
        assert response["result"]["success"] is True
        assert response["result"]["files"] == []
        assert weights_source.requests == []
