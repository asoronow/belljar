"""The estimator and the detectors among the model files the server tells of and fetches."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

import pytest

from belljar.config import BelljarConfig
from belljar.io import model_files
from belljar.io.model_files import ANKOU, CHAOSDRUID, MODELS_URL, PREDICTOR
from belljar.server import BelljarServer
from tests.server_client import Client

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

    from belljar.registration.weights import WeightFile
    from tests.weights_source import LocalSource


@pytest.fixture
def client(tmp_path: Path) -> Iterator[Client]:
    with Client(BelljarServer(BelljarConfig(home_dir=tmp_path / "home"))) as client:
        yield client


@pytest.mark.parametrize("registered", (PREDICTOR, CHAOSDRUID, ANKOU), ids=lambda file: file.name)
def test_a_pipeline_weight_is_registered_under_its_file_in_the_bucket(
    registered: WeightFile,
) -> None:
    assert registered.file_name == f"{registered.name}.pt"
    assert registered.url == f"{MODELS_URL}/{registered.file_name}"
    assert re.fullmatch(r"[0-9a-f]{64}", registered.sha256)
    assert registered.size > 50_000_000


def test_status_lists_the_pipeline_weights_after_those_of_the_registration(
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
    assert files[3]["url"] == "https://storage.googleapis.com/belljar_updates/models/chaosdruid.pt"


def test_fetch_downloads_and_verifies_a_pipeline_weight(
    small_registry: tuple[WeightFile, WeightFile],
    weights_source: LocalSource,
    monkeypatch: pytest.MonkeyPatch,
    client: Client,
    tmp_path: Path,
) -> None:
    detector = weights_source.weight(b"detector weights\n" * 20, "detector.pt")
    monkeypatch.setattr(model_files, "PIPELINE_WEIGHTS", (detector,))

    result = client.call("models.fetch")["result"]

    assert result["success"] is True
    assert [file["state"] for file in result["files"]] == ["verified"] * 3
    stored = tmp_path / "home" / "models" / "detector.pt"
    assert stored.read_bytes() == b"detector weights\n" * 20
