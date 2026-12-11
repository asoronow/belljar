"""The registry of weight files, and fetching and checking them against a local web server."""

from __future__ import annotations

import hashlib
from typing import TYPE_CHECKING

import pytest

from belljar.io.verified_files import (
    MANIFEST_NAME,
    FileMismatchError,
    ensure_file,
    file_status,
)

if TYPE_CHECKING:
    from pathlib import Path

    from belljar.io.model_files import WeightFile
    from tests.weights_source import LocalSource

BODY = bytes(range(256)) * 20
OTHER_BODY = bytes(reversed(BODY))


@pytest.fixture
def models_dir(tmp_path: Path) -> Path:
    return tmp_path / "models"


def _sha256(body: bytes) -> str:
    return hashlib.sha256(body).hexdigest()


def _names(models_dir: Path) -> list[str]:
    return sorted(path.name for path in models_dir.iterdir())


def _place(models_dir: Path, weight: WeightFile, body: bytes) -> Path:
    models_dir.mkdir(parents=True, exist_ok=True)
    path = models_dir / weight.file_name
    path.write_bytes(body)
    return path


class TestDownload:
    def test_missing_file_is_downloaded_into_place(
        self, weights_source: LocalSource, models_dir: Path
    ) -> None:
        weight = weights_source.weight(BODY)

        path = ensure_file(weight, models_dir)

        assert path == models_dir / "small.bin"
        assert path.read_bytes() == BODY
        assert _names(models_dir) == [MANIFEST_NAME, "small.bin"]
        assert weights_source.paths == ["/small.bin"]

    def test_wrong_hash_is_rejected_and_nothing_is_kept(
        self, weights_source: LocalSource, models_dir: Path
    ) -> None:
        weight = weights_source.weight(BODY, sends=OTHER_BODY)

        with pytest.raises(FileMismatchError) as raised:
            ensure_file(weight, models_dir)

        message = str(raised.value)
        assert "small.bin" in message
        assert f"expected sha256 {_sha256(BODY)}" in message
        assert f"received sha256 {_sha256(OTHER_BODY)}" in message
        assert raised.value.file is weight
        assert _names(models_dir) == []


class TestStatus:
    def test_states_follow_the_file_and_its_record(
        self, weights_source: LocalSource, models_dir: Path
    ) -> None:
        weight = weights_source.weight(BODY)
        missing = file_status(weight, models_dir)
        path = _place(models_dir, weight, BODY)
        unverified = file_status(weight, models_dir)
        ensure_file(weight, models_dir)
        verified = file_status(weight, models_dir)
        path.write_bytes(BODY[:7])
        wrong_size = file_status(weight, models_dir)

        assert (missing.state, missing.size_on_disk) == ("missing", None)
        assert (unverified.state, unverified.size_on_disk) == ("unverified", len(BODY))
        assert (verified.state, verified.size_on_disk) == ("verified", len(BODY))
        assert (wrong_size.state, wrong_size.size_on_disk) == ("wrong_size", 7)
        assert missing.path == verified.path == path
        assert verified.file is weight
