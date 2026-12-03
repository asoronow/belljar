"""The registry of weight files, and fetching and checking them against a local web server."""

from __future__ import annotations

import dataclasses
import hashlib
import io
import json
import logging
import os
import socket
import subprocess
import sys
import urllib.error
import urllib.request
from datetime import datetime, timedelta, timezone
from email.message import Message
from itertools import pairwise
from typing import TYPE_CHECKING, Any

import pytest

from belljar.config import BelljarConfig
from belljar.io import verified_files
from belljar.registration.weights import (
    DINOV2_VIT_S14,
    MANIFEST_NAME,
    REGISTRATION_WEIGHTS,
    SAM_VIT_B,
    RegistrationWeights,
    WeightFile,
    WeightsMismatchError,
    WeightsUnavailableError,
    ensure_registration_weights,
    ensure_weight,
    weight_status,
)

if TYPE_CHECKING:
    from pathlib import Path

    from tests.weights_source import LocalSource

BODY = bytes(range(256)) * 20
OTHER_BODY = bytes(reversed(BODY))


@pytest.fixture
def models_dir(tmp_path: Path) -> Path:
    return tmp_path / "models"


@pytest.fixture
def hashed(monkeypatch: pytest.MonkeyPatch) -> list[Path]:
    """The files hashed on disk, in order."""
    calls: list[Path] = []
    hash_file = verified_files._sha256

    def recording(path: Path) -> str:
        calls.append(path)
        return hash_file(path)

    monkeypatch.setattr(verified_files, "_sha256", recording)
    return calls


def _sha256(body: bytes) -> str:
    return hashlib.sha256(body).hexdigest()


def _records(models_dir: Path) -> dict[str, dict[str, Any]]:
    return json.loads((models_dir / MANIFEST_NAME).read_text())["files"]


def _names(models_dir: Path) -> list[str]:
    return sorted(path.name for path in models_dir.iterdir())


def _place(models_dir: Path, weight: WeightFile, body: bytes) -> Path:
    models_dir.mkdir(parents=True, exist_ok=True)
    path = models_dir / weight.file_name
    path.write_bytes(body)
    return path


class TestRegistry:
    def test_registration_runs_on_segment_anything_and_dinov2(self) -> None:
        assert REGISTRATION_WEIGHTS == (SAM_VIT_B, DINOV2_VIT_S14)
        assert SAM_VIT_B.file_name == "sam_vit_b.pth"
        assert SAM_VIT_B.size == 375042383
        assert SAM_VIT_B.sha256 == (
            "ec2df62732614e57411cdcf32a23ffdf28910380d03139ee0f4fcbe91eb8c912"
        )
        assert DINOV2_VIT_S14.file_name == "dinov2_vit_s14.safetensors"
        assert DINOV2_VIT_S14.size == 88240510
        assert DINOV2_VIT_S14.sha256 == (
            "04d27f3400d059fc0cfd7d17dd1909a75bf3ea8fb3eeb48b97cb99e57ee20081"
        )

    @pytest.mark.parametrize("weight", REGISTRATION_WEIGHTS, ids=lambda weight: weight.name)
    def test_each_file_is_fully_described(self, weight: WeightFile) -> None:
        assert weight.url.startswith("https://")
        assert len(weight.sha256) == 64
        assert set(weight.sha256) <= set("0123456789abcdef")
        assert weight.size > 0
        assert weight.licence == "Apache-2.0"
        assert weight.title

    def test_names_and_file_names_are_distinct_and_spare_the_manifest(self) -> None:
        file_names = [weight.file_name for weight in REGISTRATION_WEIGHTS]

        assert len(set(file_names)) == len(file_names)
        assert len({weight.name for weight in REGISTRATION_WEIGHTS}) == len(file_names)
        assert MANIFEST_NAME not in file_names

    def test_importing_the_module_does_not_import_torch(self) -> None:
        check = "import sys, belljar.registration.weights; assert 'torch' not in sys.modules"

        subprocess.run([sys.executable, "-c", check], check=True)


class TestDownload:
    def test_missing_file_is_downloaded_into_place(
        self, weights_source: LocalSource, models_dir: Path
    ) -> None:
        weight = weights_source.weight(BODY)

        path = ensure_weight(weight, models_dir)

        assert path == models_dir / "small.bin"
        assert path.read_bytes() == BODY
        assert _names(models_dir) == [MANIFEST_NAME, "small.bin"]
        assert weights_source.paths == ["/small.bin"]

    def test_download_is_recorded_in_the_manifest(
        self, weights_source: LocalSource, models_dir: Path
    ) -> None:
        weight = weights_source.weight(BODY)
        before = datetime.now(timezone.utc) - timedelta(seconds=1)

        path = ensure_weight(weight, models_dir)

        record = _records(models_dir)["small.bin"]
        assert record == {
            "name": "small",
            "sha256": _sha256(BODY),
            "size": len(BODY),
            "url": weight.url,
            "fetched_at": record["fetched_at"],
            "verified_at": record["fetched_at"],
            "modified_ns": path.stat().st_mtime_ns,
        }
        fetched_at = datetime.fromisoformat(record["fetched_at"])
        assert before <= fetched_at <= datetime.now(timezone.utc)

    def test_file_that_cannot_be_moved_into_place_is_unavailable(
        self, weights_source: LocalSource, models_dir: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def refuse(source: Path, destination: Path) -> None:
            raise PermissionError(13, "Permission denied", str(destination))

        monkeypatch.setattr(os, "replace", refuse)

        with pytest.raises(WeightsUnavailableError, match="PermissionError"):
            ensure_weight(weights_source.weight(BODY), models_dir)

        assert _names(models_dir) == []

    def test_request_carries_the_user_agent_of_urllib_and_nothing_else_of_the_sender(
        self, weights_source: LocalSource, models_dir: Path
    ) -> None:
        ensure_weight(weights_source.weight(BODY), models_dir)

        ((_, headers),) = weights_source.requests
        python = f"{sys.version_info.major}.{sys.version_info.minor}"
        assert headers["user-agent"] == f"Python-urllib/{python}"
        assert set(headers) == {"host", "user-agent", "accept-encoding", "connection"}

    def test_progress_counts_the_bytes_received_of_the_bytes_expected(
        self, weights_source: LocalSource, models_dir: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(verified_files, "_CHUNK_BYTES", 1024)
        weight = weights_source.weight(BODY)
        calls: list[tuple[WeightFile, int, int]] = []

        ensure_weight(weight, models_dir, progress=lambda *call: calls.append(call))

        assert all(call[0] is weight and call[2] == len(BODY) for call in calls)
        received = [call[1] for call in calls]
        assert received[0] == 0
        assert received[-1] == len(BODY)
        assert received == sorted(set(received))
        assert all(after - before <= 1024 for before, after in pairwise(received))

    def test_wrong_hash_is_rejected_and_nothing_is_kept(
        self, weights_source: LocalSource, models_dir: Path
    ) -> None:
        weight = weights_source.weight(BODY, sends=OTHER_BODY)

        with pytest.raises(WeightsMismatchError) as raised:
            ensure_weight(weight, models_dir)

        message = str(raised.value)
        assert "small.bin" in message
        assert f"expected sha256 {_sha256(BODY)}" in message
        assert f"received sha256 {_sha256(OTHER_BODY)}" in message
        assert raised.value.weight is weight
        assert raised.value.actual_sha256 == _sha256(OTHER_BODY)
        assert raised.value.actual_size == len(BODY)
        assert _names(models_dir) == []

    def test_rejected_download_leaves_the_manifest_as_it_was(
        self, weights_source: LocalSource, models_dir: Path
    ) -> None:
        kept = weights_source.weight(BODY, "kept.bin")
        ensure_weight(kept, models_dir)
        manifest_before = (models_dir / MANIFEST_NAME).read_bytes()
        weight = weights_source.weight(BODY, sends=OTHER_BODY)

        with pytest.raises(WeightsMismatchError):
            ensure_weight(weight, models_dir)

        assert (models_dir / MANIFEST_NAME).read_bytes() == manifest_before
        assert _names(models_dir) == ["kept.bin", MANIFEST_NAME]

    def test_fewer_bytes_than_registered_are_unavailable_though_the_server_announced_them(
        self, weights_source: LocalSource, models_dir: Path
    ) -> None:
        weight = weights_source.weight(BODY, sends=BODY[:100])

        with pytest.raises(WeightsUnavailableError) as raised:
            ensure_weight(weight, models_dir)

        assert "small.bin" in str(raised.value)
        assert "ended after 100 of 5120 bytes" in str(raised.value)
        assert raised.value.weight is weight
        assert _names(models_dir) == []

    def test_longer_file_than_registered_is_cut_off_and_rejected(
        self, weights_source: LocalSource, models_dir: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(verified_files, "_CHUNK_BYTES", 64)
        weight = weights_source.weight(BODY[:200], sends=BODY)
        received: list[int] = []

        with pytest.raises(WeightsMismatchError, match="more bytes than that were sent") as raised:
            ensure_weight(
                weight, models_dir, progress=lambda _, done, total: received.append(done)
            )

        assert raised.value.actual_sha256 is None
        assert max(received) == raised.value.actual_size == 256
        assert _names(models_dir) == []

    def test_stream_that_stops_early_is_unavailable_and_nothing_is_kept(
        self, weights_source: LocalSource, models_dir: Path
    ) -> None:
        weight = weights_source.weight(BODY, cut_after=1000)

        with pytest.raises(WeightsUnavailableError, match="ended after 1000 of 5120 bytes"):
            ensure_weight(weight, models_dir)

        assert _names(models_dir) == []

    def test_download_interrupted_from_the_progress_callback_leaves_no_file(
        self, weights_source: LocalSource, models_dir: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(verified_files, "_CHUNK_BYTES", 1024)
        weight = weights_source.weight(BODY)

        def interrupt(_: WeightFile, received: int, expected: int) -> None:
            if received > expected // 2:
                raise KeyboardInterrupt

        with pytest.raises(KeyboardInterrupt):
            ensure_weight(weight, models_dir, progress=interrupt)

        assert _names(models_dir) == []

    def test_file_the_server_does_not_have_is_unavailable(
        self, weights_source: LocalSource, models_dir: Path
    ) -> None:
        weight = weights_source.unserved_weight(BODY)

        with pytest.raises(WeightsUnavailableError, match="HTTPError: HTTP Error 404") as raised:
            ensure_weight(weight, models_dir)

        assert "small.bin could not be downloaded" in str(raised.value)
        assert raised.value.weight is weight
        assert _names(models_dir) == []

    def test_server_that_cannot_be_reached_is_unavailable(self, models_dir: Path) -> None:
        with socket.socket() as unused:
            unused.bind(("127.0.0.1", 0))
            port = unused.getsockname()[1]
        weight = WeightFile(
            name="small",
            title="Test weights",
            file_name="small.bin",
            url=f"http://127.0.0.1:{port}/small.bin",
            sha256=_sha256(BODY),
            size=len(BODY),
            licence="Apache-2.0",
        )

        with pytest.raises(WeightsUnavailableError, match="could not be downloaded"):
            ensure_weight(weight, models_dir)

        assert _names(models_dir) == []

    def test_missing_file_is_not_downloaded_unless_asked_for(
        self, weights_source: LocalSource, models_dir: Path
    ) -> None:
        weight = weights_source.weight(BODY)

        with pytest.raises(WeightsUnavailableError, match="no download was asked for") as raised:
            ensure_weight(weight, models_dir, fetch=False)

        assert "belljar models fetch" in str(raised.value)
        assert weight.url in str(raised.value)
        assert weights_source.requests == []
        assert not models_dir.exists()

    @pytest.mark.skipif(os.geteuid() == 0, reason="the superuser writes to any directory")
    def test_directory_that_cannot_be_written_is_unavailable(
        self, weights_source: LocalSource, models_dir: Path
    ) -> None:
        weight = weights_source.weight(BODY)
        models_dir.mkdir()
        models_dir.chmod(0o555)

        try:
            with pytest.raises(WeightsUnavailableError, match="PermissionError") as raised:
                ensure_weight(weight, models_dir)
        finally:
            models_dir.chmod(0o755)

        assert str(models_dir) in str(raised.value)
        assert _names(models_dir) == []
        assert weights_source.requests == []


class TestRedirects:
    @staticmethod
    def _redirected(origin: str, target: str) -> urllib.request.Request | None:
        return verified_files._HttpsRedirectHandler().redirect_request(
            urllib.request.Request(origin), io.BytesIO(), 302, "Found", Message(), target
        )

    @pytest.mark.parametrize(
        "target",
        ["http://weights.example/file", "http://elsewhere.example/file", "ftp://weights.example/"],
    )
    def test_redirect_from_https_to_another_scheme_is_refused(self, target: str) -> None:
        with pytest.raises(urllib.error.URLError, match="leaves https and was not followed"):
            self._redirected("https://weights.example/file", target)

    @pytest.mark.parametrize(
        ("origin", "target"),
        [
            ("https://weights.example/file", "https://weights.example/moved"),
            ("https://weights.example/file", "HTTPS://cdn.example/blob?signature=1"),
            ("http://127.0.0.1:8000/file", "http://127.0.0.1:8000/moved"),
            ("http://weights.example/file", "https://weights.example/file"),
        ],
    )
    def test_other_redirects_are_followed(self, origin: str, target: str) -> None:
        followed = self._redirected(origin, target)

        assert followed is not None
        assert followed.full_url == target

    def test_downloads_go_through_the_handler_and_no_other_redirect_handler(
        self, weights_source: LocalSource, models_dir: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        handlers: list[type] = []
        build_opener = urllib.request.build_opener

        def recording(*given: type) -> urllib.request.OpenerDirector:
            opener = build_opener(*given)
            handlers.extend(
                type(handler)
                for handler in opener.handlers
                if isinstance(handler, urllib.request.HTTPRedirectHandler)
            )
            return opener

        monkeypatch.setattr(urllib.request, "build_opener", recording)

        ensure_weight(weights_source.weight(BODY), models_dir)

        assert handlers == [verified_files._HttpsRedirectHandler]

    def test_redirect_on_the_same_scheme_is_followed_and_the_file_verified(
        self, weights_source: LocalSource, models_dir: Path
    ) -> None:
        served = weights_source.weight(BODY, "served.bin")
        weight = dataclasses.replace(served, url=weights_source.redirect("moved.bin", served.url))

        path = ensure_weight(weight, models_dir)

        assert weights_source.paths == ["/moved.bin", "/served.bin"]
        assert path.read_bytes() == BODY
        assert _records(models_dir)["served.bin"]["url"] == weight.url
        assert weight_status(weight, models_dir).state == "verified"


class TestFileAlreadyThere:
    def test_file_with_the_registered_hash_is_used_without_a_download(
        self, weights_source: LocalSource, models_dir: Path, hashed: list[Path]
    ) -> None:
        weight = weights_source.weight(BODY)
        path = _place(models_dir, weight, BODY)

        assert ensure_weight(weight, models_dir, fetch=False) == path
        assert hashed == [path]
        assert weights_source.requests == []

    def test_first_check_is_recorded_as_a_file_that_was_not_fetched(
        self, weights_source: LocalSource, models_dir: Path
    ) -> None:
        weight = weights_source.weight(BODY)
        path = _place(models_dir, weight, BODY)

        ensure_weight(weight, models_dir)

        record = _records(models_dir)["small.bin"]
        assert record["fetched_at"] is None
        assert datetime.fromisoformat(record["verified_at"]).tzinfo is not None
        assert record["sha256"] == _sha256(BODY)
        assert record["size"] == len(BODY)
        assert record["url"] == weight.url
        assert record["modified_ns"] == path.stat().st_mtime_ns

    def test_recorded_file_is_not_hashed_again(
        self, weights_source: LocalSource, models_dir: Path, hashed: list[Path]
    ) -> None:
        weight = weights_source.weight(BODY)
        placed = _place(models_dir, weight, BODY)
        fetched = ensure_weight(weights_source.weight(OTHER_BODY, "fetched.bin"), models_dir)
        ensure_weight(weight, models_dir)
        hashed.clear()
        requests = len(weights_source.requests)

        assert ensure_weight(weight, models_dir) == placed
        assert ensure_weight(weights_source.weight(OTHER_BODY, "fetched.bin"), models_dir) == (
            fetched
        )
        assert hashed == []
        assert len(weights_source.requests) == requests

    def test_file_modified_since_its_record_is_hashed_again(
        self, weights_source: LocalSource, models_dir: Path, hashed: list[Path]
    ) -> None:
        weight = weights_source.weight(BODY)
        path = _place(models_dir, weight, BODY)
        ensure_weight(weight, models_dir)
        first = _records(models_dir)["small.bin"]
        hashed.clear()
        os.utime(path, ns=(first["modified_ns"] + 10**9, first["modified_ns"] + 10**9))

        ensure_weight(weight, models_dir)

        assert hashed == [path]
        assert _records(models_dir)["small.bin"] == {
            **first,
            "modified_ns": first["modified_ns"] + 10**9,
        }

    def test_file_changed_since_its_record_is_not_trusted(
        self, weights_source: LocalSource, models_dir: Path
    ) -> None:
        weight = weights_source.weight(BODY)
        path = _place(models_dir, weight, BODY)
        ensure_weight(weight, models_dir)
        modified = path.stat().st_mtime_ns + 10**9
        path.write_bytes(OTHER_BODY)
        os.utime(path, ns=(modified, modified))

        with pytest.raises(WeightsMismatchError):
            ensure_weight(weight, models_dir)

    def test_record_of_another_hash_does_not_vouch_for_the_file(
        self, weights_source: LocalSource, models_dir: Path, hashed: list[Path]
    ) -> None:
        path = _place(models_dir, weights_source.weight(OTHER_BODY), OTHER_BODY)
        ensure_weight(weights_source.weight(OTHER_BODY), models_dir)
        hashed.clear()

        with pytest.raises(WeightsMismatchError):
            ensure_weight(weights_source.weight(BODY), models_dir)

        assert hashed == [path]

    def test_file_with_a_wrong_hash_is_refused_and_left_as_it_is(
        self, weights_source: LocalSource, models_dir: Path
    ) -> None:
        weight = weights_source.weight(BODY)
        path = _place(models_dir, weight, OTHER_BODY)

        with pytest.raises(WeightsMismatchError) as raised:
            ensure_weight(weight, models_dir)

        message = str(raised.value)
        assert str(path) in message
        assert f"expected sha256 {_sha256(BODY)}" in message
        assert f"found sha256 {_sha256(OTHER_BODY)}" in message
        assert "Move it away or delete it and run `belljar models fetch`" in message
        assert weight.url in message
        assert path.read_bytes() == OTHER_BODY
        assert _names(models_dir) == ["small.bin"]
        assert weights_source.requests == []

    def test_file_with_a_wrong_size_is_refused_without_being_hashed(
        self, weights_source: LocalSource, models_dir: Path, hashed: list[Path]
    ) -> None:
        weight = weights_source.weight(BODY)
        path = _place(models_dir, weight, BODY[:-1])

        with pytest.raises(WeightsMismatchError) as raised:
            ensure_weight(weight, models_dir)

        message = str(raised.value)
        assert str(path) in message
        assert "expected 5120 bytes, found 5119 bytes" in message
        assert "Move it away or delete it and run `belljar models fetch`" in message
        assert raised.value.actual_size == len(BODY) - 1
        assert raised.value.actual_sha256 is None
        assert hashed == []
        assert path.read_bytes() == BODY[:-1]
        assert _names(models_dir) == ["small.bin"]
        assert weights_source.requests == []

    def test_manifest_that_cannot_be_parsed_is_replaced_after_hashing(
        self,
        weights_source: LocalSource,
        models_dir: Path,
        hashed: list[Path],
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        weight = weights_source.weight(BODY)
        path = _place(models_dir, weight, BODY)
        (models_dir / MANIFEST_NAME).write_text("{not json")

        with caplog.at_level(logging.WARNING, logger="belljar.io.verified_files"):
            ensure_weight(weight, models_dir)

        assert hashed == [path]
        assert "could not be read" in caplog.text
        assert _records(models_dir)["small.bin"]["sha256"] == _sha256(BODY)

    def test_records_of_other_files_are_kept(
        self, weights_source: LocalSource, models_dir: Path
    ) -> None:
        first = weights_source.weight(BODY, "first.bin")
        second = weights_source.weight(OTHER_BODY, "second.bin")

        ensure_weight(first, models_dir)
        record_of_first = _records(models_dir)["first.bin"]
        ensure_weight(second, models_dir)

        assert _records(models_dir) == {
            "first.bin": record_of_first,
            "second.bin": _records(models_dir)["second.bin"],
        }
        assert _records(models_dir)["second.bin"]["name"] == "second"

    @pytest.mark.skipif(os.geteuid() == 0, reason="the superuser writes to any directory")
    def test_file_in_a_directory_that_cannot_be_written_is_used_without_a_record(
        self,
        weights_source: LocalSource,
        models_dir: Path,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        weight = weights_source.weight(BODY)
        path = _place(models_dir, weight, BODY)
        models_dir.chmod(0o555)

        try:
            with caplog.at_level(logging.WARNING, logger="belljar.io.verified_files"):
                assert ensure_weight(weight, models_dir) == path
        finally:
            models_dir.chmod(0o755)

        assert "could not be written" in caplog.text
        assert _names(models_dir) == ["small.bin"]


class TestStatus:
    def test_states_follow_the_file_and_its_record(
        self, weights_source: LocalSource, models_dir: Path
    ) -> None:
        weight = weights_source.weight(BODY)
        missing = weight_status(weight, models_dir)
        path = _place(models_dir, weight, BODY)
        unverified = weight_status(weight, models_dir)
        ensure_weight(weight, models_dir)
        verified = weight_status(weight, models_dir)
        path.write_bytes(BODY[:7])
        wrong_size = weight_status(weight, models_dir)

        assert (missing.state, missing.size_on_disk) == ("missing", None)
        assert (unverified.state, unverified.size_on_disk) == ("unverified", len(BODY))
        assert (verified.state, verified.size_on_disk) == ("verified", len(BODY))
        assert (wrong_size.state, wrong_size.size_on_disk) == ("wrong_size", 7)
        assert missing.path == verified.path == path
        assert verified.weight is weight

    def test_status_neither_hashes_nor_writes(
        self, weights_source: LocalSource, models_dir: Path, hashed: list[Path]
    ) -> None:
        weight = weights_source.weight(BODY)
        _place(models_dir, weight, BODY)

        weight_status(weight, models_dir)

        assert hashed == []
        assert _names(models_dir) == ["small.bin"]
        assert weights_source.requests == []


class TestRegistrationWeights:
    def test_both_files_are_fetched_into_the_models_directory_of_the_settings(
        self, small_registry: tuple[WeightFile, WeightFile], tmp_path: Path
    ) -> None:
        sam, dinov2 = small_registry
        config = BelljarConfig(home_dir=tmp_path / "home")
        calls: list[tuple[str, int, int]] = []

        found = ensure_registration_weights(
            config, progress=lambda weight, done, total: calls.append((weight.name, done, total))
        )

        assert found == RegistrationWeights(
            sam=config.models_dir / sam.file_name, dinov2=config.models_dir / dinov2.file_name
        )
        assert hashlib.sha256(found.sam.read_bytes()).hexdigest() == sam.sha256
        assert hashlib.sha256(found.dinov2.read_bytes()).hexdigest() == dinov2.sha256
        assert calls[0] == ("sam_small", 0, sam.size)
        assert calls[-1] == ("dinov2_small", dinov2.size, dinov2.size)
        assert set(_records(config.models_dir)) == {sam.file_name, dinov2.file_name}

    def test_missing_files_without_fetching_are_a_typed_outcome(
        self,
        small_registry: tuple[WeightFile, WeightFile],
        weights_source: LocalSource,
        tmp_path: Path,
    ) -> None:
        sam, _ = small_registry
        config = BelljarConfig(home_dir=tmp_path / "home")

        with pytest.raises(WeightsUnavailableError) as raised:
            ensure_registration_weights(config, fetch=False)

        assert raised.value.weight is sam
        assert weights_source.requests == []
        assert not config.models_dir.exists()

    def test_files_that_are_there_are_found_without_fetching(
        self,
        small_registry: tuple[WeightFile, WeightFile],
        weights_source: LocalSource,
        tmp_path: Path,
    ) -> None:
        config = BelljarConfig(home_dir=tmp_path / "home")
        fetched = ensure_registration_weights(config)
        requests = len(weights_source.requests)

        assert ensure_registration_weights(config, fetch=False) == fetched
        assert len(weights_source.requests) == requests

    def test_progress_and_fetch_are_taken_by_keyword_only(self, tmp_path: Path) -> None:
        config = BelljarConfig(home_dir=tmp_path / "home")

        with pytest.raises(TypeError, match="positional"):
            ensure_registration_weights(config, None, False)

    def test_one_missing_file_is_named_when_the_other_is_there(
        self, small_registry: tuple[WeightFile, WeightFile], tmp_path: Path
    ) -> None:
        sam, dinov2 = small_registry
        config = BelljarConfig(home_dir=tmp_path / "home")
        ensure_weight(sam, config.models_dir)

        with pytest.raises(WeightsUnavailableError, match=dinov2.file_name) as raised:
            ensure_registration_weights(config, fetch=False)

        assert raised.value.weight is dinov2


class TestEnsureFiles:
    def test_file_that_fails_does_not_stop_the_ones_after_it(
        self, weights_source: LocalSource, models_dir: Path
    ) -> None:
        absent = weights_source.unserved_weight(BODY, "absent.bin")
        served = weights_source.weight(OTHER_BODY, "served.bin")

        errors = verified_files.ensure_files((absent, served), models_dir)

        assert [type(error) for error in errors] == [WeightsUnavailableError]
        assert errors[0].file is absent
        assert (models_dir / "served.bin").read_bytes() == OTHER_BODY
        assert weight_status(served, models_dir).state == "verified"

    def test_no_errors_when_every_file_is_ready(
        self, weights_source: LocalSource, models_dir: Path
    ) -> None:
        files = (weights_source.weight(BODY, "one.bin"), weights_source.weight(BODY, "two.bin"))

        assert verified_files.ensure_files(files, models_dir) == []
        assert weights_source.paths == ["/one.bin", "/two.bin"]
