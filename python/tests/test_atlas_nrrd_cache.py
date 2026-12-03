"""Decoding gzip NRRD volumes into a cache, against what pynrrd reads from the same files."""

from __future__ import annotations

import gzip
import hashlib
import os
import shutil
import time
from pathlib import Path
from typing import TYPE_CHECKING, BinaryIO

import nrrd
import numpy as np
import pytest

from belljar.atlas import nrrd_cache
from belljar.atlas.nrrd_cache import (
    DecodeProgress,
    NrrdStreamError,
    UnsupportedNrrdError,
    VolumeHeader,
    cache_path,
    is_cached,
    open_volume,
    read_volume_header,
)
from tests import atlas_source

if TYPE_CHECKING:
    from numpy.typing import NDArray

SIZES = atlas_source.SIZES


def _write(folder: Path, volume: NDArray, name: str = "volume.nrrd", **header: object) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / name
    path.write_bytes(atlas_source.nrrd_bytes(volume, folder, **header))
    return path


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _open(source: Path, cache_dir: Path, progress: DecodeProgress | None = None) -> NDArray:
    return open_volume(source, _sha256(source), cache_dir, progress=progress)


def _with_data(source: Path, data: bytes) -> None:
    """Replace the data of an NRRD file with the gzip of ``data``, keeping its header."""
    header, _, _ = source.read_bytes().partition(b"\n\n")
    source.write_bytes(header + b"\n\n" + gzip.compress(data))


@pytest.fixture
def cache_dir(tmp_path: Path) -> Path:
    return tmp_path / "cache"


@pytest.fixture
def decodes(monkeypatch: pytest.MonkeyPatch) -> list[Path]:
    """The source files decoded, in order."""
    calls: list[Path] = []
    decode = nrrd_cache._decode

    def recording(
        source: Path, header: VolumeHeader, out: BinaryIO, progress: DecodeProgress | None
    ) -> None:
        calls.append(source)
        decode(source, header, out, progress)

    monkeypatch.setattr(nrrd_cache, "_decode", recording)
    return calls


class TestDecoding:
    @pytest.mark.parametrize(
        "volume",
        [atlas_source.annotation_volume(), atlas_source.reference_volume()],
        ids=["uint32", "uint8"],
    )
    def test_cache_holds_what_pynrrd_reads(
        self, volume: NDArray, tmp_path: Path, cache_dir: Path
    ) -> None:
        source = _write(tmp_path, volume)
        read, _ = nrrd.read(str(source))

        cached = _open(source, cache_dir)

        assert cached.shape == read.shape == SIZES
        assert cached.dtype == read.dtype == volume.dtype
        np.testing.assert_array_equal(cached, read)
        np.testing.assert_array_equal(cached, volume)

    def test_ids_above_two_to_the_24th_are_intact(self, tmp_path: Path, cache_dir: Path) -> None:
        volume = atlas_source.annotation_volume()
        volume[3, 2, 1] = 614454277
        volume[6, 4, 5] = 2**32 - 1

        cached = _open(_write(tmp_path, volume), cache_dir)

        assert cached.dtype == np.uint32
        assert cached[3, 2, 1] == 614454277
        assert cached[6, 4, 5] == 2**32 - 1
        assert int(cached.max()) > 2**24

    def test_volume_is_mapped_read_only_from_the_cache_file(
        self, tmp_path: Path, cache_dir: Path
    ) -> None:
        source = _write(tmp_path, atlas_source.reference_volume())

        cached = _open(source, cache_dir)

        assert isinstance(cached, np.memmap)
        assert Path(cached.filename) == cache_path(source, _sha256(source), cache_dir)
        assert not cached.flags.writeable
        assert [path.name for path in cache_dir.iterdir()] == [
            f"volume.{_sha256(source)}.c-order.npy"
        ]

    def test_plane_of_the_first_axis_is_one_run_of_the_file(
        self, tmp_path: Path, cache_dir: Path
    ) -> None:
        volume = atlas_source.annotation_volume()
        source = _write(tmp_path, volume)

        cached = _open(source, cache_dir)

        assert cached.flags.c_contiguous
        raw = cache_path(source, _sha256(source), cache_dir).read_bytes()
        planes = raw[len(raw) - volume.nbytes :]
        plane_bytes = volume[0].nbytes
        for index in range(SIZES[0]):
            run = planes[index * plane_bytes : (index + 1) * plane_bytes]
            assert run == volume[index].astype("<u4").tobytes()

    @pytest.mark.parametrize("planes_per_pass", [1, 2, 3, 7, 100])
    def test_volume_is_the_same_however_many_passes_decode_it(
        self,
        planes_per_pass: int,
        tmp_path: Path,
        cache_dir: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        volume = atlas_source.annotation_volume()
        monkeypatch.setattr(nrrd_cache, "_BLOCK_BYTES", planes_per_pass * volume[0].nbytes)
        calls: list[tuple[int, int, str]] = []

        cached = _open(
            _write(tmp_path, volume), cache_dir, progress=lambda *call: calls.append(call)
        )

        np.testing.assert_array_equal(cached, volume)
        passes = -(-SIZES[0] // planes_per_pass)
        message = "Decoding volume.nrrd into the cache"
        assert calls == [(done, passes, message) for done in range(passes + 1)]

    def test_block_smaller_than_a_plane_still_decodes_plane_by_plane(
        self, tmp_path: Path, cache_dir: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        volume = atlas_source.reference_volume()
        monkeypatch.setattr(nrrd_cache, "_BLOCK_BYTES", 1)

        np.testing.assert_array_equal(_open(_write(tmp_path, volume), cache_dir), volume)


class TestCache:
    def test_cache_is_reused_without_decoding_again(
        self, tmp_path: Path, cache_dir: Path, decodes: list[Path]
    ) -> None:
        volume = atlas_source.annotation_volume()
        source = _write(tmp_path, volume)
        _open(source, cache_dir)
        calls: list[tuple[int, int, str]] = []

        again = _open(source, cache_dir, progress=lambda *call: calls.append(call))

        assert decodes == [source]
        assert calls == []
        np.testing.assert_array_equal(again, volume)

    def test_cache_is_rebuilt_when_the_source_changes(
        self, tmp_path: Path, cache_dir: Path, decodes: list[Path]
    ) -> None:
        source = _write(tmp_path, atlas_source.reference_volume(seed=1))
        _open(source, cache_dir)
        changed = atlas_source.reference_volume(seed=2)
        _write(tmp_path, changed)

        cached = _open(source, cache_dir)

        assert decodes == [source, source]
        np.testing.assert_array_equal(cached, changed)
        assert [path.name for path in cache_dir.iterdir()] == [
            f"volume.{_sha256(source)}.c-order.npy"
        ]

    def test_caches_of_other_files_are_kept(self, tmp_path: Path, cache_dir: Path) -> None:
        first = _write(tmp_path, atlas_source.reference_volume(seed=1), "first.nrrd")
        second = _write(tmp_path, atlas_source.reference_volume(seed=2), "first.second.nrrd")

        _open(first, cache_dir)
        _open(second, cache_dir)
        _open(first, cache_dir)

        assert sorted(path.name for path in cache_dir.iterdir()) == sorted(
            [
                f"first.{_sha256(first)}.c-order.npy",
                f"first.second.{_sha256(second)}.c-order.npy",
            ]
        )

    def test_cache_written_in_another_layout_is_not_read_and_is_removed(
        self, tmp_path: Path, cache_dir: Path, decodes: list[Path]
    ) -> None:
        volume = atlas_source.reference_volume()
        source = _write(tmp_path, volume)
        cache_dir.mkdir()
        untagged = cache_dir / f"volume.{_sha256(source)}.npy"
        stream_order = cache_dir / f"volume.{_sha256(source)}.f-order.npy"
        np.save(untagged, volume)
        np.save(stream_order, np.asfortranarray(volume))

        cached = _open(source, cache_dir)

        assert decodes == [source]
        np.testing.assert_array_equal(cached, volume)
        assert [path.name for path in cache_dir.iterdir()] == [
            f"volume.{_sha256(source)}.c-order.npy"
        ]

    def test_interrupted_decode_leaves_nothing_in_the_cache(
        self, tmp_path: Path, cache_dir: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        volume = atlas_source.annotation_volume()
        monkeypatch.setattr(nrrd_cache, "_BLOCK_BYTES", 2 * volume[0].nbytes)
        source = _write(tmp_path, volume)

        def interrupt(done: int, total: int, message: str) -> None:
            if done == 2:
                raise KeyboardInterrupt

        with pytest.raises(KeyboardInterrupt):
            _open(source, cache_dir, progress=interrupt)

        assert list(cache_dir.iterdir()) == []
        np.testing.assert_array_equal(_open(source, cache_dir), volume)

    def test_cache_another_process_put_in_place_is_used_when_it_cannot_be_replaced(
        self, tmp_path: Path, cache_dir: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        volume = atlas_source.annotation_volume()
        source = _write(tmp_path, volume)
        replace = os.replace

        def placed_meanwhile(part: Path, target: Path) -> None:
            if target.suffix != ".npy":
                replace(part, target)
                return
            shutil.copyfile(part, target)
            raise PermissionError(13, "The file is mapped by another process", str(target))

        monkeypatch.setattr(os, "replace", placed_meanwhile)

        cached = _open(source, cache_dir)

        np.testing.assert_array_equal(cached, volume)
        assert [path.name for path in cache_dir.iterdir()] == [
            cache_path(source, _sha256(source), cache_dir).name
        ]

    def test_cache_that_cannot_be_put_in_place_is_an_error_when_none_is_there(
        self, tmp_path: Path, cache_dir: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        source = _write(tmp_path, atlas_source.annotation_volume())

        def refuse(part: Path, target: Path) -> None:
            raise PermissionError(13, "Permission denied", str(target))

        monkeypatch.setattr(os, "replace", refuse)

        with pytest.raises(PermissionError):
            _open(source, cache_dir)

        assert list(cache_dir.iterdir()) == []

    def test_cache_that_was_cut_short_is_written_again(
        self, tmp_path: Path, cache_dir: Path, decodes: list[Path]
    ) -> None:
        volume = atlas_source.annotation_volume()
        source = _write(tmp_path, volume)
        _open(source, cache_dir)
        path = cache_path(source, _sha256(source), cache_dir)
        path.write_bytes(path.read_bytes()[:-40])

        cached = _open(source, cache_dir)

        assert decodes == [source, source]
        np.testing.assert_array_equal(cached, volume)

    def test_cache_of_another_shape_is_written_again(
        self, tmp_path: Path, cache_dir: Path, decodes: list[Path]
    ) -> None:
        volume = atlas_source.reference_volume()
        source = _write(tmp_path, volume)
        cache_dir.mkdir()
        np.save(cache_path(source, _sha256(source), cache_dir), volume.transpose(2, 1, 0))

        cached = _open(source, cache_dir)

        assert decodes == [source]
        np.testing.assert_array_equal(cached, volume)

    def test_part_file_left_long_ago_is_removed_and_a_recent_one_kept(
        self, tmp_path: Path, cache_dir: Path
    ) -> None:
        source = _write(tmp_path, atlas_source.reference_volume())
        cache_dir.mkdir()
        name = cache_path(source, _sha256(source), cache_dir).name
        left_long_ago = cache_dir / f"{name}.0123abcd.part"
        being_written = cache_dir / f"{name}.89ef4567.part"
        left_long_ago.write_bytes(b"half a volume")
        being_written.write_bytes(b"half a volume")
        an_hour_ago = time.time() - 3600
        os.utime(left_long_ago, (an_hour_ago, an_hour_ago))

        _open(source, cache_dir)

        assert sorted(path.name for path in cache_dir.iterdir()) == sorted(
            [name, being_written.name]
        )


class TestIsCached:
    def test_cache_is_there_once_the_volume_was_opened(
        self, tmp_path: Path, cache_dir: Path
    ) -> None:
        source = _write(tmp_path, atlas_source.reference_volume())
        before = is_cached(source, _sha256(source), cache_dir)

        _open(source, cache_dir)

        assert before is False
        assert is_cached(source, _sha256(source), cache_dir) is True
        assert is_cached(source, "0" * 64, cache_dir) is False

    def test_asking_decodes_and_writes_nothing(
        self, tmp_path: Path, cache_dir: Path, decodes: list[Path]
    ) -> None:
        source = _write(tmp_path, atlas_source.reference_volume())

        assert is_cached(source, _sha256(source), cache_dir) is False
        assert decodes == []
        assert not cache_dir.exists()

    def test_cache_is_told_without_its_source(self, tmp_path: Path, cache_dir: Path) -> None:
        source = _write(tmp_path, atlas_source.reference_volume())
        sha256 = _sha256(source)
        _open(source, cache_dir)
        source.unlink()

        assert is_cached(source, sha256, cache_dir) is True

    def test_file_that_is_not_a_volume_is_not_a_cache(
        self, tmp_path: Path, cache_dir: Path
    ) -> None:
        source = _write(tmp_path, atlas_source.reference_volume())
        cache_dir.mkdir()
        cache_path(source, _sha256(source), cache_dir).write_bytes(b"cut off")

        assert is_cached(source, _sha256(source), cache_dir) is False


class TestRefusals:
    @pytest.mark.parametrize(
        ("volume", "header", "reason"),
        [
            (np.zeros(SIZES, dtype=np.int16), {}, "its type is 'int16'"),
            (np.zeros(SIZES, dtype=np.float32), {}, "its type is 'float'"),
            (np.zeros(SIZES[:2], dtype=np.uint8), {}, "its dimension is 2"),
            (np.zeros((2, *SIZES), dtype=np.uint8), {}, "its dimension is 4"),
            (np.zeros(SIZES, dtype=np.uint8), {"encoding": "raw"}, "its encoding is 'raw'"),
            (np.zeros(SIZES, dtype=">u4"), {}, "its byte order is 'big'"),
            (np.zeros(SIZES, dtype=np.uint8), {"byte skip": 4}, "'byte skip' to 4"),
        ],
        ids=["int16", "float32", "2d", "4d", "raw", "big-endian", "byte-skip"],
    )
    def test_volume_this_reader_does_not_decode_is_refused(
        self, volume: NDArray, header: dict[str, object], reason: str, tmp_path: Path
    ) -> None:
        source = _write(tmp_path, volume, **header)

        with pytest.raises(UnsupportedNrrdError) as raised:
            read_volume_header(source)

        assert str(source) in str(raised.value)
        assert reason in str(raised.value)

    def test_refused_volume_is_not_decoded(self, tmp_path: Path, cache_dir: Path) -> None:
        source = _write(tmp_path, np.zeros(SIZES, dtype=np.int16))

        with pytest.raises(UnsupportedNrrdError):
            _open(source, cache_dir)

        assert not cache_dir.exists()

    def test_data_kept_in_another_file_is_refused(self, tmp_path: Path) -> None:
        source = tmp_path / "detached.nhdr"
        source.write_text(
            "NRRD0004\ntype: uint8\ndimension: 3\nsizes: 7 5 6\nencoding: gzip\n"
            "data file: detached.raw.gz\n"
        )

        with pytest.raises(UnsupportedNrrdError, match="kept in another file"):
            read_volume_header(source)

    def test_sizes_without_a_voxel_are_refused(self, tmp_path: Path) -> None:
        source = tmp_path / "empty.nrrd"
        source.write_bytes(
            b"NRRD0004\ntype: uint8\ndimension: 3\nsizes: 7 0 6\nencoding: gzip\n\n"
        )

        with pytest.raises(UnsupportedNrrdError, match=r"its sizes are \(7, 0, 6\)"):
            read_volume_header(source)

    def test_file_that_is_not_nrrd_is_refused(self, tmp_path: Path) -> None:
        source = tmp_path / "volume.nrrd"
        source.write_bytes(b"II*\x00 a TIFF, by its first bytes\n\n")

        with pytest.raises(UnsupportedNrrdError, match="is not an NRRD file"):
            read_volume_header(source)

    def test_header_is_read_with_its_sizes_in_order(self, tmp_path: Path) -> None:
        header = read_volume_header(_write(tmp_path, atlas_source.annotation_volume()))

        assert header.sizes == SIZES
        assert header.dtype == np.dtype("<u4")
        assert header.nbytes == 7 * 5 * 6 * 4


class TestDamagedData:
    def test_data_shorter_than_the_header_says_is_refused(
        self, tmp_path: Path, cache_dir: Path
    ) -> None:
        source = _write(tmp_path, atlas_source.reference_volume())
        _with_data(source, bytes(7 * 5 * 6 - 1))

        with pytest.raises(NrrdStreamError, match="ends before the 210 bytes"):
            _open(source, cache_dir)

        assert list(cache_dir.iterdir()) == []

    def test_data_longer_than_the_header_says_is_refused(
        self, tmp_path: Path, cache_dir: Path
    ) -> None:
        source = _write(tmp_path, atlas_source.reference_volume())
        _with_data(source, bytes(7 * 5 * 6 + 1))

        with pytest.raises(NrrdStreamError, match="longer than the 210 bytes"):
            _open(source, cache_dir)

        assert list(cache_dir.iterdir()) == []

    def test_stream_that_is_cut_off_is_refused(self, tmp_path: Path, cache_dir: Path) -> None:
        source = _write(tmp_path, atlas_source.annotation_volume())
        source.write_bytes(source.read_bytes()[:-20])

        with pytest.raises(NrrdStreamError, match="is damaged"):
            _open(source, cache_dir)

        assert list(cache_dir.iterdir()) == []
