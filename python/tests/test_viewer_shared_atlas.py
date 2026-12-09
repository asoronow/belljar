"""The shared atlas over the two providers the pipeline uses, on small files and a stub."""

from __future__ import annotations

import threading
import time
from typing import TYPE_CHECKING, Any

import brainglobe_atlasapi
import numpy as np
import pytest

from belljar.atlas import file_provider
from belljar.atlas.file_provider import FileAtlasProvider
from belljar.atlas.files import ensure_atlas_files
from belljar.atlas.provider import AtlasProvider, AtlasUnavailableError
from belljar.config import AtlasConfig, BelljarConfig
from belljar.pipeline.progress import StepCancelled
from belljar.viewer.shared_atlas import SharedAtlas
from tests import atlas_source

if TYPE_CHECKING:
    from pathlib import Path


def _together(*reads: Any) -> list[Any]:
    """Run the reads on a thread each, started at once, and return what each gave."""
    start = threading.Barrier(len(reads))
    results: list[Any] = [None] * len(reads)

    def run(index: int) -> None:
        start.wait(5)
        results[index] = reads[index]()

    threads = [threading.Thread(target=run, args=(index,)) for index in range(len(reads))]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(10)
        assert not thread.is_alive()
    return results


@pytest.fixture
def file_config(small_atlas_files: object, tmp_path: Path) -> BelljarConfig:
    """Settings whose atlas is the one kept as files, three small ones in a home of their own."""
    config = BelljarConfig(
        home_dir=tmp_path / "home", atlas=AtlasConfig(atlas_name="allen_ccfv3_2022_10um")
    )
    ensure_atlas_files(config)
    return config


@pytest.fixture
def opened(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """The names of the files mapped by the file provider, each mapping taking a moment."""
    names: list[str] = []
    open_volume = file_provider.open_volume

    def slow(path: Path, *args: Any, **kwargs: Any) -> Any:
        names.append(path.name)
        time.sleep(0.2)
        return open_volume(path, *args, **kwargs)

    monkeypatch.setattr(file_provider, "open_volume", slow)
    return names


class StubBrainGlobeAtlas:
    """What the BrainGlobe provider reads of an atlas, counting how often one was made."""

    made = 0

    def __init__(self, name: str, *, check_latest: bool) -> None:
        assert check_latest is False
        type(self).made += 1
        time.sleep(0.2)
        self.reference = np.arange(4 * 6 * 8, dtype=np.uint16).reshape(4, 6, 8)
        self.annotation = np.ones((4, 6, 8), dtype=np.uint32)
        self.shape = self.annotation.shape
        self.resolution = (25.0, 25.0, 25.0)
        self.additional_references: dict[str, Any] = {}
        self.structures = {
            5: {"name": "Five", "acronym": "FV", "rgb_triplet": [1, 2, 3], "structure_id_path": [5]}
        }


@pytest.fixture
def brainglobe_config(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> BelljarConfig:
    """Settings whose atlas is one of BrainGlobe's, on this machine and served by the stub."""
    directory = tmp_path / "brainglobe" / "atlases"
    atlas_source.BrainGlobe(directory).place("allen_mouse_25um")
    (tmp_path / "brainglobe" / "bg_config.conf").write_text(
        f"[default_dirs]\nbrainglobe_dir = {directory}\n", encoding="utf-8"
    )
    monkeypatch.setenv("BRAINGLOBE_CONFIG_DIR", str(tmp_path / "brainglobe"))
    monkeypatch.setattr(StubBrainGlobeAtlas, "made", 0)
    monkeypatch.setattr(brainglobe_atlasapi, "BrainGlobeAtlas", StubBrainGlobeAtlas)
    return BelljarConfig(atlas=AtlasConfig(atlas_name="allen_mouse_25um"))


class TestFileProvider:
    def test_provider_is_still_a_file_provider_and_serves_its_files(
        self, file_config: BelljarConfig
    ) -> None:
        provider = SharedAtlas().provider(file_config)

        assert isinstance(provider, FileAtlasProvider)
        assert provider.shape == atlas_source.SIZES
        assert provider.ap_range == (0, atlas_source.SIZES[0] - 1)
        np.testing.assert_array_equal(provider.annotation, atlas_source.annotation_volume())
        assert provider.reference.dtype == np.uint8
        assert provider.annotation is provider.annotation

    def test_structure_map_is_read_once_through_the_lock(
        self, file_config: BelljarConfig, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        loads: list[int] = []
        load = file_provider.load_structure_map
        monkeypatch.setattr(file_provider, "load_structure_map", lambda: loads.append(1) or load())
        provider = SharedAtlas().provider(file_config)

        first, second = _together(lambda: provider.structure_map, lambda: provider.structure_map)

        assert first is second is provider.structure_map
        assert first[0]["acronym"] == "LIW"
        assert loads == [1]

    def test_prepare_and_a_read_at_once_map_each_volume_once(
        self, file_config: BelljarConfig, opened: list[str]
    ) -> None:
        provider = SharedAtlas().provider(file_config)
        assert isinstance(provider, FileAtlasProvider)

        _, annotation, reference = _together(
            provider.prepare, lambda: provider.annotation, lambda: provider.reference
        )

        assert sorted(opened) == sorted(file.file_name for file in provider.files)
        assert annotation is provider.annotation
        assert reference is provider.reference

    def test_thread_that_waits_for_a_load_gives_up_when_its_check_raises(
        self, file_config: BelljarConfig, opened: list[str]
    ) -> None:
        shared = SharedAtlas()
        provider = shared.provider(file_config)
        checks: list[int] = []

        def check() -> None:
            checks.append(1)
            raise StepCancelled

        def read_cancellable() -> str:
            while not opened:
                time.sleep(0.005)
            try:
                with shared.cancellable(check):
                    provider.annotation  # noqa: B018
            except StepCancelled:
                return "cancelled"
            return "read"

        loaded, outcome = _together(lambda: provider.annotation, read_cancellable)

        assert outcome == "cancelled"
        assert checks == [1]
        assert loaded is provider.annotation
        assert opened == [provider.files[0].file_name]


class TestBrainGlobeProvider:
    def test_provider_is_still_a_brainglobe_provider_and_serves_its_atlas(
        self, brainglobe_config: BelljarConfig
    ) -> None:
        provider = SharedAtlas().provider(brainglobe_config)

        assert isinstance(provider, AtlasProvider)
        assert provider.shape == (4, 6, 8)
        assert provider.resolution == (25.0, 25.0, 25.0)
        assert provider.reference.dtype == np.uint8
        assert provider.reference is provider.reference
        assert provider.structure_map is provider.structure_map
        assert provider.structure_map[5]["acronym"] == "FV"
        assert StubBrainGlobeAtlas.made == 1

    @pytest.mark.parametrize(
        ("first", "second"),
        [
            ("shape", "shape"),
            ("shape", "resolution"),
            ("atlas", "structure_map"),
            ("reference", "annotation"),
        ],
    )
    def test_atlas_asked_for_by_two_threads_at_once_is_made_once(
        self, brainglobe_config: BelljarConfig, first: str, second: str
    ) -> None:
        provider = SharedAtlas().provider(brainglobe_config)

        _together(lambda: getattr(provider, first), lambda: getattr(provider, second))

        assert StubBrainGlobeAtlas.made == 1

    def test_atlas_that_is_not_on_this_machine_is_refused_and_not_downloaded(
        self, brainglobe: atlas_source.BrainGlobe
    ) -> None:
        provider = SharedAtlas().provider(
            BelljarConfig(atlas=AtlasConfig(atlas_name="allen_mouse_25um"))
        )

        with pytest.raises(AtlasUnavailableError, match="belljar atlas fetch"):
            provider.annotation  # noqa: B018

        assert brainglobe.loaded == [] and brainglobe.downloaded == []

    def test_prepare_of_the_shared_provider_fetches_the_atlas(
        self, brainglobe: atlas_source.BrainGlobe
    ) -> None:
        provider = SharedAtlas().provider(
            BelljarConfig(atlas=AtlasConfig(atlas_name="allen_mouse_25um"))
        )
        assert isinstance(provider, AtlasProvider)

        provider.prepare()

        assert brainglobe.downloaded == ["allen_mouse_25um"]
        assert provider.shape == atlas_source.SIZES
