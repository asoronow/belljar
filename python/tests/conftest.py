"""Shared test fixtures for belljar tests."""

import shutil
from collections.abc import Iterator
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pytest

from belljar.atlas import files as atlas_files
from belljar.config import BelljarConfig
from belljar.io import model_files
from belljar.registration import weights
from tests import atlas_source
from tests.weights_source import LocalSource

if TYPE_CHECKING:
    from tests.alignment_synthetic import Run


@pytest.fixture
def synthetic_atlas() -> np.ndarray:
    """Create a small synthetic atlas volume for testing.

    Returns a 100x60x50 uint8 volume with distinct regions.
    """
    volume = np.zeros((100, 60, 50), dtype=np.uint8)
    # Create some structure: gradient along z-axis
    for z in range(100):
        volume[z] = int(255 * z / 99)
    # Add a bright sphere in the center
    z, y, x = np.ogrid[30:70, 15:45, 10:40]
    sphere_mask = ((z - 50) ** 2 + (y - 30) ** 2 + (x - 25) ** 2) < 15**2
    volume[30:70, 15:45, 10:40][sphere_mask] = 200
    return volume


@pytest.fixture
def synthetic_annotation() -> np.ndarray:
    """Create a small synthetic annotation volume for testing.

    Returns a 100x60x50 uint32 volume with labeled regions.
    """
    annotation = np.zeros((100, 60, 50), dtype=np.uint32)
    # Region 1: top half
    annotation[:50] = 1
    # Region 2: bottom half
    annotation[50:] = 2
    # Region 3: center sphere
    z, y, x = np.ogrid[30:70, 15:45, 10:40]
    sphere_mask = ((z - 50) ** 2 + (y - 30) ** 2 + (x - 25) ** 2) < 15**2
    annotation[30:70, 15:45, 10:40][sphere_mask] = 3
    return annotation


def _structured_slice(size: int) -> np.ndarray:
    """Blurred discs on a two-tone background: enough structure to register."""
    import cv2

    yy, xx = np.mgrid[0:size, 0:size]
    image = np.full((size, size), 40.0, dtype=np.float32)
    image[: size // 2] = 90.0
    scale = size / 64
    for cx, cy, radius, value in [
        (32, 32, 16, 220),
        (22, 30, 4, 60),
        (42, 36, 3, 160),
        (32, 18, 3, 250),
    ]:
        mask = ((xx - cx * scale) ** 2 + (yy - cy * scale) ** 2) < (radius * scale) ** 2
        image[mask] = value
    blurred = cv2.GaussianBlur(image, (0, 0), 1.5 * scale)
    return blurred.astype(np.uint8)


@pytest.fixture
def structured_tissue() -> np.ndarray:
    """256x256 tissue image that matches ``structured_provider`` slices."""
    return _structured_slice(256)


@pytest.fixture
def structured_provider():
    """AtlasProvider over a 100x64x64 volume whose every z slice has the same
    structure: region 1 top half, region 2 bottom half, region 3 central disc."""
    from unittest.mock import MagicMock

    from belljar.atlas.provider import AtlasProvider

    size = 64
    reference = np.repeat(_structured_slice(size)[None], 100, axis=0)
    annotation = np.zeros((100, size, size), dtype=np.uint32)
    annotation[:, : size // 2] = 1
    annotation[:, size // 2 :] = 2
    yy, xx = np.mgrid[0:size, 0:size]
    disc = ((xx - 32) ** 2 + (yy - 32) ** 2) < 16**2
    annotation[:, disc] = 3

    atlas = MagicMock()
    atlas.reference = reference
    atlas.annotation = annotation
    atlas.resolution = (10.0, 10.0, 10.0)
    atlas.structures = {
        1: {"name": "Top", "acronym": "TOP", "rgb_triplet": [255, 0, 0]},
        2: {"name": "Bottom", "acronym": "BOT", "rgb_triplet": [0, 255, 0]},
        3: {"name": "Disc", "acronym": "DSC", "rgb_triplet": [0, 0, 255]},
    }
    for region_id, structure in atlas.structures.items():
        structure["structure_id_path"] = [997, region_id]
    provider = AtlasProvider("test_atlas")
    provider._atlas = atlas
    return provider


@pytest.fixture
def brainglobe(
    monkeypatch: pytest.MonkeyPatch, tmp_path_factory: pytest.TempPathFactory
) -> atlas_source.BrainGlobe:
    """BrainGlobe replaced by a stand-in with an empty directory; nothing is downloaded."""
    import brainglobe_atlasapi

    root = tmp_path_factory.mktemp("brainglobe")
    stand_in = atlas_source.BrainGlobe(root / "atlases")
    (root / "bg_config.conf").write_text(
        f"[default_dirs]\nbrainglobe_dir = {stand_in.directory}\n", encoding="utf-8"
    )
    monkeypatch.setenv("BRAINGLOBE_CONFIG_DIR", str(root))
    monkeypatch.setattr(brainglobe_atlasapi, "BrainGlobeAtlas", stand_in.load)
    return stand_in


@pytest.fixture(autouse=True)
def no_pipeline_weights(monkeypatch: pytest.MonkeyPatch) -> None:
    """The estimator and the detectors are large files on the network: no test fetches them."""
    monkeypatch.setattr(model_files, "PIPELINE_WEIGHTS", ())


@pytest.fixture
def weights_source(monkeypatch: pytest.MonkeyPatch) -> Iterator[LocalSource]:
    """A web server on a loopback port that serves registered files, reached without a proxy."""
    for name in ("no_proxy", "NO_PROXY"):
        monkeypatch.setenv(name, "127.0.0.1")
    with LocalSource() as source:
        yield source


@pytest.fixture
def small_registry(
    weights_source: LocalSource, monkeypatch: pytest.MonkeyPatch
) -> tuple[weights.WeightFile, weights.WeightFile]:
    """The registration's weight files replaced by two small ones the local server serves."""
    sam = weights_source.weight(b"segmentation weights\n" * 40, "sam_small.pth")
    dinov2 = weights_source.weight(b"feature weights\n" * 30, "dinov2_small.safetensors")
    monkeypatch.setattr(weights, "SAM_VIT_B", sam)
    monkeypatch.setattr(weights, "DINOV2_VIT_S14", dinov2)
    monkeypatch.setattr(weights, "REGISTRATION_WEIGHTS", (sam, dinov2))
    return sam, dinov2


@pytest.fixture
def small_atlas_files(
    weights_source: LocalSource,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path_factory: pytest.TempPathFactory,
) -> tuple[atlas_files.AtlasFile, atlas_files.AtlasFile, atlas_files.AtlasFile]:
    """The atlas files replaced by three small gzip NRRD volumes the local server serves.

    Returns the annotation, the averaged Nissl and the single-brain Nissl.
    """
    scratch = tmp_path_factory.mktemp("nrrd_source")
    bodies = {
        "annotation_small.nrrd": atlas_source.annotation_volume(),
        "averaged_small.nrrd": atlas_source.reference_volume(seed=1),
        "single_small.nrrd": atlas_source.reference_volume(seed=2),
    }
    annotation, averaged, single = (
        atlas_source.served_atlas_file(
            weights_source, atlas_source.nrrd_bytes(volume, scratch), file_name
        )
        for file_name, volume in bodies.items()
    )
    monkeypatch.setattr(atlas_files, "ANNOTATION_2022", annotation)
    monkeypatch.setattr(atlas_files, "AVERAGED_NISSL", averaged)
    monkeypatch.setattr(atlas_files, "SINGLE_BRAIN_NISSL", single)
    monkeypatch.setattr(atlas_files, "ATLAS_FILES", (annotation, averaged, single))
    monkeypatch.setattr(
        atlas_files,
        "REFERENCE_FILES",
        {"averaged_nissl": averaged, "single_brain_nissl": single},
    )
    return annotation, averaged, single


@pytest.fixture(scope="session")
def synthetic_align_run(tmp_path_factory: pytest.TempPathFactory) -> "Run":
    """The align step run once over the synthetic slides, for the tests that read its output.

    The output directory is shared by every test of the session, so none may
    write into it.
    """
    from tests import alignment_synthetic

    return alignment_synthetic.run_step(tmp_path_factory.mktemp("synthetic_align_run"))


@pytest.fixture(scope="session")
def real_atlas_home(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Path]:
    """A home directory of the test run that links to the atlas files of this machine.

    The files in ``~/.belljar/nrrd`` are only read: the manifest of their
    checks and the six gigabytes of decoded volumes are written under the
    home directory made here, and the decoded volumes are removed when the
    run is done. A test that asks for it is skipped without the files.
    """
    source = Path.home() / ".belljar" / "nrrd"
    files = (atlas_files.ANNOTATION_2022, atlas_files.AVERAGED_NISSL)
    missing = [file.file_name for file in files if not (source / file.file_name).is_file()]
    if missing:
        pytest.skip(f"atlas files not in {source}: {', '.join(missing)}")
    home = tmp_path_factory.mktemp("atlas_home")
    (home / "nrrd").mkdir()
    for file in files:
        (home / "nrrd" / file.file_name).symlink_to(source / file.file_name)
    try:
        yield home
    finally:
        shutil.rmtree(BelljarConfig(home_dir=home).atlas_cache_dir, ignore_errors=True)
