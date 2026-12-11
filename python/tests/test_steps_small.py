"""Step params and the small steps: projection, sharpening, screening, polarity."""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import TYPE_CHECKING
from unittest.mock import MagicMock

import cv2
import numpy as np
import pytest
import tifffile as tiff
from pydantic import ValidationError
from sahi.postprocess.backends import get_postprocess_backend

from belljar.atlas.provider import AtlasProvider
from belljar.config import BelljarConfig, DetectionConfig
from belljar.detection import detector
from belljar.detection.screening import screen_predictions
from belljar.imaging.polarity import Polarity, decide, from_pixels, to_bright_tissue
from belljar.pipeline.max_projection import MaxProjectionStep, max_project_file
from belljar.pipeline.params import (
    AlignParams,
    CollateParams,
    CountParams,
    DetectParams,
    EstimateParams,
    MaxProjectionParams,
    SharpenParams,
)
from belljar.pipeline.progress import NoProgress
from belljar.pipeline.sharpen import SharpenStep
from belljar.types import PositionAtlas

if TYPE_CHECKING:
    from numpy.typing import NDArray


def test_inputs_that_are_not_there_are_named_one_message_each(tmp_path: Path) -> None:
    absent = tmp_path / "absent"

    assert AlignParams(input_dir=absent, output_dir=tmp_path, alignments=[]).input_errors() == [
        f"Input directory does not exist: {absent}",
        "alignments list is empty",
    ]
    assert EstimateParams(
        input_dir=tmp_path, output_dir=tmp_path, model_path=absent
    ).input_errors() == [f"Model file not found: {absent}"]
    assert DetectParams(
        input_dir=tmp_path, output_dir=tmp_path, model_path=absent
    ).input_errors() == [f"Model file does not exist: {absent}"]
    assert CountParams(
        predictions_dir=absent, annotations_dir=absent, output_dir=tmp_path, pixel_size_um=0.65
    ).input_errors() == [
        f"Predictions directory does not exist: {absent}",
        f"Annotations directory does not exist: {absent}",
    ]
    assert CollateParams(input_csv=absent, output_dir=tmp_path).input_errors() == [
        f"Input CSV does not exist: {absent}"
    ]
    assert MaxProjectionParams(input_dir=absent, output_dir=tmp_path).input_errors() == [
        f"Input directory does not exist: {absent}"
    ]
    assert SharpenParams(input_dir=tmp_path, output_dir=absent).input_errors() == []


class TestParamsModels:
    @pytest.mark.parametrize(
        "cls,kwargs",
        [
            (AlignParams, {"input_dir": "/i", "output_dir": "/o", "alignments": []}),
            (CollateParams, {"input_csv": "/c", "output_dir": "/o"}),
        ],
    )
    def test_extra_fields_rejected(self, cls, kwargs) -> None:
        with pytest.raises(ValidationError) as excinfo:
            cls(**kwargs, structure_map={})
        assert "structure_map" in str(excinfo.value)

    def test_align_alignments_become_slice_alignments(self) -> None:
        params = AlignParams(
            input_dir="/i",
            output_dir="/o",
            alignments=[
                {
                    "section_name": "s0",
                    "ap_position": 10,
                    "x_angle": 0.0,
                    "y_angle": 0.0,
                    "anchoring_vectors": {"ox": 1.0},
                }
            ],
        )
        assert params.alignments[0].section_name == "s0"
        assert isinstance(params.alignments[0].ap_position, float)


class TestConfigRejectsUnknownKeys:
    def test_roundtrip_still_loads(self, tmp_path) -> None:
        config = BelljarConfig()
        config.save(tmp_path / "c.json")
        assert BelljarConfig.load(tmp_path / "c.json") == config


class TestPositionsAtlas:
    def test_position_keeps_its_share_of_the_way_through_the_brain(self) -> None:
        adult = PositionAtlas("allen_ccfv3_2022_10um", 1320, 1, 1319)
        young = PositionAtlas("demba_allen_seg_dev_mouse_p4_20um", 705, 69, 575)

        assert adult.plane_in(young, 1.0) == 69.0
        assert adult.plane_in(young, 660.0) == 322.0
        assert adult.plane_in(young, 1319.0) == 575.0
        assert young.plane_in(adult, 322.0) == 660.0


@pytest.fixture
def config() -> BelljarConfig:
    return BelljarConfig()


@pytest.fixture
def temp_dirs():
    """Create temporary input and output directories."""
    with tempfile.TemporaryDirectory() as input_dir, tempfile.TemporaryDirectory() as output_dir:
        yield Path(input_dir), Path(output_dir)


class TestMaxProjectionStep:
    def test_processes_2d_image(
        self, config: BelljarConfig, temp_dirs: tuple[Path, Path]
    ) -> None:
        input_dir, output_dir = temp_dirs
        # Create a simple 2D TIFF
        img = np.random.randint(0, 255, (100, 100), dtype=np.uint8)
        cv2.imwrite(str(input_dir / "test.tif"), img)

        step = MaxProjectionStep(config)
        params = MaxProjectionParams(input_dir=input_dir, output_dir=output_dir)
        result = step.run(NoProgress(), params)
        assert result.success
        assert result.metrics["files_processed"] == 1
        assert (output_dir / "test.tif").exists()


def _project(tmp_path: Path, name: str, array: np.ndarray, **kwargs) -> np.ndarray:
    src = tmp_path / name
    tiff.imwrite(src, array, **kwargs)
    return max_project_file(src)


class TestMaxProjectFile:
    def test_z_stack_projects_over_z_keeping_uint16(self, tmp_path: Path) -> None:
        stack = np.zeros((12, 512, 512), dtype=np.uint16)
        for z in range(12):
            stack[z, 10 * z, 20 * z] = 1000 + z

        projected = _project(tmp_path, "stack.tif", stack)

        assert projected.shape == (512, 512)
        assert projected.dtype == np.uint16
        for z in range(12):
            assert projected[10 * z, 20 * z] == 1000 + z
        assert projected.sum() == sum(1000 + z for z in range(12))


class TestSharpenStep:
    def test_run_writes_stem_dot_tif_for_any_extension_spelling(
        self, config: BelljarConfig, temp_dirs: tuple[Path, Path]
    ) -> None:
        input_dir, output_dir = temp_dirs
        tiff.imwrite(input_dir / "a.TIFF", np.zeros((32, 32), dtype=np.uint8))
        tiff.imwrite(input_dir / "b..tif", np.zeros((32, 32), dtype=np.uint16))

        step = SharpenStep(config)
        params = SharpenParams(input_dir=input_dir, output_dir=output_dir)
        result = step.run(NoProgress(), params)

        assert result.success
        assert sorted(p.name for p in output_dir.iterdir()) == ["a.tif", "b.tif"]
        assert tiff.imread(output_dir / "b.tif").dtype == np.uint16


class MockBbox:
    """Mock for SAHI bbox object."""
    def __init__(self, xyxy: list[float]) -> None:
        self._xyxy = xyxy

    def to_xyxy(self) -> list[float]:
        return self._xyxy


class MockScore:
    """Mock for SAHI score object."""
    def __init__(self, value: float) -> None:
        self.value = value


class MockPrediction:
    """Mock for SAHI ObjectPrediction."""
    def __init__(self, xyxy: list[float], score: float = 0.9) -> None:
        self.bbox = MockBbox(xyxy)
        self.score = MockScore(score)


class TestScreenPredictions:
    def test_area_filtering(self) -> None:
        """Objects below area threshold should be removed."""
        preds = [
            MockPrediction([0, 0, 5, 5]),     # area = 25 (below threshold)
            MockPrediction([0, 0, 20, 20]),    # area = 400 (above threshold)
            MockPrediction([0, 0, 30, 30]),    # area = 900 (above threshold)
            MockPrediction([0, 0, 25, 25]),    # area = 625 (above threshold)
        ]
        result = screen_predictions(preds, area_threshold=200)
        assert len(result) == 3


def test_detection_merges_tiles_the_same_way_whatever_the_machine_or_threshold(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    asked: dict[str, object] = {}

    def sliced(_image: object, _model: object, **settings: object) -> MagicMock:
        asked.update(settings)
        return MagicMock(object_prediction_list=[])

    monkeypatch.setattr(detector, "get_sliced_prediction", sliced)
    image = np.zeros((64, 64), dtype=np.uint8)
    image[16:48, 16:48] = 200

    result = detector.detect_neurons(image, MagicMock(), DetectionConfig(confidence_threshold=0.05))

    assert result.count == 0
    assert get_postprocess_backend() == "numpy"
    assert asked == {
        "slice_height": 640,
        "slice_width": 640,
        "overlap_height_ratio": 0.1,
        "overlap_width_ratio": 0.1,
        "postprocess_type": "GREEDYNMM",
        "postprocess_match_metric": "IOS",
        "postprocess_match_threshold": 0.5,
        "force_postprocess_type": True,
    }


SLIDE_SHAPE = (300, 400)

def _section_on_slide(slide: int, tissue: int) -> NDArray[np.uint8]:
    """A textured elliptical section in the middle of a flat, slightly noisy slide."""
    rng = np.random.default_rng(0)
    height, width = SLIDE_SHAPE
    image = np.full(SLIDE_SHAPE, float(slide)) + rng.normal(0, 2, SLIDE_SHAPE)
    section = np.zeros(SLIDE_SHAPE, np.uint8)
    cv2.ellipse(section, (width // 2, height // 2), (120, 90), 0, 0, 360, 1, -1)
    inside = section.astype(bool)
    image[inside] = tissue + rng.normal(0, 12, int(inside.sum()))
    return np.clip(image, 0, 255).astype(np.uint8)


@pytest.fixture
def brightfield_image() -> NDArray[np.uint8]:
    return _section_on_slide(slide=235, tissue=90)


def _write_ome(path: Path, pixels: NDArray[np.uint8], **channel: object) -> None:
    tiff.imwrite(path, pixels, ome=True, metadata={"axes": "YX", "Channel": channel})


class TestDecide:
    def test_pixels_alone(self, tmp_path: Path, brightfield_image: NDArray[np.uint8]) -> None:
        cv2.imwrite(str(tmp_path / "section.png"), brightfield_image)

        decision = decide(tmp_path / "section.png")

        assert decision.polarity is Polarity.BRIGHTFIELD
        assert decision.source == "pixels"
        assert decision.metadata is None
        assert decision.pixels is Polarity.BRIGHTFIELD
        assert not decision.conflict
        assert decision.note == (
            "format carries no imaging-mode tags; 100% of the image border is in the bright class"
        )

    def test_pixels_win_over_stale_metadata_and_the_conflict_is_flagged(
        self, tmp_path: Path, brightfield_image: NDArray[np.uint8]
    ) -> None:
        _write_ome(tmp_path / "section.ome.tif", brightfield_image, ContrastMethod="Fluorescence")

        decision = decide(tmp_path / "section.ome.tif")

        assert decision.polarity is Polarity.BRIGHTFIELD
        assert decision.source == "pixels"
        assert decision.metadata is Polarity.FLUORESCENCE
        assert decision.pixels is Polarity.BRIGHTFIELD
        assert decision.conflict
        assert decision.note == (
            "metadata says fluorescence (OME ContrastMethod=Fluorescence) but the image looks "
            "like brightfield (100% of the image border is in the bright class)"
        )

    @pytest.mark.parametrize("user", [Polarity.FLUORESCENCE, "fluorescence"])
    def test_user_setting_overrides_metadata_and_pixels(
        self, tmp_path: Path, brightfield_image: NDArray[np.uint8], user: Polarity | str
    ) -> None:
        _write_ome(tmp_path / "section.ome.tif", brightfield_image, ContrastMethod="Brightfield")

        decision = decide(tmp_path / "section.ome.tif", user=user)

        assert decision.polarity is Polarity.FLUORESCENCE
        assert decision.source == "user"
        assert decision.metadata is Polarity.BRIGHTFIELD
        assert decision.pixels is Polarity.BRIGHTFIELD
        assert not decision.conflict


class TestToBrightTissue:
    def test_brightfield_becomes_bright_tissue_on_a_zero_background(
        self, brightfield_image: NDArray[np.uint8]
    ) -> None:
        bright = to_bright_tissue(brightfield_image, Polarity.BRIGHTFIELD)

        height, width = SLIDE_SHAPE
        slide = bright[:20, :20]
        tissue = bright[height // 2 - 20 : height // 2 + 20, width // 2 - 20 : width // 2 + 20]
        assert bright.dtype == np.uint8
        assert np.median(bright) == 0
        assert slide.mean() < 2
        assert tissue.mean() == pytest.approx(235 - 90, abs=3)
        assert from_pixels(bright).polarity is Polarity.FLUORESCENCE


@pytest.fixture
def uint16_volume() -> tuple[np.ndarray, np.ndarray]:
    """A uint16 volume with a spherical tissue region spanning [0, 27000]."""
    shape = (60, 50, 40)
    z, y, x = np.ogrid[: shape[0], : shape[1], : shape[2]]
    distance = np.sqrt((z - 30) ** 2 + (y - 25) ** 2 + (x - 20) ** 2)
    tissue = distance < 18
    volume = np.zeros(shape, dtype=np.uint16)
    volume[tissue] = (27000 * (1 - distance[tissue] / 18)).astype(np.uint16) + 1
    return volume, tissue


def _provider_for(volume: np.ndarray) -> AtlasProvider:
    atlas = MagicMock()
    atlas.reference = volume
    atlas.annotation = np.ones(volume.shape, dtype=np.uint32)
    atlas.resolution = (10.0, 10.0, 10.0)
    provider = AtlasProvider("test_atlas", reference_name="default")
    provider._atlas = atlas
    return provider


class TestProviderReference:
    def test_reference_is_rescaled_uint8(self, uint16_volume) -> None:
        volume, tissue = uint16_volume
        provider = _provider_for(volume)

        reference = provider.reference

        assert reference.dtype == np.uint8
        assert len(np.unique(reference[tissue])) >= 50
        assert provider.reference is reference
