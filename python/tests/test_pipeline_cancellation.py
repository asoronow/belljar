"""What the steps report section by section, and what a cancelled run leaves behind.

The align step is covered with its own tests, over its synthetic slides.
"""

from __future__ import annotations

import pickle
from typing import TYPE_CHECKING, Any
from unittest.mock import MagicMock

import cv2
import numpy as np
import pytest
import tifffile as tiff

from belljar.atlas.provider import AtlasProvider
from belljar.config import BelljarConfig
from belljar.detection.detector import export_bboxes
from belljar.io.detection_files import read_detections
from belljar.pipeline import detect as detect_module
from belljar.pipeline.collate import CollateStep
from belljar.pipeline.count import CountStep
from belljar.pipeline.detect import DetectStep
from belljar.pipeline.max_projection import MaxProjectionStep
from belljar.pipeline.params import (
    CollateParams,
    CountParams,
    DetectParams,
    MaxProjectionParams,
    SharpenParams,
)
from belljar.pipeline.progress import StepCancelled
from belljar.pipeline.sharpen import SharpenStep
from belljar.types import DetectionResult
from tests.progress_recording import RecordingProgress, Report

if TYPE_CHECKING:
    from pathlib import Path

SECTIONS = ["s1", "s2", "s3"]


class CancelledFromTheStart(RecordingProgress):
    def raise_if_cancelled(self) -> None:
        raise StepCancelled


def _names(folder: Path) -> list[str]:
    return sorted(path.name for path in folder.iterdir())


def _images(folder: Path) -> Path:
    folder.mkdir()
    for index, name in enumerate(SECTIONS):
        tiff.imwrite(folder / f"{name}.ome.tif", np.full((32, 32), index, dtype=np.uint8))
    return folder


def _provider() -> AtlasProvider:
    atlas = MagicMock()
    atlas.structures = {
        5: {"name": "Top", "acronym": "TOP", "structure_id_path": [997, 5], "rgb_triplet": [0] * 3}
    }
    provider = AtlasProvider("stand_in")
    provider._atlas = atlas
    return provider


def _detections_and_labels(root: Path) -> tuple[Path, Path]:
    detections, labels = root / "detections", root / "labels"
    detections.mkdir()
    labels.mkdir()
    found = DetectionResult(
        boxes=[[2.0, 2.0, 6.0, 6.0]], scores=[0.9], image_width=40, image_height=40
    )
    for name in SECTIONS:
        (detections / f"{name}.pkl").write_bytes(pickle.dumps([found]))
        np.save(labels / f"Annotation_{name}.npy", np.full((40, 40), 5, dtype=np.uint32))
    return detections, labels


@pytest.mark.parametrize(
    "step_class,params_class,verb",
    [
        (MaxProjectionStep, MaxProjectionParams, "Processing"),
        (SharpenStep, SharpenParams, "Sharpening"),
    ],
)
class TestImageSteps:
    def test_each_section_is_reported_by_its_stem_after_asking_whether_to_go_on(
        self, tmp_path: Path, step_class: Any, params_class: Any, verb: str
    ) -> None:
        progress = RecordingProgress()

        result = step_class(BelljarConfig()).run(
            progress, params_class(input_dir=_images(tmp_path / "in"), output_dir=tmp_path / "out")
        )

        assert result.success
        assert progress.reports == [
            *(
                Report(index, 3, f"{verb} {name}.ome.tif", section=name)
                for index, name in enumerate(SECTIONS)
            ),
            Report(3, 3, "Done"),
        ]
        assert progress.polls == 3
        assert _names(tmp_path / "out") == ["s1.tif", "s2.tif", "s3.tif"]

    def test_cancelled_run_keeps_the_sections_it_finished_and_starts_no_other(
        self, tmp_path: Path, step_class: Any, params_class: Any, verb: str
    ) -> None:
        progress = RecordingProgress(cancel_at="s2")

        with pytest.raises(StepCancelled):
            step_class(BelljarConfig()).run(
                progress,
                params_class(input_dir=_images(tmp_path / "in"), output_dir=tmp_path / "out"),
            )

        assert progress.sections == ["s1", "s2"]
        assert _names(tmp_path / "out") == ["s1.tif", "s2.tif"]

    def test_section_whose_file_cannot_be_written_whole_has_none(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        step_class: Any,
        params_class: Any,
        verb: str,
    ) -> None:
        params = params_class(input_dir=_images(tmp_path / "in"), output_dir=tmp_path / "out")
        imwrite = tiff.imwrite

        def failing_half_way(file: Path, data: Any) -> None:
            imwrite(file, data)
            if file.name.startswith("s2"):
                raise OSError("no space left on device")

        monkeypatch.setattr(tiff, "imwrite", failing_half_way)

        result = step_class(BelljarConfig()).run(RecordingProgress(), params)

        assert result.success
        (warning,) = result.warnings
        assert "s2.ome.tif" in warning and "no space left" in warning
        assert _names(tmp_path / "out") == ["s1.tif", "s3.tif"]


class TestDetect:
    @pytest.fixture
    def images(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
        """Three section images with a dot in their names, and a detector that finds one cell."""
        folder = tmp_path / "in"
        folder.mkdir()
        for name in SECTIONS:
            assert cv2.imwrite(str(folder / f"{name}.10x.png"), np.zeros((40, 40), dtype=np.uint8))

        def detect(image: Any, model: Any, config: Any, channel_index: int = 0) -> DetectionResult:
            return DetectionResult(
                boxes=[[2.0, 2.0, 6.0, 6.0]],
                scores=[0.9],
                image_width=40,
                image_height=40,
                channel_index=channel_index,
            )

        monkeypatch.setattr(detect_module, "create_detection_model", lambda path, config: None)
        monkeypatch.setattr(detect_module, "detect_neurons", detect)
        return folder

    def _params(self, images: Path, tmp_path: Path) -> DetectParams:
        return DetectParams(
            input_dir=images, output_dir=tmp_path / "out", model_path=tmp_path / "model.pt"
        )

    def test_each_section_is_reported_by_its_stem_and_leaves_its_detections_and_overlays(
        self, images: Path, tmp_path: Path
    ) -> None:
        progress = RecordingProgress()

        result = DetectStep(BelljarConfig()).run(progress, self._params(images, tmp_path))

        assert result.success, result.warnings
        assert progress.sections == [*SECTIONS, None]
        assert progress.messages[0] == "Detecting in s1.10x.png"
        assert progress.polls == 3
        assert _names(tmp_path / "out") == sorted(
            f"{name}.10x{ending}"
            for name in SECTIONS
            for ending in (".json", *(f"_ch{channel}_detections.png" for channel in range(3)))
        )
        found = read_detections(tmp_path / "out" / "s1.10x.json")
        assert [channel.channel_index for channel in found] == [0, 1, 2]
        assert {(channel.image_width, channel.image_height) for channel in found} == {(40, 40)}
        overlay = cv2.imread(str(tmp_path / "out" / "s1.10x_ch0_detections.png"))
        assert overlay.shape == (40, 40, 3)

    def test_cancelled_run_keeps_the_sections_it_finished_and_starts_no_other(
        self, images: Path, tmp_path: Path
    ) -> None:
        progress = RecordingProgress(cancel_at="s1")

        with pytest.raises(StepCancelled):
            DetectStep(BelljarConfig()).run(progress, self._params(images, tmp_path))

        assert progress.sections == ["s1"]
        assert [name for name in _names(tmp_path / "out") if not name.startswith("s1")] == []
        assert "s1.10x.json" in _names(tmp_path / "out")

    def test_overlay_that_cannot_be_encoded_is_an_error_and_leaves_no_file(
        self, tmp_path: Path
    ) -> None:
        with pytest.raises((ValueError, cv2.error)):
            export_bboxes(np.zeros((8, 8, 3), dtype=np.uint8), [], tmp_path / "overlay.nonsense")

        assert _names(tmp_path) == []


class TestCount:
    def test_each_section_is_reported_and_the_results_are_written_once_all_are_counted(
        self, tmp_path: Path
    ) -> None:
        detections, labels = _detections_and_labels(tmp_path)
        progress = RecordingProgress()

        result = CountStep(BelljarConfig(), atlas_provider=_provider()).run(
            progress,
            CountParams(
                predictions_dir=detections,
                annotations_dir=labels,
                output_dir=tmp_path / "out",
                pixel_size_um=0.65,
            ),
        )

        assert result.success
        assert result.metrics == {
            "sections_counted": 3,
            "total_detections_assigned": 3,
            "detections_outside_tissue": 0,
        }
        assert progress.reports == [
            *(Report(index, 3, f"Counting {name}", name) for index, name in enumerate(SECTIONS)),
            Report(3, 3, "Writing output"),
            Report(3, 3, "Done"),
        ]
        assert _names(tmp_path / "out") == ["colocalization.csv", "count_results.csv"]

    def test_cancelled_run_writes_no_results(self, tmp_path: Path) -> None:
        detections, labels = _detections_and_labels(tmp_path)
        progress = RecordingProgress(cancel_at="s3")

        with pytest.raises(StepCancelled):
            CountStep(BelljarConfig(), atlas_provider=_provider()).run(
                progress,
                CountParams(
                    predictions_dir=detections,
                    annotations_dir=labels,
                    output_dir=tmp_path / "out",
                    pixel_size_um=0.65,
                ),
            )

        assert progress.sections == SECTIONS
        assert _names(tmp_path / "out") == []


class TestCollate:
    def _counts(self, tmp_path: Path) -> Path:
        path = tmp_path / "count_results.csv"
        path.write_text(
            "s1\nRegion Acronym,Region Name,Area (px),Channel #0\nTOP,Top,500,10\n\n",
            encoding="utf-8",
        )
        return path

    def test_cancelled_run_writes_no_results(self, tmp_path: Path) -> None:
        with pytest.raises(StepCancelled):
            CollateStep(BelljarConfig(), atlas_provider=_provider()).run(
                CancelledFromTheStart(),
                CollateParams(input_csv=self._counts(tmp_path), output_dir=tmp_path / "out"),
            )

        assert _names(tmp_path / "out") == []

    def test_results_that_cannot_be_collated_leave_no_file(self, tmp_path: Path) -> None:
        counts = self._counts(tmp_path)
        counts.write_text(counts.read_text().replace(",10\n", ",ten\n"), encoding="utf-8")

        result = CollateStep(BelljarConfig(), atlas_provider=_provider()).run(
            RecordingProgress(), CollateParams(input_csv=counts, output_dir=tmp_path / "out")
        )

        assert result.success is False
        assert _names(tmp_path / "out") == []

    def test_results_are_in_place_whole(self, tmp_path: Path) -> None:
        result = CollateStep(BelljarConfig(), atlas_provider=_provider()).run(
            RecordingProgress(),
            CollateParams(input_csv=self._counts(tmp_path), output_dir=tmp_path / "out"),
        )

        assert result.success
        assert result.metrics == {"total_count": 10, "regions_with_counts": 1}
        assert _names(tmp_path / "out") == ["collated_results.csv"]
