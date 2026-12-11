"""The steps run on plain folders, as the commands of the command line run them."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any
from unittest.mock import MagicMock

import cv2
import numpy as np
import pytest
import tifffile as tiff
import torch
from pydantic import ValidationError

from belljar.config import BelljarConfig, EstimationConfig
from belljar.detection import detector
from belljar.io.detection_files import read_detections
from belljar.io.label_files import LabelDescription, read_label_description, read_labels
from belljar.pipeline import detect as detect_module
from belljar.pipeline.folders import (
    AlignFolder,
    CollateFolder,
    CountFolder,
    DetectFolder,
    EstimateFolder,
    MaxProjectionFolder,
    SectionPairingError,
    SharpenFolder,
    align_folder,
    collate_folder,
    count_folder,
    detect_folder,
    estimate_folder,
    max_project_folder,
    pair_section_files,
    run_folder,
    sharpen_folder,
)
from belljar.pipeline.progress import NoProgress
from belljar.pipeline.shared_models import SharedModels
from belljar.types import DetectionResult, SliceAlignment, StepResult
from tests import alignment_synthetic as world
from tests import count_synthetic
from tests import registration_synthetic as synthetic
from tests.progress_recording import RecordingProgress, Report

if TYPE_CHECKING:
    from pathlib import Path


def test_inputs_that_are_not_there_are_named_one_message_each(tmp_path: Path) -> None:
    absent = tmp_path / "absent"

    assert AlignFolder(input_dir=absent, output_dir=tmp_path, alignments=[]).input_errors() == [
        f"Input directory does not exist: {absent}",
        "alignments list is empty",
    ]
    assert EstimateFolder(
        input_dir=tmp_path, output_dir=tmp_path, model_path=absent
    ).input_errors() == [f"Model file not found: {absent}"]
    assert DetectFolder(
        input_dir=tmp_path, output_dir=tmp_path, model_path=absent
    ).input_errors() == [f"Model file does not exist: {absent}"]
    assert CountFolder(
        predictions_dir=absent, annotations_dir=absent, output_dir=tmp_path, pixel_size_um=0.65
    ).input_errors() == [
        f"Predictions directory does not exist: {absent}",
        f"Annotations directory does not exist: {absent}",
    ]
    assert CollateFolder(input_csv=absent, output_dir=tmp_path).input_errors() == [
        f"Input CSV does not exist: {absent}"
    ]
    assert MaxProjectionFolder(input_dir=absent, output_dir=tmp_path).input_errors() == [
        f"Input directory does not exist: {absent}"
    ]
    assert SharpenFolder(input_dir=tmp_path, output_dir=absent).input_errors() == []


class TestParamsModels:
    @pytest.mark.parametrize(
        "cls,kwargs",
        [
            (AlignFolder, {"input_dir": "/i", "output_dir": "/o", "alignments": []}),
            (CollateFolder, {"input_csv": "/c", "output_dir": "/o"}),
        ],
    )
    def test_extra_fields_rejected(self, cls: Any, kwargs: dict[str, Any]) -> None:
        with pytest.raises(ValidationError):
            cls(**kwargs, unknown=1)

    def test_count_without_a_pixel_size_is_refused_and_a_threshold_must_fit_its_rule(
        self, tmp_path: Path
    ) -> None:
        folders = {
            "predictions_dir": tmp_path,
            "annotations_dir": tmp_path,
            "output_dir": tmp_path,
        }

        with pytest.raises(ValidationError, match="pixel_size_um"):
            CountFolder.model_validate(folders)
        with pytest.raises(ValidationError, match="centroid_in_box has no threshold"):
            CountFolder.model_validate(
                {
                    **folders,
                    "pixel_size_um": 0.65,
                    "colocalization_method": "centroid_in_box",
                    "colocalization_threshold": 2.0,
                }
            )
        counted = CountFolder.model_validate(
            {**folders, "pixel_size_um": 0.65, "colocalization_method": "iou"}
        )
        assert counted.colocalization_threshold_in_use == 0.5

    def test_request_of_no_folder_command_is_refused(self) -> None:
        params = MagicMock()

        with pytest.raises(TypeError, match="no folder command"):
            run_folder(BelljarConfig(), NoProgress(), params)


class TestMaxProjection:
    def test_each_tiff_is_written_as_one_plane_under_its_section_stem(
        self, tmp_path: Path
    ) -> None:
        stacks, out = tmp_path / "stacks", tmp_path / "out"
        stacks.mkdir()
        stack = np.zeros((3, 20, 30), dtype=np.uint16)
        stack[1, 5, 5] = 700
        tiff.imwrite(stacks / "s1.ome.tif", stack, metadata={"axes": "ZYX"})
        cv2.imwrite(str(stacks / "s2.tif"), np.full((20, 30), 9, dtype=np.uint8))
        (stacks / "notes.png").write_bytes(b"")
        progress = RecordingProgress()

        result = max_project_folder(
            progress, MaxProjectionFolder(input_dir=stacks, output_dir=out)
        )

        assert result.success and result.warnings == []
        assert result.output_path == str(out)
        assert result.metrics == {"files_processed": 2, "files_total": 2}
        assert sorted(path.name for path in out.iterdir()) == ["s1.tif", "s2.tif"]
        projected = tiff.imread(out / "s1.tif")
        assert projected.shape == (20, 30) and projected.dtype == np.uint16
        assert projected[5, 5] == 700
        assert progress.reports == [
            Report(0, 2, "Processing s1.ome.tif", "s1"),
            Report(1, 2, "Processing s2.tif", "s2"),
            Report(2, 2, "Done"),
        ]

    def test_files_that_would_be_written_to_one_name_are_refused(self, tmp_path: Path) -> None:
        stacks = tmp_path / "stacks"
        stacks.mkdir()
        for name in ("s1.tif", "s1.ome.tiff"):
            tiff.imwrite(stacks / name, np.zeros((8, 8), dtype=np.uint8))

        result = max_project_folder(
            NoProgress(), MaxProjectionFolder(input_dir=stacks, output_dir=tmp_path / "out")
        )

        assert result.success is False
        assert result.errors == [
            "Input files would overwrite each other's output:\n  s1.tif <- s1.ome.tiff, s1.tif"
        ]
        assert list((tmp_path / "out").iterdir()) == []

    def test_folder_without_a_tiff_fails(self, tmp_path: Path) -> None:
        result = max_project_folder(
            NoProgress(), MaxProjectionFolder(input_dir=tmp_path, output_dir=tmp_path / "out")
        )

        assert result.success is False
        assert result.errors == ["No TIFF files found in input directory"]


class TestSharpen:
    def test_run_writes_stem_dot_tif_for_any_extension_spelling(self, tmp_path: Path) -> None:
        images, out = tmp_path / "images", tmp_path / "out"
        images.mkdir()
        tiff.imwrite(images / "a.TIFF", np.zeros((32, 32), dtype=np.uint8))
        tiff.imwrite(images / "b..tif", np.zeros((32, 32), dtype=np.uint16))

        result = sharpen_folder(NoProgress(), SharpenFolder(input_dir=images, output_dir=out))

        assert result.success
        assert result.metrics == {"files_processed": 2, "files_total": 2}
        assert sorted(path.name for path in out.iterdir()) == ["a.tif", "b.tif"]
        assert tiff.imread(out / "b.tif").dtype == np.uint16

    def test_file_that_cannot_be_read_is_named_and_the_others_go_on(
        self, tmp_path: Path
    ) -> None:
        images, out = tmp_path / "images", tmp_path / "out"
        images.mkdir()
        tiff.imwrite(images / "good.tif", np.zeros((32, 32), dtype=np.uint8))
        (images / "broken.png").write_bytes(b"not an image")

        result = sharpen_folder(NoProgress(), SharpenFolder(input_dir=images, output_dir=out))

        assert result.success
        assert result.metrics == {"files_processed": 1, "files_total": 2}
        (warning,) = result.warnings
        assert warning.startswith("Failed to process broken.png: ")
        assert [path.name for path in out.iterdir()] == ["good.tif"]


@pytest.fixture
def estimator_weights(tmp_path: Path) -> Path:
    from belljar.estimation.predictor import SliceEstimator

    model = SliceEstimator(num_outputs=9, dropout_rate=0.2, orthogonalize=True, pretrained=False)
    path = tmp_path / "estimator.pt"
    torch.save(
        {"model_state_dict": model.state_dict(), "config": EstimationConfig().model_dump()},
        str(path),
    )
    return path


@pytest.fixture
def section_images(tmp_path: Path) -> Path:
    folder = tmp_path / "sections"
    folder.mkdir()
    rng = np.random.default_rng(42)
    for index in range(3):
        image = rng.integers(0, 256, (256, 256), dtype=np.uint8)
        cv2.imwrite(str(folder / f"section_{index:03d}.png"), image)
    return folder


class TestEstimate:
    def test_run_writes_a_table_of_estimates_that_the_align_command_takes(
        self, section_images: Path, estimator_weights: Path, tmp_path: Path
    ) -> None:
        out = tmp_path / "estimates"
        models = SharedModels()

        result = estimate_folder(
            BelljarConfig(home_dir=tmp_path / "home"),
            NoProgress(),
            EstimateFolder(
                input_dir=section_images,
                output_dir=out,
                model_path=estimator_weights,
                hemisphere="L",
            ),
            models,
        )

        assert result.success and result.warnings == []
        assert result.output_path == str(out / "estimates.json")
        assert result.metrics == {
            "sections_estimated": 3,
            "sections_total": 3,
            "sections_failed": 0,
        }
        assert [path.name for path in out.iterdir()] == ["estimates.json"]
        data = json.loads((out / "estimates.json").read_text())
        assert list(data) == ["alignments", "positions_atlas", "metadata"]
        assert data["positions_atlas"] == {
            "name": "allen_ccfv3_2022_10um",
            "planes": 1320,
            "first_plane": 1,
            "last_plane": 1319,
        }
        assert sorted(alignment["section_name"] for alignment in data["alignments"]) == [
            f"section_{index:03d}" for index in range(3)
        ]
        assert {alignment["hemisphere"] for alignment in data["alignments"]} == {"L"}
        assert data["metadata"]["total_sections"] == 3
        assert data["metadata"]["model_path"] == str(estimator_weights)
        assert data["metadata"]["uncertainty"] is False
        taken = AlignFolder.model_validate(
            {
                "input_dir": section_images,
                "output_dir": tmp_path / "aligned",
                "alignments": data["alignments"],
                "positions_atlas": data["positions_atlas"],
            }
        )
        assert all(isinstance(alignment, SliceAlignment) for alignment in taken.alignments)
        assert models.estimator.held

    def test_run_without_the_weights_fails_and_holds_no_model(self, tmp_path: Path) -> None:
        models = SharedModels()

        result = estimate_folder(
            BelljarConfig(home_dir=tmp_path / "home"),
            NoProgress(),
            EstimateFolder(input_dir=tmp_path, output_dir=tmp_path / "out"),
            models,
        )

        assert result.success is False
        assert len(result.errors) == 1
        assert not models.estimator.held
        assert not (tmp_path / "out" / "estimates.json").exists()

    def test_folder_without_images_fails_and_lets_the_estimator_go(
        self, estimator_weights: Path, tmp_path: Path
    ) -> None:
        (tmp_path / "empty").mkdir()
        models = SharedModels()

        result = estimate_folder(
            BelljarConfig(home_dir=tmp_path / "home"),
            NoProgress(),
            EstimateFolder(
                input_dir=tmp_path / "empty",
                output_dir=tmp_path / "out",
                model_path=estimator_weights,
            ),
            models,
        )

        assert result.errors == ["No image files found in input directory"]
        assert not models.estimator.held


def _align_params(sections: Path, out: Path, names: list[str], **more: Any) -> AlignFolder:
    return AlignFolder.model_validate(
        {
            "input_dir": sections,
            "output_dir": out,
            "alignments": world.rows(names),
            "positions_atlas": world.POSITIONS_ATLAS,
            **more,
        }
    )


class TestAlign:
    @pytest.fixture
    def stand_ins(self, monkeypatch: pytest.MonkeyPatch) -> world.StandInModels:
        world.register_stand_in_weights(monkeypatch)
        return world.stand_in_loaders(monkeypatch)

    @pytest.fixture
    def sections(self, tmp_path: Path) -> Path:
        return world.write_slides(tmp_path / "sections", ["intact"])

    def test_section_with_an_image_gets_its_labels_and_report_and_the_others_no_file(
        self, stand_ins: world.StandInModels, sections: Path, tmp_path: Path
    ) -> None:
        home, out = tmp_path / "home", tmp_path / "aligned"
        world.place_weights(home)
        out.mkdir()
        left_by_an_earlier_run = [out / "Annotation_absent.tif", out / "Composite_intact.png"]
        for path in left_by_an_earlier_run:
            path.write_bytes(b"earlier")
        progress = RecordingProgress()

        result = align_folder(
            world.config(home),
            progress,
            _align_params(sections, out, ["intact", "absent"], pixel_size_um=0.65),
            world.atlas(),
        )

        assert result.success and result.errors == []
        assert result.output_path == str(out)
        assert result.warnings == ["No image file found for absent"]
        assert sorted(path.name for path in out.iterdir()) == [
            "Annotation_intact.tif",
            "Atlas_intact.png",
            "Composite_intact.png",
            "Label_intact.png",
            "Report_intact.json",
        ]
        assert (out / "Composite_intact.png").read_bytes() != b"earlier"
        metrics = result.metrics
        assert (metrics["sections_processed"], metrics["sections_total"]) == (1, 2)
        assert (metrics["method"], metrics["fallback_reason"]) == ("dense", None)
        (row,) = metrics["per_section"]
        assert row["section"] == "intact" and row["outline_dice"] > 0.95
        json.dumps(metrics, allow_nan=False)
        report = json.loads((out / "Report_intact.json").read_text(encoding="utf-8"))
        assert report["section"] == "intact"
        assert report["polarity"]["source"] == "pixels"
        shape = synthetic.synthetic_slide(torn=False).tissue.shape
        labels = read_labels(out / "Annotation_intact.tif")
        assert labels.shape == shape and (labels == synthetic.STRIATUM).sum() > 1000
        assert read_label_description(out / "Annotation_intact.tif") == LabelDescription(
            atlas_name="array_atlas",
            atlas_version=None,
            source_width=shape[1],
            source_height=shape[0],
            hemisphere=world.SLICE["hemisphere"],
            pixel_size_um=0.65,
            schema=2,
        )
        assert progress.reports == [
            Report(0, 2, "Registering intact", "intact"),
            Report(1, 2, "Registering absent", "absent"),
            Report(2, 2, "Done"),
        ]

    def test_run_without_the_weights_fails_and_says_which_model_is_not_ready(
        self, stand_ins: world.StandInModels, sections: Path, tmp_path: Path
    ) -> None:
        result = align_folder(
            world.config(tmp_path / "home"),
            NoProgress(),
            _align_params(sections, tmp_path / "aligned", ["intact"]),
            world.atlas(),
        )

        assert result.success is False
        assert result.reason == "weights_missing"
        assert result.errors == [
            "The model Test weights sam_stand_in.pth is not ready on this machine."
        ]
        assert stand_ins.sam_paths == []
        assert list((tmp_path / "aligned").iterdir()) == []

    def test_folder_without_images_fails_before_anything_is_loaded(
        self, stand_ins: world.StandInModels, tmp_path: Path
    ) -> None:
        (tmp_path / "empty").mkdir()

        result = align_folder(
            world.config(tmp_path / "home"),
            NoProgress(),
            _align_params(tmp_path / "empty", tmp_path / "aligned", ["intact"]),
            world.atlas(),
        )

        assert result.errors == ["No image files found in input directory"]
        assert stand_ins.sam_paths == [] and stand_ins.dinov2_paths == []

    def test_run_that_aligns_no_section_fails_with_its_failures_and_lets_the_models_go(
        self, stand_ins: world.StandInModels, sections: Path, tmp_path: Path
    ) -> None:
        home = tmp_path / "home"
        world.place_weights(home)
        models = SharedModels()
        names = [f"absent_{index}" for index in range(7)]

        result = align_folder(
            world.config(home),
            NoProgress(),
            _align_params(sections, tmp_path / "aligned", names),
            world.atlas(),
            models,
        )

        assert result.success is False
        assert result.errors == [
            *(f"No image file found for absent_{index}" for index in range(5)),
            "and 2 more sections failed; the warnings name every one",
        ]
        assert len(result.warnings) == 7
        assert (models.segmentation.held, models.features.held) == (False, False)


class TestDetect:
    @pytest.fixture
    def found(self, monkeypatch: pytest.MonkeyPatch) -> list[int]:
        """The detection model stood in for: two cells in every channel but the second."""
        channels: list[int] = []

        def detect_neurons(
            image: np.ndarray, model: Any, config: Any, channel_index: int = 0
        ) -> DetectionResult:
            channels.append(channel_index)
            boxes = [] if channel_index == 1 else [[2.0, 2.0, 8.0, 8.0], [10.0, 4.0, 16.0, 10.0]]
            return DetectionResult(
                boxes=boxes,
                scores=[0.9] * len(boxes),
                image_width=image.shape[1],
                image_height=image.shape[0],
                channel_index=channel_index,
            )

        monkeypatch.setattr(detect_module, "create_detection_model", lambda path, config: object())
        monkeypatch.setattr(detector, "detect_neurons", detect_neurons)
        return channels

    @pytest.fixture
    def images(self, tmp_path: Path) -> Path:
        folder = tmp_path / "images"
        folder.mkdir()
        tiff.imwrite(folder / "s1.tif", np.full((2, 24, 32), 40, dtype=np.uint16))
        tiff.imwrite(folder / "s2.tif", np.full((24, 32), 40, dtype=np.uint8))
        return folder

    @staticmethod
    def _params(images: Path, tmp_path: Path, **more: Any) -> DetectFolder:
        weights = tmp_path / "cells.pt"
        weights.write_bytes(b"weights")
        return DetectFolder(
            input_dir=images, output_dir=tmp_path / "detections", model_path=weights, **more
        )

    def test_each_image_gets_a_file_of_its_cells_and_a_picture_of_each_channel(
        self, found: list[int], images: Path, tmp_path: Path
    ) -> None:
        models = SharedModels()
        settings = BelljarConfig(home_dir=tmp_path / "home")

        result = detect_folder(settings, NoProgress(), self._params(images, tmp_path), models)

        assert result.success and result.warnings == []
        assert result.output_path == str(tmp_path / "detections")
        assert result.metrics == {"files_processed": 2, "files_total": 2, "total_detections": 4}
        assert found == [0, 1, 0]
        assert sorted(path.name for path in (tmp_path / "detections").iterdir()) == [
            "BBoxes_s1_0.png",
            "BBoxes_s1_1.png",
            "BBoxes_s2.png",
            "s1.json",
            "s2.json",
        ]
        first, second = read_detections(tmp_path / "detections" / "s1.json")
        assert (first.count, second.count) == (2, 0)
        assert (first.image_width, first.image_height) == (32, 24)
        assert models.detector.held

    def test_no_picture_is_written_when_none_is_asked_for(
        self, found: list[int], images: Path, tmp_path: Path
    ) -> None:
        result = detect_folder(
            BelljarConfig(home_dir=tmp_path / "home"),
            NoProgress(),
            self._params(images, tmp_path, save_visualizations=False),
        )

        assert result.success
        assert sorted(path.name for path in (tmp_path / "detections").iterdir()) == [
            "s1.json",
            "s2.json",
        ]

    def test_options_given_take_the_place_of_the_application_settings(
        self,
        found: list[int],
        images: Path,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        made: list[Any] = []
        monkeypatch.setattr(
            detect_module, "create_detection_model", lambda path, config: made.append(config)
        )
        params = self._params(
            images, tmp_path, confidence=0.3, min_area=50.0, save_visualizations=False
        )

        detect_folder(BelljarConfig(home_dir=tmp_path / "home"), NoProgress(), params)

        settings = made[0]
        assert (settings.confidence_threshold, settings.area_threshold) == (0.3, 50.0)
        assert (settings.tile_size, settings.eccentricity_threshold) == (640, 0.95)

    def test_folder_without_images_fails_and_lets_the_model_go(
        self, found: list[int], tmp_path: Path
    ) -> None:
        (tmp_path / "empty").mkdir()
        models = SharedModels()

        result = detect_folder(
            BelljarConfig(home_dir=tmp_path / "home"),
            NoProgress(),
            self._params(tmp_path / "empty", tmp_path),
            models,
        )

        assert result.errors == ["No supported image files found in input directory"]
        assert not models.detector.held


def _count(root: Path, progress: Any = None, **params: Any) -> StepResult:
    return count_folder(
        BelljarConfig(home_dir=root / "home"),
        progress or NoProgress(),
        CountFolder.model_validate(
            {
                "predictions_dir": root / "detections",
                "annotations_dir": root / "aligned",
                "output_dir": root / "out",
                "pixel_size_um": count_synthetic.PIXEL_SIZE_UM,
                **params,
            }
        ),
        count_synthetic.atlas(),
    )


class TestCount:
    def test_sections_are_counted_into_two_tables_in_the_output_directory(
        self, tmp_path: Path
    ) -> None:
        for name in ("s2", "s1"):
            count_synthetic.write_section(tmp_path, name)
        progress = RecordingProgress()

        result = _count(tmp_path, progress)

        assert result.success and result.warnings == []
        assert result.output_path == str(tmp_path / "out" / "count_results.csv")
        assert result.metrics == {
            "sections_counted": 2,
            "total_detections_assigned": 24,
            "detections_outside_tissue": 6,
        }
        assert sorted(path.name for path in (tmp_path / "out").iterdir()) == [
            "colocalization.csv",
            "count_results.csv",
        ]
        rows = count_synthetic.read_table(tmp_path / "out" / "count_results.csv")
        assert sorted({row["section"] for row in rows}) == ["s1", "s2"]
        assert progress.reports == [
            Report(0, 2, "Counting s1", "s1"),
            Report(1, 2, "Counting s2", "s2"),
            Report(2, 2, "Writing output"),
            Report(2, 2, "Done"),
        ]

    def test_section_that_cannot_be_counted_is_named_and_the_others_are_counted(
        self, tmp_path: Path
    ) -> None:
        count_synthetic.write_section(tmp_path, "s1")
        count_synthetic.write_section(tmp_path, "s2")
        (tmp_path / "detections" / "s2.json").write_text("{}", encoding="utf-8")

        result = _count(tmp_path)

        assert result.success
        (warning,) = result.warnings
        assert warning.startswith("Failed to count s2: ")
        assert result.metrics["sections_counted"] == 1

    def test_run_that_counts_no_section_fails_with_the_reason_of_each(
        self, tmp_path: Path
    ) -> None:
        count_synthetic.write_section(tmp_path, "s1")
        (tmp_path / "detections" / "s1.json").write_text("{}", encoding="utf-8")

        result = _count(tmp_path)

        assert result.success is False
        (error,) = result.errors
        assert error.startswith("No section could be counted. s1: ")
        assert list((tmp_path / "out").iterdir()) == []

    def test_file_without_a_partner_fails_the_run(self, tmp_path: Path) -> None:
        count_synthetic.write_section(tmp_path, "s1")
        count_synthetic.write_detections(
            tmp_path / "detections", "orphan", count_synthetic.detections()
        )

        result = _count(tmp_path)

        assert result.success is False
        assert result.errors == [
            "Could not pair every section file:\n  prediction files with no annotation: orphan"
        ]


def _touch(directory: Path, names: list[str]) -> Path:
    directory.mkdir()
    for name in names:
        (directory / name).write_bytes(b"")
    return directory


class TestPairing:
    def test_pairs_are_returned_in_stem_order(self, tmp_path: Path) -> None:
        stems = ["s05", "s01", "s03", "s02", "s04"]
        predictions = _touch(tmp_path / "pred", [f"{stem}.json" for stem in stems])
        annotations = _touch(tmp_path / "ann", [f"Annotation_{stem}.npy" for stem in stems])

        pairs = pair_section_files(predictions, annotations)

        assert [stem for stem, _, _ in pairs] == ["s01", "s02", "s03", "s04", "s05"]
        assert [path.name for _, path, _ in pairs] == [f"s0{i}.json" for i in range(1, 6)]
        assert [path.name for _, _, path in pairs] == [
            f"Annotation_s0{i}.npy" for i in range(1, 6)
        ]

    def test_orphan_is_refused_and_files_are_never_paired_by_position(
        self, tmp_path: Path
    ) -> None:
        stems = ["s01", "s02", "s03", "s04", "s05"]
        predictions = _touch(tmp_path / "pred", [f"{stem}.json" for stem in [*stems, "orphan"]])
        annotations = _touch(tmp_path / "ann", [f"{stem}.npy" for stem in stems])

        with pytest.raises(SectionPairingError) as refused:
            pair_section_files(predictions, annotations)

        assert "orphan" in str(refused.value)
        assert "s01" not in str(refused.value)

    def test_label_file_of_this_version_is_read_before_those_of_earlier_ones(
        self, tmp_path: Path
    ) -> None:
        predictions = _touch(tmp_path / "pred", ["s1.json"])
        annotations = _touch(
            tmp_path / "ann", ["Annotation_s1.pkl", "Annotation_s1.npy", "Annotation_s1.tif"]
        )

        ((_, _, annotation),) = pair_section_files(predictions, annotations)

        assert annotation.name == "Annotation_s1.tif"


class TestCollate:
    @pytest.fixture
    def counted(self, tmp_path: Path) -> Path:
        for name in ("s1", "s2"):
            count_synthetic.write_section(tmp_path, name)
        assert _count(tmp_path).success
        return tmp_path / "out" / "count_results.csv"

    @staticmethod
    def _collate(tmp_path: Path, inputs: list[Path], progress: Any = None) -> StepResult:
        return collate_folder(
            BelljarConfig(home_dir=tmp_path / "home"),
            progress or NoProgress(),
            CollateFolder(input_csv=inputs, output_dir=tmp_path / "results"),
            count_synthetic.atlas(),
        )

    def test_count_file_is_added_up_over_its_sections(self, counted: Path, tmp_path: Path) -> None:
        progress = RecordingProgress()

        result = self._collate(tmp_path, [counted], progress)

        assert result.success and result.warnings == []
        assert result.output_path == str(tmp_path / "results" / "collated_results.csv")
        assert result.metrics == {"total_count": 24, "regions_with_counts": 3}
        rows = count_synthetic.read_table(tmp_path / "results" / "collated_results.csv")
        assert {row["sections"] for row in rows} == {"2"}
        assert {row["acronym"]: row["count"] for row in rows if row["channel"] == "0"} == {
            "root": "20",
            "A": "12",
            "B": "8",
            "outside": "4",
        }
        assert progress.plain == [(0, 2, "Collating results"), (2, 2, "Done")]

    @pytest.mark.parametrize("text", ["", "Region Acronym,Region Name,Total Count\nA,Area A,3\n"])
    def test_file_that_is_no_count_file_fails_the_run_and_leaves_no_table(
        self, tmp_path: Path, text: str
    ) -> None:
        path = tmp_path / "other.csv"
        path.write_text(text, encoding="utf-8")

        result = self._collate(tmp_path, [path])

        assert result.success is False
        assert result.errors[0].startswith("other.csv is not a count file")
        assert list((tmp_path / "results").iterdir()) == []

    def test_file_given_twice_fails_the_run(self, counted: Path, tmp_path: Path) -> None:
        result = self._collate(tmp_path, [counted, counted])

        assert result.success is False
        assert result.errors == [f"A count file is given twice: {counted.resolve()}"]
