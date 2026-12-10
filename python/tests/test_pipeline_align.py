"""The align step over a directory of synthetic slides, with stand-ins for the loaded models."""

from __future__ import annotations

import json
import logging
import pickle
from typing import TYPE_CHECKING, Any

import cv2
import numpy as np
import pytest

from belljar.evaluation.measures import LAYER4_SHIFTS_PERCENT, SectionMeasures
from belljar.io.label_files import LabelDescription, read_label_description, read_labels
from belljar.pipeline import section_alignment
from belljar.pipeline.align import AlignStep
from belljar.pipeline.count import CountStep
from belljar.pipeline.params import AlignParams, CountParams
from belljar.pipeline.progress import NoProgress
from belljar.pipeline.section_alignment import (
    MIN_OUTLINE_DICE,
    position_wants_checking,
    section_summary,
)
from belljar.pipeline.shared_models import SharedModels
from belljar.registration.classical import register_to_atlas
from belljar.types import DetectionResult
from tests import alignment_synthetic as world
from tests import registration_synthetic as synthetic
from tests.alignment_synthetic import (
    ALIGNED,
    NAMES,
    Run,
)

if TYPE_CHECKING:
    from pathlib import Path


FALLBACK = "The dense registration could not run and the classical registration ran in its place"


def _report(output_dir: Path, name: str) -> dict[str, Any]:
    return json.loads((output_dir / f"Report_{name}.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def run(synthetic_align_run: Run) -> Run:
    return synthetic_align_run


@pytest.fixture
def stand_ins(monkeypatch: pytest.MonkeyPatch) -> world.StandInModels:
    """The stand-in weights registered and the stand-in models loaded from them."""
    world.register_stand_in_weights(monkeypatch)
    return world.stand_in_loaders(monkeypatch)


@pytest.fixture
def sections(tmp_path: Path) -> Path:
    return world.write_slides(tmp_path / "sections", ["intact", "brightfield"])


class TestRun:
    def test_every_section_with_an_image_and_a_section_on_it_is_aligned(self, run: Run) -> None:
        result = run.result

        assert result.success and result.errors == []
        assert result.output_path == str(run.output_dir)
        assert result.metrics["sections_processed"] == len(ALIGNED)
        assert result.metrics["sections_total"] == len(NAMES)
        assert result.metrics["method"] == "dense"
        assert result.metrics["fallback_reason"] is None

    def test_each_aligned_section_has_its_six_files_and_the_others_none(self, run: Run) -> None:
        assert sorted(path.name for path in run.output_dir.iterdir()) == sorted(
            f"{kind}_{name}.{extension}"
            for name in ALIGNED
            for kind, extension in [
                ("Annotation", "tif"),
                ("Atlas", "png"),
                ("Label", "png"),
                ("Composite", "png"),
                ("Masks", "npz"),
                ("Report", "json"),
            ]
        )

    def test_files_of_a_section_are_on_the_grid_of_its_image(self, run: Run) -> None:
        shape = synthetic.synthetic_slide(torn=False).tissue.shape
        for name in ALIGNED:
            labels = read_labels(run.output_dir / f"Annotation_{name}.tif")
            assert labels.dtype == np.uint32 and labels.shape == shape
            assert set(np.unique(labels)) <= {0, *synthetic.STRUCTURES}
            assert (labels == synthetic.STRIATUM).sum() > 1000
            atlas_on_section = cv2.imread(
                str(run.output_dir / f"Atlas_{name}.png"), cv2.IMREAD_UNCHANGED
            )
            assert atlas_on_section.shape == shape and atlas_on_section.dtype == np.uint8
            for kind in ("Label", "Composite"):
                image = cv2.imread(str(run.output_dir / f"{kind}_{name}.png"))
                assert image.shape == (*shape, 3)
            with np.load(run.output_dir / f"Masks_{name}.npz") as masks:
                assert masks["tissue"].shape == shape
                assert ("cut" in masks.files) == (name == "torn")

    def test_metrics_carry_a_row_per_aligned_section(self, run: Run) -> None:
        rows = run.result.metrics["per_section"]

        assert [row["section"] for row in rows] == ALIGNED
        for row in rows:
            assert list(row) == [
                "section",
                "method",
                "candidate",
                "check_folding",
                "check_position",
                "outline_dice",
                "seconds",
            ]
            assert row == section_summary(_report(run.output_dir, row["section"]))
            assert row["method"] == "dense"
            assert row["check_folding"] is False and row["check_position"] is False
            assert row["outline_dice"] > 0.95
            assert 0 < row["seconds"] < 60
        by_name = {row["section"]: row for row in rows}
        assert by_name["intact"]["candidate"] == "first"
        assert by_name["torn"]["candidate"] in ("cut", "cut_refit")
        json.dumps(run.result.metrics, allow_nan=False)

    def test_reports_are_strict_json_of_the_documented_layout(self, run: Run) -> None:
        def refuse(constant: str) -> None:
            raise AssertionError(f"a report holds {constant}")

        for name in ALIGNED:
            text = (run.output_dir / f"Report_{name}.json").read_text(encoding="utf-8")
            report = json.loads(text, parse_constant=refuse)
            assert list(report) == [
                "schema",
                "section",
                "belljar_version",
                "seconds",
                "method",
                "slice",
                "polarity",
                "alignment",
                "classical",
                "measures",
                "measures_mask",
                "check_folding",
                "check_position",
                "atlas",
                "weights",
                "torch_threads",
            ]
            assert report["section"] == name
            assert report["method"] == {"name": "dense", "fallback_reason": None}
            assert report["slice"] == {
                "ap_position": 4.0,
                "x_angle": 0.0,
                "y_angle": 0.0,
                "z_angle": 0.0,
                "tilt_model": "rotation",
                "hemisphere": "L",
                "region": "A",
                "positions_atlas": world.POSITIONS_ATLAS,
                "converted_from": None,
            }
            assert report["alignment"]["refined"] is True
            assert report["classical"] is None

    def test_section_that_cannot_be_aligned_is_reported_and_the_others_go_on(
        self, run: Run
    ) -> None:
        failed, absent = run.result.warnings

        assert failed.startswith("Failed to register blank: none of the 49 candidate masks")
        assert absent == "No image file found for absent"
        assert NAMES.index("blank") < NAMES.index("torn") < NAMES.index("brightfield")

    def test_brightfield_image_is_aligned_as_the_same_section_with_bright_tissue(
        self, run: Run
    ) -> None:
        polarity = _report(run.output_dir, "brightfield")["polarity"]

        assert polarity["polarity"] == "brightfield" and polarity["source"] == "pixels"
        assert _report(run.output_dir, "intact")["polarity"]["polarity"] == "fluorescence"
        np.testing.assert_array_equal(
            read_labels(run.output_dir / "Annotation_brightfield.tif"),
            read_labels(run.output_dir / "Annotation_intact.tif"),
        )

    def test_count_step_reads_the_labels(self, run: Run, tmp_path: Path) -> None:
        tissue = synthetic.synthetic_slide(torn=False).tissue
        height, width = tissue.shape
        # One cell in each section, where the striatum of the intact one is at its widest.
        striatum = read_labels(run.output_dir / "Annotation_intact.tif") == synthetic.STRIATUM
        depth = cv2.distanceTransform(striatum.astype(np.uint8), cv2.DIST_L2, 5)
        y, x = (float(index) for index in np.unravel_index(depth.argmax(), depth.shape))
        detections = tmp_path / "detections"
        detections.mkdir()
        for name in ALIGNED:
            detection = DetectionResult(
                boxes=[[x - 2, y - 2, x + 2, y + 2]],
                scores=[0.9],
                image_width=width,
                image_height=height,
            )
            with open(detections / f"Predictions_{name}.pkl", "wb") as file:
                pickle.dump([detection], file)

        result = CountStep(world.config(run.home), atlas_provider=world.atlas()).run(
            NoProgress(),
            CountParams(
                predictions_dir=detections,
                annotations_dir=run.output_dir,
                output_dir=tmp_path / "counts",
                pixel_size_um=0.65,
            ),
        )

        assert result.success, result.errors
        assert result.warnings == []
        assert result.metrics["sections_counted"] == len(ALIGNED)
        assert result.metrics["total_detections_assigned"] == len(ALIGNED)
        counts = (tmp_path / "counts" / "count_results.csv").read_text()
        assert "STR,Striatum" in counts


class TestSettings:
    def test_positions_of_another_atlas_are_converted_and_their_sections_named(
        self, stand_ins: world.StandInModels, sections: Path, tmp_path: Path
    ) -> None:
        home = tmp_path / "home"
        world.place_weights(home)
        stated = {"name": "another_atlas", "planes": 600, "first_plane": 100, "last_plane": 500}
        params = AlignParams.model_validate(
            {
                "input_dir": sections,
                "output_dir": tmp_path / "aligned",
                "positions_atlas": stated,
                "alignments": world.rows(["intact"], ap_position=200.0),
            }
        )

        result = AlignStep(world.config(home), atlas_provider=world.atlas()).run(
            NoProgress(), params
        )

        assert result.success, result.warnings
        assert result.warnings == [
            "Check intact: its position, plane 2, was converted from plane 200 of the 600 of "
            "another_atlas"
        ]
        (row,) = result.metrics["per_section"]
        assert row["check_position"] is True
        cut_by = _report(tmp_path / "aligned", "intact")["slice"]
        assert cut_by["ap_position"] == 1.75
        assert cut_by["converted_from"] == {
            "atlas": "another_atlas",
            "planes": 600,
            "first_plane": 100,
            "last_plane": 500,
            "ap_position": 200.0,
        }

    def test_label_file_states_the_pixel_size_of_the_params_and_the_atlas_of_the_run(
        self, stand_ins: world.StandInModels, sections: Path, tmp_path: Path
    ) -> None:
        home = tmp_path / "home"
        world.place_weights(home)
        (tmp_path / "aligned").mkdir()
        np.save(tmp_path / "aligned" / "Annotation_intact.npy", np.zeros((2, 2), np.uint32))

        result = AlignStep(world.config(home), atlas_provider=world.atlas()).run(
            NoProgress(),
            world.params(sections, tmp_path / "aligned", ["intact"], pixel_size_um=0.65),
        )

        assert result.success
        described = read_label_description(tmp_path / "aligned" / "Annotation_intact.tif")
        height, width = synthetic.synthetic_slide(torn=False).tissue.shape
        assert described == LabelDescription(
            atlas_name="array_atlas",
            atlas_version=None,
            source_width=width,
            source_height=height,
            hemisphere=world.SLICE["hemisphere"],
            pixel_size_um=0.65,
            schema=2,
        )
        assert not (tmp_path / "aligned" / "Annotation_intact.npy").exists()


class TestWeights:
    def test_without_the_weights_every_section_goes_through_the_classical_registration(
        self,
        stand_ins: world.StandInModels,
        sections: Path,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        registered: list[tuple[int, ...]] = []

        def recording(tissue: Any, *arguments: Any) -> Any:
            registered.append(tissue.shape)
            return register_to_atlas(tissue, *arguments)

        def refuse(*_: Any, **__: Any) -> None:
            raise AssertionError("the dense registration must not run without its weights")

        monkeypatch.setattr(section_alignment, "register_to_atlas", recording)
        monkeypatch.setattr(section_alignment, "align_section", refuse)
        names = ["intact", "brightfield"]

        with caplog.at_level(logging.WARNING, logger="belljar.pipeline.align"):
            result = AlignStep(world.config(tmp_path / "home"), atlas_provider=world.atlas()).run(
                NoProgress(), world.params(sections, tmp_path / "aligned", names)
            )

        assert result.success, result.warnings
        assert len(registered) == len(names)
        assert stand_ins.sam_paths == [] and stand_ins.dinov2_paths == []
        reason = result.metrics["fallback_reason"]
        assert result.metrics["method"] == "classical"
        assert f"{world.SAM_FILE} is not in {tmp_path / 'home' / 'models'}" in reason
        assert "no download was asked for" in reason
        fallbacks = [warning for warning in result.warnings if warning.startswith(FALLBACK)]
        assert fallbacks == [f"{FALLBACK}: {reason}"]
        logged = [
            record
            for record in caplog.records
            if "the classical registration runs in its place" in record.getMessage()
        ]
        assert len(logged) == 1 and logged[0].levelno == logging.WARNING
        for name in names:
            report = _report(tmp_path / "aligned", name)
            assert report["method"] == {"name": "classical", "fallback_reason": reason}
            assert report["alignment"] is None and report["weights"] == []
            assert set(report["classical"]) == {
                "mutual_information",
                "normalized_cross_correlation",
            }
            assert report["check_folding"] is None
        assert [row["method"] for row in result.metrics["per_section"]] == ["classical"] * 2
        assert sorted(path.name for path in (tmp_path / "aligned").iterdir()) == sorted(
            f"{kind}_{name}.{extension}"
            for name in names
            for kind, extension in [
                ("Annotation", "tif"),
                ("Atlas", "png"),
                ("Label", "png"),
                ("Composite", "png"),
                ("Report", "json"),
            ]
        )


class TestInputs:
    def test_directory_without_images_fails_before_anything_is_loaded(
        self, stand_ins: world.StandInModels, tmp_path: Path
    ) -> None:
        (tmp_path / "empty").mkdir()

        result = AlignStep(world.config(tmp_path / "home"), atlas_provider=world.atlas()).run(
            NoProgress(), world.params(tmp_path / "empty", tmp_path / "aligned", ["intact"])
        )

        assert result.success is False
        assert result.errors == ["No image files found in input directory"]
        assert stand_ins.sam_paths == []


class TestSharedModels:
    def test_two_runs_with_one_holder_load_each_model_once(
        self, stand_ins: world.StandInModels, sections: Path, tmp_path: Path
    ) -> None:
        home = tmp_path / "home"
        world.place_weights(home)
        models = SharedModels()

        for _ in range(2):
            step = AlignStep(world.config(home), atlas_provider=world.atlas(), models=models)
            result = step.run(
                NoProgress(), world.params(sections, tmp_path / "aligned", ["intact"])
            )
            assert result.success, result.warnings

        assert (len(stand_ins.sam_paths), len(stand_ins.dinov2_paths)) == (1, 1)
        assert (models.segmentation.held, models.features.held) == (True, True)
        models.release()
        assert (models.segmentation.held, models.features.held) == (False, False)


OFFSET_LIMITS = (min(LAYER4_SHIFTS_PERCENT), max(LAYER4_SHIFTS_PERCENT))


def _measures(**changes: Any) -> SectionMeasures:
    values: dict[str, Any] = {
        "outline": 0.97,
        "coverage": 0.98,
        "step": 1.0,
        "l4_band": 0.4,
        "l4_offset": -3.0,
        "granule": 3.5,
        "l23_l1": 1.0,
        "variance_explained": 0.4,
        "edge_alignment": 1.2,
        **changes,
    }
    return SectionMeasures(**values)


class TestPositionCheck:
    @pytest.mark.parametrize("offset", OFFSET_LIMITS)
    def test_layer_4_offset_at_either_end_of_its_search_range_asks_for_a_check(
        self, offset: float
    ) -> None:
        assert position_wants_checking(_measures(l4_offset=offset)) is True

    @pytest.mark.parametrize("offset", [OFFSET_LIMITS[0] + 1, 0.0, OFFSET_LIMITS[1] - 1, None])
    def test_layer_4_offset_inside_its_search_range_or_unknown_asks_for_none(
        self, offset: float | None
    ) -> None:
        assert position_wants_checking(_measures(l4_offset=offset)) is False

    def test_outline_dice_under_the_limit_asks_for_a_check(self) -> None:
        assert MIN_OUTLINE_DICE == 0.9
        assert position_wants_checking(_measures(outline=0.8999)) is True
        assert position_wants_checking(_measures(outline=0.9)) is False
