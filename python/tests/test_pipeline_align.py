"""The align step over a project of synthetic slides, with stand-ins for the loaded models."""

from __future__ import annotations

import json
import shutil
from typing import TYPE_CHECKING, Any

import cv2
import numpy as np
import pytest

from belljar.io.detection_files import encode_detections
from belljar.io.label_files import LabelDescription, read_label_description, read_labels
from belljar.io.project import Project
from belljar.pipeline.align import AlignStep
from belljar.pipeline.section_alignment import (
    MIN_OUTLINE_DICE,
    position_wants_checking,
    section_summary,
)
from belljar.pipeline.shared_models import SharedModels
from belljar.registration.measures import LAYER4_SHIFTS_PERCENT, SectionMeasures
from belljar.server import BelljarServer
from belljar.types import DetectionResult
from tests import alignment_synthetic as world
from tests import count_synthetic
from tests import registration_synthetic as synthetic
from tests.alignment_synthetic import (
    ALIGNED,
    NAMES,
    Run,
)
from tests.server_client import Client

if TYPE_CHECKING:
    from pathlib import Path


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


class TestRun:
    def test_every_section_with_an_image_and_a_section_on_it_is_aligned(self, run: Run) -> None:
        result = run.result

        assert result.success and result.errors == []
        assert result.output_path == str(run.output_dir)
        assert result.metrics["sections_done"] == len(ALIGNED)
        assert result.metrics["sections_failed"] == len(NAMES) - len(ALIGNED)

    def test_each_aligned_section_has_its_labels_report_and_pictures_and_the_others_none(
        self, run: Run
    ) -> None:
        kinds = ("Annotation", "Report", "Atlas", "Label", "Composite")
        assert sorted(path.stem for path in run.output_dir.iterdir()) == sorted(
            f"{kind}_{section}" for section in ALIGNED for kind in kinds
        )

    def test_pictures_of_a_section_are_of_its_image_and_in_the_colours_of_the_atlas(
        self, run: Run
    ) -> None:
        name = ALIGNED[0]
        labels = read_labels(run.output_dir / f"Annotation_{name}.tif")

        atlas, label, composite = (
            cv2.imread(str(run.output_dir / f"{kind}_{name}.png"), cv2.IMREAD_UNCHANGED)
            for kind in ("Atlas", "Label", "Composite")
        )

        assert atlas.shape == labels.shape
        assert label.shape == composite.shape == (*labels.shape, 3)
        blue, green, red = synthetic.STRUCTURES[synthetic.STRIATUM]["color"][::-1]
        shown = {tuple(map(int, pixel)) for pixel in label[labels == synthetic.STRIATUM]}
        assert shown == {(blue, green, red), (0, 0, 0)}
        assert not label[labels == 0].any()

    def test_labels_of_a_section_are_on_the_grid_of_its_image(self, run: Run) -> None:
        shape = synthetic.synthetic_slide(torn=False).tissue.shape
        for name in ALIGNED:
            labels = read_labels(run.output_dir / f"Annotation_{name}.tif")
            assert labels.dtype == np.uint32 and labels.shape == shape
            assert set(np.unique(labels)) <= {0, *synthetic.STRUCTURES}
            assert (labels == synthetic.STRIATUM).sum() > 1000

    def test_project_keeps_the_summary_of_each_aligned_section(self, run: Run) -> None:
        kept = world.summaries(run.root)

        assert list(kept) == ALIGNED
        for name, summary in kept.items():
            row = section_summary(_report(run.output_dir, name))
            assert list(summary) == [*list(row)[1:], "digest"]
            assert {**summary, "section": name, "seconds": row["seconds"]} == {
                **row,
                "digest": summary["digest"],
            }
            assert summary["method"] == "dense"
            assert summary["check_folding"] is False and summary["check_position"] is False
            assert summary["outline_dice"] > 0.95
            assert 0 < summary["seconds"] < 60
        assert kept["intact"]["candidate"] == "first"
        assert kept["torn"]["candidate"] in ("cut", "cut_refit")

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
        (failed,) = run.result.warnings

        assert failed.startswith("blank: none of the 49 candidate masks")
        assert NAMES[0] == "blank"
        assert sorted(world.summaries(run.root)) == ALIGNED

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
        (tmp_path / "detections").mkdir()
        (tmp_path / "aligned").mkdir()
        for name in ALIGNED:
            detection = DetectionResult(
                boxes=[[x - 2, y - 2, x + 2, y + 2]],
                scores=[0.9],
                image_width=width,
                image_height=height,
            )
            (tmp_path / "detections" / f"{name}.json").write_bytes(
                encode_detections([detection])
            )
            labels = f"Annotation_{name}.tif"
            shutil.copy(run.output_dir / labels, tmp_path / "aligned" / labels)

        result = count_synthetic.count_in_project(tmp_path, world.atlas())

        assert result.success, result.errors
        assert result.warnings == []
        assert result.metrics["sections_done"] == len(ALIGNED)
        counts = (tmp_path / "project" / "counts" / "count_results.csv").read_text()
        assert "STR,Striatum" in counts


class TestSettings:
    def test_positions_of_another_atlas_are_converted_and_their_sections_named(
        self, stand_ins: world.StandInModels, tmp_path: Path
    ) -> None:
        home = tmp_path / "home"
        world.place_weights(home)
        stated = {"name": "another_atlas", "planes": 600, "first_plane": 100, "last_plane": 500}

        result = world.align(
            tmp_path,
            ["intact"],
            world.config(home),
            positions_atlas=stated,
            alignments=world.rows(["intact"], ap_position=200.0),
        )

        assert result.success, result.warnings
        assert result.warnings == [
            "Check intact: its position, plane 2, was converted from plane 200 of the 600 of "
            "another_atlas"
        ]
        assert world.summaries(tmp_path)["intact"]["check_position"] is True
        cut_by = _report(tmp_path / "brain" / "annotations", "intact")["slice"]
        assert cut_by["ap_position"] == 1.75
        assert cut_by["converted_from"] == {
            "atlas": "another_atlas",
            "planes": 600,
            "first_plane": 100,
            "last_plane": 500,
            "ap_position": 200.0,
        }

    def test_what_a_painted_mask_covers_is_erased_from_the_atlas_and_carries_no_label(
        self, run: Run, stand_ins: world.StandInModels, tmp_path: Path
    ) -> None:
        home = tmp_path / "home"
        world.place_weights(home)
        settings = world.config(home)
        slides = world.write_slides(tmp_path / "sections", ["intact"])
        Project.create(tmp_path / "brain", [slides / "intact.png"])
        over_the_thalamus = {
            "project": str(tmp_path / "brain"),
            "section": "intact",
            "strokes": [{"radius_um": 300.0, "points": [[800.0, 960.0]]}],
        }
        with Client(BelljarServer(settings)) as client:
            assert "result" in client.call("review.mask.set", over_the_thalamus)

        result = world.align(tmp_path, ["intact"], settings)

        assert result.success, result.warnings
        output_dir = tmp_path / "brain" / "annotations"
        assert _report(output_dir, "intact")["alignment"]["cut_origin"] == "supplied"
        whole = read_labels(run.output_dir / "Annotation_intact.tif")
        masked = read_labels(output_dir / "Annotation_intact.tif")
        assert (whole == synthetic.THALAMUS).sum() > 500
        assert not (masked == synthetic.THALAMUS).any()
        assert (masked == synthetic.STRIATUM).sum() > 1000

    def test_label_file_states_the_image_it_is_of_and_the_atlas_of_the_run(
        self, stand_ins: world.StandInModels, tmp_path: Path
    ) -> None:
        home = tmp_path / "home"
        world.place_weights(home)

        result = world.align(tmp_path, ["intact"], world.config(home))

        assert result.success
        described = read_label_description(
            tmp_path / "brain" / "annotations" / "Annotation_intact.tif"
        )
        height, width = synthetic.synthetic_slide(torn=False).tissue.shape
        assert described == LabelDescription(
            atlas_name="array_atlas",
            atlas_version=None,
            source_width=width,
            source_height=height,
            hemisphere=world.SLICE["hemisphere"],
            pixel_size_um=None,
            schema=2,
        )

    def test_run_without_the_weights_fails_and_says_which_model_is_not_ready(
        self, stand_ins: world.StandInModels, tmp_path: Path
    ) -> None:
        result = world.align(tmp_path, ["intact"], world.config(tmp_path / "home"))

        assert result.success is False
        assert result.reason == "weights_missing"
        assert result.errors == [
            "The model Test weights sam_stand_in.pth is not ready on this machine."
        ]
        assert stand_ins.sam_paths == []


class TestSharedModels:
    def test_two_runs_with_one_holder_load_each_model_once(
        self, stand_ins: world.StandInModels, tmp_path: Path
    ) -> None:
        home = tmp_path / "home"
        world.place_weights(home)
        models = SharedModels()

        for _ in range(2):
            settings = world.config(home)
            step = AlignStep(settings, atlas_provider=world.atlas(), models=models)
            result = world.align(tmp_path, ["intact"], settings, step=step, force=True)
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
