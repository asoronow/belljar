"""Scoring of an align run: from its reports, from its pixels, and against hand-drawn labels."""

from __future__ import annotations

import csv
import json
import pickle
import shutil
from typing import TYPE_CHECKING, Any

import cv2
import numpy as np
import pytest
import tifffile

from belljar.evaluation.align_run import (
    GROUND_TRUTH_COLUMNS,
    LABEL_FREE_MEASURES,
    SCORED_STRUCTURES,
    SECTION_COLUMNS,
    evaluate_align,
    format_evaluation,
    structure_column,
    write_evaluation,
)
from belljar.evaluation.measures import section_measures, tissue_reference_mask
from belljar.evaluation.metrics import dice_per_structure, mean_dice
from belljar.evaluation.structures import StructureGroups
from belljar.io.label_files import read_labels
from tests import alignment_synthetic as world
from tests import evaluation_synthetic as syn

if TYPE_CHECKING:
    from pathlib import Path

SHIFT = 4
PIXEL_SIZE_UM = 2.5


@pytest.fixture(scope="module")
def groups() -> StructureGroups:
    return StructureGroups.from_structure_map(syn.synthetic_structure_map())


@pytest.fixture(scope="module")
def slide_groups() -> StructureGroups:
    """The groups of the atlas the synthetic slides are aligned to."""
    return StructureGroups.from_structure_map(world.atlas().structure_map)


def _report(run: world.Run, name: str) -> dict[str, Any]:
    return json.loads((run.output_dir / f"Report_{name}.json").read_text(encoding="utf-8"))


def _by_section(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {row["section"]: row for row in rows}


def _measures(row: dict[str, Any]) -> dict[str, Any]:
    return {name: row[name] for name in LABEL_FREE_MEASURES}


def _refuse_to_load() -> None:
    raise RuntimeError("this pickle was loaded")


class _RaisesWhenLoaded:
    """An object whose pickle raises when it is loaded."""

    def __reduce__(self) -> tuple[Any, tuple[()]]:
        return (_refuse_to_load, ())


class TestFromReports:
    def test_every_aligned_section_has_a_row_read_from_its_report(
        self, synthetic_align_run: world.Run, slide_groups: StructureGroups
    ) -> None:
        evaluation = evaluate_align(synthetic_align_run.output_dir, slide_groups)

        assert [row["section"] for row in evaluation.rows] == sorted(world.ALIGNED)
        assert evaluation.columns == SECTION_COLUMNS
        assert evaluation.skipped == {}
        for row in evaluation.rows:
            report = _report(synthetic_align_run, row["section"])
            assert list(row) == list(SECTION_COLUMNS)
            assert row["measures_from"] == "report"
            assert row["measures_mask"] == "tissue_reference_mask"
            assert _measures(row) == report["measures"]
            assert row["method"] == "dense"
            assert row["candidate"] == report["alignment"]["candidate"]
            assert row["check_folding"] is False and row["check_position"] is False
            assert row["labels_resampled"] is False
            assert row["seconds"] == report["seconds"]
        assert evaluation.summary["flagged"]["check_folding_unknown"] == 0

    def test_measures_computed_from_the_pixels_are_those_of_the_reports(
        self, synthetic_align_run: world.Run, slide_groups: StructureGroups
    ) -> None:
        from_reports = evaluate_align(synthetic_align_run.output_dir, slide_groups)

        recomputed = evaluate_align(
            synthetic_align_run.output_dir,
            slide_groups,
            images_dir=synthetic_align_run.sections_dir,
            recompute=True,
        )

        assert recomputed.skipped == {}
        assert {row["measures_from"] for row in recomputed.rows} == {"pixels"}
        for read, computed in zip(from_reports.rows, recomputed.rows, strict=True):
            assert computed == {**read, "measures_from": "pixels"}
        assert recomputed.summary["sections"]["measures_from_pixels"] == len(world.ALIGNED)
        assert from_reports.summary["sections"]["measures_from_report"] == len(world.ALIGNED)

    def test_brightfield_image_is_read_in_the_polarity_of_its_report(
        self, synthetic_align_run: world.Run, slide_groups: StructureGroups
    ) -> None:
        recomputed = evaluate_align(
            synthetic_align_run.output_dir,
            slide_groups,
            images_dir=synthetic_align_run.sections_dir,
            recompute=True,
            polarity="fluorescence",
        )

        rows = _by_section(recomputed.rows)
        assert _report(synthetic_align_run, "brightfield")["polarity"]["polarity"] == "brightfield"
        assert _measures(rows["brightfield"]) == _measures(rows["intact"])

    def test_recomputing_without_the_images_skips_every_section_with_the_reason(
        self, synthetic_align_run: world.Run, slide_groups: StructureGroups
    ) -> None:
        evaluation = evaluate_align(synthetic_align_run.output_dir, slide_groups, recompute=True)

        assert evaluation.rows == []
        assert sorted(evaluation.skipped) == sorted(world.ALIGNED)
        assert "no directory of images was given" in evaluation.skipped["intact"]

    def test_report_of_an_earlier_layout_has_its_measures_computed_again(
        self, synthetic_align_run: world.Run, slide_groups: StructureGroups, tmp_path: Path
    ) -> None:
        aligned = tmp_path / "aligned"
        aligned.mkdir()
        for kind in ("Annotation_intact.tif", "Report_intact.json"):
            shutil.copy(synthetic_align_run.output_dir / kind, aligned / kind)
        report = _report(synthetic_align_run, "intact")
        earlier = {**report, "schema": 1, "measures": {**report["measures"], "outline": 0.5}}
        del earlier["measures_mask"]
        (aligned / "Report_intact.json").write_text(json.dumps(earlier), encoding="utf-8")

        (row,) = evaluate_align(
            aligned, slide_groups, images_dir=synthetic_align_run.sections_dir
        ).rows

        assert row["measures_from"] == "pixels"
        assert _measures(row) == report["measures"]
        assert row["method"] == "dense" and row["seconds"] == report["seconds"]

    def test_report_that_is_no_json_object_skips_its_section(
        self, synthetic_align_run: world.Run, slide_groups: StructureGroups, tmp_path: Path
    ) -> None:
        aligned = tmp_path / "aligned"
        aligned.mkdir()
        for name in ("intact", "torn"):
            for kind in (f"Annotation_{name}.tif", f"Report_{name}.json"):
                shutil.copy(synthetic_align_run.output_dir / kind, aligned / kind)
        (aligned / "Report_torn.json").write_text("[1, 2]", encoding="utf-8")

        evaluation = evaluate_align(aligned, slide_groups)

        assert [row["section"] for row in evaluation.rows] == ["intact"]
        assert evaluation.skipped == {"torn": "Report_torn.json does not hold a report"}


class TestFromPixels:
    def test_run_without_reports_is_scored_from_its_images(
        self, groups: StructureGroups, tmp_path: Path
    ) -> None:
        aligned = syn.write_labels(tmp_path / "aligned", {"s1": 0, "s2": SHIFT})
        images = syn.write_images(tmp_path / "images", ["s1", "s2"])

        evaluation = evaluate_align(aligned, groups, images_dir=images, polarity="fluorescence")

        tissue = syn.cortex_tissue()
        for row, shift in zip(evaluation.rows, (0, SHIFT), strict=True):
            expected = section_measures(
                tissue, syn.cortex_labels(shift), tissue_reference_mask(tissue), groups
            )
            assert _measures(row) == expected.to_dict()
            assert row["measures_from"] == "pixels"
            assert row["measures_mask"] == "tissue_reference_mask"
            assert row["check_position"] is False
            for unknown in ("method", "candidate", "check_folding", "seconds"):
                assert row[unknown] is None
        assert evaluation.summary["methods"] == {"unknown": 2}

    def test_position_check_follows_the_measures_computed(
        self, groups: StructureGroups, tmp_path: Path
    ) -> None:
        # Labels a third of the image too deep leave the tissue above them unlabelled.
        aligned = syn.write_labels(tmp_path / "aligned", {"s1": 100})
        images = syn.write_images(tmp_path / "images", ["s1"])

        evaluation = evaluate_align(aligned, groups, images_dir=images, polarity="fluorescence")

        (row,) = evaluation.rows
        assert row["outline"] < 0.9 and row["check_position"] is True
        # Nothing states whether a section without a report folds: it is not counted as sound.
        assert evaluation.summary["flagged"] == {
            "check_folding": 0,
            "check_folding_unknown": 1,
            "check_position": 1,
            "any": 1,
        }

    def test_sections_a_caller_names_are_scored_and_the_others_left_unopened(
        self, groups: StructureGroups, tmp_path: Path
    ) -> None:
        aligned = syn.write_labels(tmp_path / "aligned", {"s1": 0, "s2": SHIFT, "lost": 0})
        (aligned / "Annotation_broken.npy").write_bytes(b"not an array")
        other = syn.write_labels(tmp_path / "other", {"s1": SHIFT, "s3": 0})
        images = syn.write_images(tmp_path / "images", ["s1", "s2", "s3"])

        evaluation = evaluate_align(
            aligned, groups, images_dir=images, compare_dir=other, sections=["s1", "lost", "s9"]
        )
        everything = evaluate_align(aligned, groups, images_dir=images)

        assert [row["section"] for row in evaluation.rows] == ["s1"]
        assert list(evaluation.skipped) == ["lost"]
        assert evaluation.summary["sections"]["scored"] == 1
        assert list(evaluation.summary["sections"]["skipped"]) == ["lost"]
        assert evaluation.summary["measures"]["outline"]["n"] == 1
        assert evaluation.compared is not None
        assert [row["section"] for row in evaluation.compared.rows] == ["s1"]
        assert evaluation.summary["comparison"]["only_in_b"] == []
        assert [row["section"] for row in everything.rows] == ["s1", "s2"]
        assert sorted(everything.skipped) == ["broken", "lost"]

    def test_directory_with_none_of_the_sections_a_caller_names_is_refused(
        self, groups: StructureGroups, tmp_path: Path
    ) -> None:
        aligned = syn.write_labels(tmp_path / "aligned", {"s1": 0})

        with pytest.raises(ValueError, match="aligned holds the labels of none of the sections"):
            evaluate_align(aligned, groups, sections=["s2"])

    def test_section_without_an_image_is_skipped_and_the_others_are_scored(
        self, groups: StructureGroups, tmp_path: Path
    ) -> None:
        aligned = syn.write_labels(tmp_path / "aligned", {"s1": 0, "s2": 0})
        images = syn.write_images(tmp_path / "images", ["s1"])

        evaluation = evaluate_align(aligned, groups, images_dir=images)

        assert [row["section"] for row in evaluation.rows] == ["s1"]
        assert evaluation.skipped == {"s2": f"no image named s2 in {images}"}
        assert evaluation.summary["sections"]["skipped"] == evaluation.skipped

    def test_labels_of_the_align_step_on_another_grid_than_the_image_are_refused(
        self, groups: StructureGroups, tmp_path: Path
    ) -> None:
        aligned = tmp_path / "aligned"
        aligned.mkdir()
        np.save(aligned / "Annotation_s1.npy", syn.cortex_labels()[::2, ::2])
        images = syn.write_images(tmp_path / "images", ["s1"])

        evaluation = evaluate_align(aligned, groups, images_dir=images)

        assert evaluation.rows == []
        assert evaluation.skipped == {
            "s1": "Annotation_s1.npy has shape (150, 120) but the image of the section has "
            "shape (300, 240)"
        }

    def test_file_that_holds_no_label_image_is_refused(
        self, groups: StructureGroups, tmp_path: Path
    ) -> None:
        aligned = tmp_path / "aligned"
        aligned.mkdir()
        np.save(aligned / "Annotation_s1.npy", syn.cortex_labels().astype(np.float32))
        images = syn.write_images(tmp_path / "images", ["s1"])

        evaluation = evaluate_align(aligned, groups, images_dir=images)

        assert evaluation.skipped["s1"].startswith("Annotation_s1.npy holds no label image")


class TestPickledAnnotations:
    def test_run_of_the_desktop_app_scores_as_the_same_labels_in_the_file_of_the_step(
        self, groups: StructureGroups, tmp_path: Path
    ) -> None:
        shifts = {"s1": 0, "s2": SHIFT}
        pickled = syn.write_labels(tmp_path / "app", shifts, pickled=True)
        saved = syn.write_labels(tmp_path / "step", shifts)
        images = syn.write_images(tmp_path / "images", shifts)

        from_app = evaluate_align(pickled, groups, images_dir=images, polarity="fluorescence")
        from_step = evaluate_align(saved, groups, images_dir=images, polarity="fluorescence")

        assert sorted(path.name for path in pickled.iterdir()) == [
            "Annotation_s1.pkl",
            "Annotation_s2.pkl",
        ]
        assert from_app.rows == from_step.rows
        assert from_app.skipped == {}
        assert [row["labels_resampled"] for row in from_app.rows] == [False, False]
        assert "resampled" not in format_evaluation(from_app)

    def test_run_of_the_desktop_app_cannot_be_scored_without_the_images(
        self, groups: StructureGroups, tmp_path: Path
    ) -> None:
        pickled = syn.write_labels(tmp_path / "app", {"s1": 0}, pickled=True)

        evaluation = evaluate_align(pickled, groups)

        assert evaluation.rows == []
        assert "no directory of images was given" in evaluation.skipped["s1"]

    def test_pickled_labels_on_another_grid_are_resampled_onto_the_image(
        self, groups: StructureGroups, tmp_path: Path
    ) -> None:
        app = tmp_path / "app"
        app.mkdir()
        with open(app / "Annotation_s1.pkl", "wb") as file:
            pickle.dump(syn.cortex_labels()[::2, ::2], file)
        images = syn.write_images(tmp_path / "images", ["s1"])
        hand_drawn = syn.write_hand_labels(tmp_path / "hand", ["s1"])

        evaluation = evaluate_align(
            app, groups, images_dir=images, ground_truth_dir=hand_drawn, polarity="fluorescence"
        )

        (row,) = evaluation.rows
        # The labels come back within a row of where they were before they were halved.
        assert row["mean_dice"] > 0.95
        assert row["layer_boundary_median_px"] <= 1.0
        assert row["coverage"] > 0.99
        assert row["labels_resampled"] is True
        assert evaluation.summary["sections"]["labels_resampled"] == ["s1"]
        assert (
            "labels resampled from another grid, which biases the measures on their boundaries: s1"
        ) in format_evaluation(evaluation)

    def test_pickles_are_left_unopened_when_the_caller_says_so(
        self, groups: StructureGroups, tmp_path: Path
    ) -> None:
        aligned = syn.write_labels(tmp_path / "aligned", {"beside": 0, "saved": 0})
        for name in ("alone", "beside"):
            with open(aligned / f"Annotation_{name}.pkl", "wb") as file:
                pickle.dump(_RaisesWhenLoaded(), file)
        images = syn.write_images(tmp_path / "images", ["alone", "beside", "saved"])
        other = tmp_path / "other"
        other.mkdir()
        with open(other / "Annotation_alone.pkl", "wb") as file:
            pickle.dump(_RaisesWhenLoaded(), file)

        evaluation = evaluate_align(
            aligned, groups, images_dir=images, compare_dir=other, read_pickles=False
        )

        # The section with labels of the step beside its pickle is scored from those.
        assert [row["section"] for row in evaluation.rows] == ["beside", "saved"]
        assert evaluation.skipped == {
            "alone": "Annotation_alone.pkl is a pickle, and pickles are not read here"
        }
        assert evaluation.compared is not None and evaluation.compared.rows == []
        assert evaluation.compared.skipped == evaluation.skipped

    def test_pickle_that_carries_a_call_skips_its_section_and_the_call_is_not_made(
        self, groups: StructureGroups, tmp_path: Path
    ) -> None:
        aligned = tmp_path / "aligned"
        aligned.mkdir()
        with open(aligned / "Annotation_alone.pkl", "wb") as file:
            pickle.dump(_RaisesWhenLoaded(), file)
        with pytest.raises(RuntimeError, match="this pickle was loaded"):
            pickle.loads((aligned / "Annotation_alone.pkl").read_bytes())
        images = syn.write_images(tmp_path / "images", ["alone"])

        evaluation = evaluate_align(aligned, groups, images_dir=images)

        (reason,) = evaluation.skipped.values()
        assert reason.startswith("Annotation_alone.pkl is a pickle that names ")
        assert "_refuse_to_load, which is not read" in reason

    @pytest.mark.parametrize(
        ("earlier", "read"),
        [
            (["npy", "pkl"], "the file of this version"),
            (["pkl"], "the file of this version"),
            (["npy+pkl"], "the array file"),
        ],
    )
    def test_section_with_several_annotation_files_is_scored_from_the_newest_kind(
        self, groups: StructureGroups, tmp_path: Path, earlier: list[str], read: str
    ) -> None:
        aligned = tmp_path / "aligned"
        aligned.mkdir()
        unread = b"not read"
        if earlier == ["npy+pkl"]:
            np.save(aligned / "Annotation_s1.npy", syn.cortex_labels())
            (aligned / "Annotation_s1.pkl").write_bytes(unread)
        else:
            syn.write_labels(aligned, {"s1": 0})
            for suffix in earlier:
                (aligned / f"Annotation_s1.{suffix}").write_bytes(unread)
        images = syn.write_images(tmp_path / "images", ["s1"])

        evaluation = evaluate_align(aligned, groups, images_dir=images)

        assert evaluation.skipped == {}, read
        assert [row["section"] for row in evaluation.rows] == ["s1"]

    def test_labels_of_this_version_and_of_an_earlier_one_score_alike(
        self, groups: StructureGroups, tmp_path: Path
    ) -> None:
        now = syn.write_labels(tmp_path / "now", {"s1": 4})
        then = tmp_path / "then"
        then.mkdir()
        np.save(then / "Annotation_s1.npy", syn.cortex_labels(4))
        images = syn.write_images(tmp_path / "images", ["s1"])

        (row_now,) = evaluate_align(now, groups, images_dir=images).rows
        (row_then,) = evaluate_align(then, groups, images_dir=images).rows

        assert row_now == row_then


class TestGroundTruth:
    @pytest.fixture
    def scored(self, groups: StructureGroups, tmp_path: Path) -> dict[str, Any]:
        """The row of a section whose labels lie ``SHIFT`` rows deeper than the hand-drawn ones."""
        aligned = syn.write_labels(tmp_path / "aligned", {"s1": SHIFT})
        evaluation = evaluate_align(
            aligned,
            groups,
            images_dir=syn.write_images(tmp_path / "images", ["s1"]),
            ground_truth_dir=syn.write_hand_labels(tmp_path / "hand", ["s1"]),
            pixel_size_um=PIXEL_SIZE_UM,
            polarity="fluorescence",
        )
        assert evaluation.columns == (*SECTION_COLUMNS, *GROUND_TRUTH_COLUMNS)
        (row,) = evaluation.rows
        return row

    def test_dice_of_bands_moved_by_a_known_shift(self, scored: dict[str, Any]) -> None:
        # A band of height h moved by s rows keeps h - s rows in common: Dice = (h - s) / h.
        expected = {
            "Isocortex": (160 - SHIFT) / 160,
            "Dentate gyrus": (40 - SHIFT) / 40,
            "Fiber tracts": (20 - SHIFT) / 20,
            "Ctx layer 1": (20 - SHIFT) / 20,
            "Ctx layer 2/3": (40 - SHIFT) / 40,
            "Ctx layer 4": (20 - SHIFT) / 20,
            "Ctx layer 5": (40 - SHIFT) / 40,
            "Ctx layer 6": (40 - SHIFT) / 40,
        }
        for structure, dice in expected.items():
            assert scored[structure_column("dice", structure)] == pytest.approx(dice), structure
        labelled_rows = syn.HEIGHT - syn.PIA_ROW
        assert scored["dice_brain_outline"] == pytest.approx(
            2 * (labelled_rows - SHIFT) / (2 * labelled_rows - SHIFT)
        )
        for absent in ("Ammon's horn", "Thalamus", "Hypothalamus", "Midbrain", "Ventricles"):
            assert scored[structure_column("dice", absent)] is None
        assert scored["mean_layer_dice"] == pytest.approx(
            np.mean([expected[name] for name in expected if name.startswith("Ctx")])
        )

    def test_mean_dice_is_the_mean_of_the_structures_scored(
        self, scored: dict[str, Any], groups: StructureGroups
    ) -> None:
        table = dice_per_structure(syn.cortex_labels(SHIFT), syn.cortex_labels(), groups)

        assert scored["mean_dice"] == mean_dice(table)
        assert {
            structure: scored[structure_column("dice", structure)]
            for structure in SCORED_STRUCTURES
        } == table

    def test_hausdorff_distance_of_bands_moved_by_a_known_shift(
        self, scored: dict[str, Any]
    ) -> None:
        # Every boundary row of a band moves by the shift, and none ends up nearer another.
        present = [
            "Isocortex",
            "Hippocampal formation",
            "Dentate gyrus",
            "Striatum",
            "Fiber tracts",
            "Ctx layer 1",
            "Ctx layer 2/3",
            "Ctx layer 4",
            "Ctx layer 5",
            "Ctx layer 6",
            "Brain outline",
        ]
        for structure in present:
            in_px = scored[structure_column("hausdorff95_px", structure)]
            in_um = scored[structure_column("hausdorff95_um", structure)]
            assert in_px == pytest.approx(SHIFT), structure
            assert in_um == pytest.approx(SHIFT * PIXEL_SIZE_UM), structure
        assert scored["hausdorff95_px_thalamus"] is None
        assert scored["hausdorff95_um_thalamus"] is None

    def test_layer_boundaries_and_layer_accuracy_of_a_known_shift(
        self, scored: dict[str, Any]
    ) -> None:
        # An interface is two rows thick: half of its distances are the shift, half one less.
        assert scored["layer_boundary_median_px"] == pytest.approx(SHIFT - 0.5)
        assert scored["layer_boundary_median_um"] == pytest.approx((SHIFT - 0.5) * PIXEL_SIZE_UM)
        assert scored["layer_boundary_within_50um"] == 1.0
        # Of each layer's rows, all but the first SHIFT keep their layer.
        assert scored["layer_accuracy"] == pytest.approx((160 - 5 * SHIFT) / 160)
        assert scored["jaggedness_px"] == 0.0
        assert scored["waviness_px"] == pytest.approx(0.0, abs=1e-3)

    def test_distances_are_in_pixels_alone_without_a_pixel_size(
        self, groups: StructureGroups, tmp_path: Path
    ) -> None:
        aligned = syn.write_labels(tmp_path / "aligned", {"s1": SHIFT})

        (row,) = evaluate_align(
            aligned,
            groups,
            images_dir=syn.write_images(tmp_path / "images", ["s1"]),
            ground_truth_dir=syn.write_hand_labels(tmp_path / "hand", ["s1"]),
        ).rows

        assert row["layer_boundary_median_px"] == pytest.approx(SHIFT - 0.5)
        assert row["hausdorff95_px_isocortex"] == pytest.approx(SHIFT)
        in_micrometres = [
            "layer_boundary_median_um",
            "layer_boundary_within_50um",
            *(structure_column("hausdorff95_um", structure) for structure in SCORED_STRUCTURES),
        ]
        assert all(row[column] is None for column in in_micrometres)

    def test_hand_drawn_labels_are_read_from_a_tiff(
        self, groups: StructureGroups, tmp_path: Path
    ) -> None:
        aligned, hand_drawn = tmp_path / "aligned", tmp_path / "hand"
        aligned.mkdir()
        hand_drawn.mkdir()
        # Ids above 2**24, which a reader that went through float32 would not give back.
        np.save(aligned / "Annotation_s1.npy", syn.large_id_labels(syn.cortex_labels(SHIFT)))
        tifffile.imwrite(hand_drawn / "s1.tif", syn.large_id_labels(syn.cortex_labels()))
        large_groups = StructureGroups.from_structure_map(syn.large_id_structure_map())

        (row,) = evaluate_align(
            aligned,
            large_groups,
            images_dir=syn.write_images(tmp_path / "images", ["s1"]),
            ground_truth_dir=hand_drawn,
        ).rows

        assert row["dice_ctx_layer_4"] == pytest.approx((20 - SHIFT) / 20)

    def test_section_without_hand_drawn_labels_keeps_its_row_and_is_named(
        self, groups: StructureGroups, tmp_path: Path
    ) -> None:
        aligned = syn.write_labels(tmp_path / "aligned", {"s1": SHIFT, "s2": SHIFT})

        evaluation = evaluate_align(
            aligned,
            groups,
            images_dir=syn.write_images(tmp_path / "images", ["s1", "s2"]),
            ground_truth_dir=syn.write_hand_labels(tmp_path / "hand", ["s1"]),
        )

        rows = _by_section(evaluation.rows)
        assert rows["s1"]["mean_dice"] is not None
        assert rows["s2"]["outline"] == rows["s1"]["outline"]
        assert all(rows["s2"][column] is None for column in GROUND_TRUTH_COLUMNS)
        assert evaluation.skipped == {}
        assert evaluation.summary["sections"]["with_ground_truth"] == 1
        assert evaluation.summary["sections"]["without_ground_truth"] == ["s2"]
        assert "no hand-drawn labels for: s2" in format_evaluation(evaluation)

    def test_hand_drawn_labels_of_another_shape_are_refused_by_name(
        self, groups: StructureGroups, tmp_path: Path
    ) -> None:
        aligned = syn.write_labels(tmp_path / "aligned", {"s1": SHIFT, "s2": SHIFT})
        hand_drawn = syn.write_hand_labels(tmp_path / "hand", ["s1"])
        np.save(hand_drawn / "s2.npy", syn.cortex_labels()[:, :200])

        evaluation = evaluate_align(
            aligned,
            groups,
            images_dir=syn.write_images(tmp_path / "images", ["s1", "s2"]),
            ground_truth_dir=hand_drawn,
        )

        assert [row["section"] for row in evaluation.rows] == ["s1"]
        assert evaluation.skipped == {
            "s2": "s2.npy has shape (300, 200) but the labels of the section have shape (300, 240)"
        }

    def test_hand_drawn_file_that_holds_no_structure_ids_is_refused_by_name(
        self, groups: StructureGroups, tmp_path: Path
    ) -> None:
        aligned = syn.write_labels(tmp_path / "aligned", {"s1": SHIFT})
        hand_drawn = tmp_path / "hand"
        hand_drawn.mkdir()
        np.save(hand_drawn / "s1.npy", np.zeros((syn.HEIGHT, syn.WIDTH, 3), dtype=np.uint8))

        evaluation = evaluate_align(
            aligned,
            groups,
            images_dir=syn.write_images(tmp_path / "images", ["s1"]),
            ground_truth_dir=hand_drawn,
        )

        assert evaluation.rows == []
        assert evaluation.skipped["s1"].startswith("s1.npy holds no label image")

    def test_run_with_reports_is_scored_against_hand_drawn_labels_without_its_images(
        self, synthetic_align_run: world.Run, slide_groups: StructureGroups, tmp_path: Path
    ) -> None:
        hand_drawn = tmp_path / "hand"
        hand_drawn.mkdir()
        labels = read_labels(synthetic_align_run.output_dir / "Annotation_intact.tif")
        np.save(hand_drawn / "intact.npy", labels)

        evaluation = evaluate_align(
            synthetic_align_run.output_dir, slide_groups, ground_truth_dir=hand_drawn
        )

        rows = _by_section(evaluation.rows)
        assert rows["intact"]["measures_from"] == "report"
        assert rows["intact"]["dice_brain_outline"] == 1.0
        assert rows["intact"]["dice_striatum"] == 1.0
        assert rows["intact"]["hausdorff95_px_striatum"] == 0.0
        assert rows["torn"]["mean_dice"] is None


class TestTissueMasks:
    def test_measures_are_taken_inside_the_mask_of_each_section(
        self, groups: StructureGroups, tmp_path: Path
    ) -> None:
        aligned = syn.write_labels(tmp_path / "aligned", {"s1": SHIFT, "s2": SHIFT})
        images = syn.write_images(tmp_path / "images", ["s1", "s2"])
        masks = tmp_path / "masks"
        masks.mkdir()
        np.save(masks / "s1.npy", syn.cortex_tissue_mask())
        assert cv2.imwrite(str(masks / "s2.png"), syn.cortex_tissue_mask().astype(np.uint8) * 255)

        evaluation = evaluate_align(
            aligned, groups, images_dir=images, tissue_masks_dir=masks, polarity="fluorescence"
        )

        expected = section_measures(
            syn.cortex_tissue(), syn.cortex_labels(SHIFT), syn.cortex_tissue_mask(), groups
        ).to_dict()
        thresholded = evaluate_align(aligned, groups, images_dir=images, polarity="fluorescence")
        for row in evaluation.rows:
            assert _measures(row) == expected
            assert row["measures_mask"] == "tissue_masks"
        assert _measures(thresholded.rows[0]) != expected
        assert evaluation.summary["scored_against"]["measures_mask"] == "tissue_masks"
        assert evaluation.summary["scored_against"]["tissue_masks_dir"] == str(masks)
        assert thresholded.summary["scored_against"]["measures_mask"] == "tissue_reference_mask"

    def test_masks_take_the_place_of_the_measures_of_a_report(
        self, synthetic_align_run: world.Run, slide_groups: StructureGroups, tmp_path: Path
    ) -> None:
        masks = tmp_path / "masks"
        masks.mkdir()
        with np.load(synthetic_align_run.output_dir / "Masks_torn.npz") as stored:
            found_by_the_registration = stored["tissue"]
        np.save(masks / "torn.npy", found_by_the_registration)

        evaluation = evaluate_align(
            synthetic_align_run.output_dir,
            slide_groups,
            images_dir=synthetic_align_run.sections_dir,
            tissue_masks_dir=masks,
        )

        (row,) = evaluation.rows
        report = _report(synthetic_align_run, "torn")
        assert row["section"] == "torn" and row["measures_from"] == "pixels"
        assert row["measures_mask"] == "tissue_masks"
        assert _measures(row) != report["measures"]
        assert row["candidate"] == report["alignment"]["candidate"]
        assert evaluation.skipped == {
            "brightfield": "the section has no tissue mask",
            "intact": "the section has no tissue mask",
        }

    def test_mask_of_another_shape_is_refused_by_name(
        self, groups: StructureGroups, tmp_path: Path
    ) -> None:
        aligned = syn.write_labels(tmp_path / "aligned", {"s1": 0})
        masks = tmp_path / "masks"
        masks.mkdir()
        np.save(masks / "s1.npy", syn.cortex_tissue_mask()[:100])

        evaluation = evaluate_align(
            aligned,
            groups,
            images_dir=syn.write_images(tmp_path / "images", ["s1"]),
            tissue_masks_dir=masks,
        )

        assert evaluation.skipped == {
            "s1": "s1.npy has shape (100, 240) but the image of the section has shape (300, 240)"
        }


class TestComparison:
    NAMES = [f"s{index}" for index in range(1, 8)]

    @pytest.fixture(scope="class")
    def compared(
        self, groups: StructureGroups, tmp_path_factory: pytest.TempPathFactory
    ) -> dict[str, Any]:
        """Seven sections 2 rows off in one run and 6 in the other, and one in each run alone."""
        tmp_path = tmp_path_factory.mktemp("compared")
        here = syn.write_labels(tmp_path / "here", {**dict.fromkeys(self.NAMES, 2), "only_here": 2})
        there = syn.write_labels(
            tmp_path / "there", {**dict.fromkeys(self.NAMES, 6), "only_there": 6}, pickled=True
        )
        names = [*self.NAMES, "only_here", "only_there"]
        evaluation = evaluate_align(
            here,
            groups,
            images_dir=syn.write_images(tmp_path / "images", names),
            ground_truth_dir=syn.write_hand_labels(tmp_path / "hand", names),
            polarity="fluorescence",
            compare_dir=there,
        )
        return {"evaluation": evaluation, "here": here, "there": there}

    def test_sections_of_both_runs_are_compared_and_the_others_named(
        self, compared: dict[str, Any]
    ) -> None:
        comparison = compared["evaluation"].summary["comparison"]

        assert comparison["a"] == str(compared["here"])
        assert comparison["b"] == str(compared["there"])
        assert comparison["sections_in_both"] == self.NAMES
        assert comparison["n_in_both"] == 7
        assert comparison["only_in_a"] == ["only_here"]
        assert comparison["only_in_b"] == ["only_there"]

    def test_run_nearer_the_hand_drawn_labels_wins_every_section(
        self, compared: dict[str, Any]
    ) -> None:
        measures = compared["evaluation"].summary["comparison"]["measures"]

        dice = measures["dice_ctx_layer_4"]
        assert dice["n"] == 7 and dice["a_wins"] == 7 and dice["higher_is_better"] is True
        assert dice["mean_a"] == pytest.approx((20 - 2) / 20)
        assert dice["mean_b"] == pytest.approx((20 - 6) / 20)
        # Seven differences of one sign: the two-sided exact p is 2 / 2**7.
        assert dice["p_value"] == pytest.approx(2 / 2**7)

        # Every section differs by the same amount, so the interval of the difference is on it.
        assert dice["difference_low"] == pytest.approx((6 - 2) / 20)
        assert dice["difference_high"] == pytest.approx((6 - 2) / 20)

        distance = measures["hausdorff95_px_ctx_layer_4"]
        assert distance["higher_is_better"] is False
        assert distance["difference_low"] == pytest.approx(2.0 - 6.0)
        assert distance["difference_high"] == pytest.approx(2.0 - 6.0)
        assert distance["mean_a"] == pytest.approx(2.0) and distance["mean_b"] == pytest.approx(6.0)
        assert distance["a_wins"] == 7

        boundary = measures["layer_boundary_median_px"]
        assert boundary["higher_is_better"] is False and boundary["a_wins"] == 7
        assert measures["mean_dice"]["a_wins"] == 7
        assert measures["layer_accuracy"]["a_wins"] == 7

    def test_layer_4_offset_is_compared_by_its_distance_from_zero(
        self, compared: dict[str, Any]
    ) -> None:
        evaluation = compared["evaluation"]
        measures = evaluation.summary["comparison"]["measures"]
        here = [abs(row["l4_offset"]) for row in evaluation.rows if row["section"] in self.NAMES]

        assert "l4_offset" not in measures
        assert measures["abs_l4_offset"]["higher_is_better"] is False
        assert measures["abs_l4_offset"]["mean_a"] == pytest.approx(np.mean(here))
        assert measures["abs_l4_offset"]["mean_a"] < measures["abs_l4_offset"]["mean_b"]
        assert measures["abs_l4_offset"]["a_wins"] == 7

    def test_measure_neither_run_has_is_compared_over_no_section(
        self, compared: dict[str, Any]
    ) -> None:
        seconds = compared["evaluation"].summary["comparison"]["measures"]["seconds"]

        assert seconds == {
            "n": 0,
            "mean_a": None,
            "mean_b": None,
            "a_wins": 0,
            "p_value": None,
            "difference_low": None,
            "difference_high": None,
            "higher_is_better": False,
        }

    def test_run_compared_with_is_scored_the_same_way_and_written_out(
        self, compared: dict[str, Any], tmp_path: Path
    ) -> None:
        evaluation = compared["evaluation"]
        other = evaluation.compared

        assert other is not None and other.align_dir == compared["there"]
        assert [row["section"] for row in other.rows] == [*sorted(["only_there", *self.NAMES])]
        assert other.columns == evaluation.columns
        assert other.summary["comparison"] is None
        written = write_evaluation(evaluation, tmp_path / "out")
        assert [path.name for path in written] == [
            "sections.csv",
            "summary.json",
            "sections_compared.csv",
        ]
        with open(written[2], newline="", encoding="utf-8") as file:
            assert [row["section"] for row in csv.DictReader(file)] == [
                row["section"] for row in other.rows
            ]

    def test_table_names_the_run_compared_with_and_the_sections_in_one_run_alone(
        self, compared: dict[str, Any]
    ) -> None:
        text = format_evaluation(compared["evaluation"])

        assert f"compared with {compared['there']} on 7 sections in both" in text
        assert "skipped there" not in text
        assert f"only in {compared['here']}: only_here" in text
        assert f"only in {compared['there']}: only_there" in text
        assert "abs_l4_offset" in text and "7 of 7" in text
        lines = text.splitlines()
        heading = next(line for line in lines if line.startswith("measure "))
        assert heading.endswith("p      difference, 95%")
        accuracy = next(line for line in lines if line.startswith("layer_accuracy "))
        # Four more rows of each of the five layers keep their layer in the nearer run: 20 of 160.
        assert accuracy.endswith("0.016  0.125 to 0.125")

    def test_section_the_other_run_cannot_be_scored_on_is_named_with_the_reason(
        self, groups: StructureGroups, tmp_path: Path
    ) -> None:
        here = syn.write_labels(tmp_path / "here", {"s1": 0})
        there = tmp_path / "there"
        there.mkdir()
        np.save(there / "Annotation_s1.npy", syn.cortex_labels()[:100])

        evaluation = evaluate_align(
            here,
            groups,
            images_dir=syn.write_images(tmp_path / "images", ["s1"]),
            compare_dir=there,
        )

        comparison = evaluation.summary["comparison"]
        assert comparison["n_in_both"] == 0 and comparison["only_in_a"] == ["s1"]
        assert list(comparison["skipped_in_b"]) == ["s1"]
        assert comparison["measures"]["outline"]["n"] == 0
        assert (
            "skipped there s1: Annotation_s1.npy has shape (100, 240) but the image of the "
            "section has shape (300, 240)"
        ) in format_evaluation(evaluation)

    def test_run_is_not_compared_unless_asked(
        self, groups: StructureGroups, tmp_path: Path
    ) -> None:
        aligned = syn.write_labels(tmp_path / "aligned", {"s1": 0})

        evaluation = evaluate_align(
            aligned, groups, images_dir=syn.write_images(tmp_path / "images", ["s1"])
        )

        assert evaluation.compared is None and evaluation.summary["comparison"] is None


class TestFiles:
    BASE_COLUMNS = [
        "section",
        "measures_from",
        "measures_mask",
        "labels_resampled",
        "method",
        "candidate",
        "check_folding",
        "check_position",
        "seconds",
        "outline",
        "coverage",
        "step",
        "l4_band",
        "l4_offset",
        "granule",
        "l23_l1",
        "variance_explained",
        "edge_alignment",
    ]

    def test_columns_of_a_run_without_hand_drawn_labels(
        self, synthetic_align_run: world.Run, slide_groups: StructureGroups, tmp_path: Path
    ) -> None:
        evaluation = evaluate_align(synthetic_align_run.output_dir, slide_groups)

        sections, _ = write_evaluation(evaluation, tmp_path / "out")

        with open(sections, newline="", encoding="utf-8") as file:
            header, *rows = list(csv.reader(file))
        assert header == self.BASE_COLUMNS == list(SECTION_COLUMNS)
        assert [row[0] for row in rows] == sorted(world.ALIGNED)
        intact = dict(zip(header, rows[1], strict=True))
        report = _report(synthetic_align_run, "intact")
        assert intact["check_folding"] == "false" and intact["check_position"] == "false"
        assert intact["labels_resampled"] == "false"
        assert float(intact["outline"]) == report["measures"]["outline"]
        assert float(intact["seconds"]) == report["seconds"]
        # The synthetic atlas has no cortical layers, so no measure that reads them has a value.
        assert intact["step"] == "" and intact["l4_offset"] == ""

    def test_columns_with_hand_drawn_labels_follow_those_without(self) -> None:
        assert list(GROUND_TRUTH_COLUMNS[:8]) == [
            "mean_dice",
            "mean_layer_dice",
            "layer_accuracy",
            "layer_boundary_median_px",
            "layer_boundary_median_um",
            "layer_boundary_within_50um",
            "jaggedness_px",
            "waviness_px",
        ]
        assert list(GROUND_TRUTH_COLUMNS[8:24]) == [
            "dice_isocortex",
            "dice_hippocampal_formation",
            "dice_dentate_gyrus",
            "dice_ammons_horn",
            "dice_thalamus",
            "dice_hypothalamus",
            "dice_midbrain",
            "dice_striatum",
            "dice_fiber_tracts",
            "dice_ventricles",
            "dice_ctx_layer_1",
            "dice_ctx_layer_2_3",
            "dice_ctx_layer_4",
            "dice_ctx_layer_5",
            "dice_ctx_layer_6",
            "dice_brain_outline",
        ]
        tails = [column.removeprefix("dice_") for column in GROUND_TRUTH_COLUMNS[8:24]]
        assert list(GROUND_TRUTH_COLUMNS[24:40]) == [f"hausdorff95_px_{tail}" for tail in tails]
        assert list(GROUND_TRUTH_COLUMNS[40:]) == [f"hausdorff95_um_{tail}" for tail in tails]
        assert len(set(SECTION_COLUMNS + GROUND_TRUTH_COLUMNS)) == 18 + 8 + 3 * 16

    def test_header_is_the_same_whichever_values_could_be_computed(
        self, groups: StructureGroups, tmp_path: Path
    ) -> None:
        aligned = syn.write_labels(tmp_path / "aligned", {"s1": SHIFT})
        evaluation = evaluate_align(
            aligned,
            groups,
            images_dir=syn.write_images(tmp_path / "images", ["s1"]),
            ground_truth_dir=syn.write_hand_labels(tmp_path / "hand", ["s1"]),
        )

        sections, _ = write_evaluation(evaluation, tmp_path / "out")

        with open(sections, newline="", encoding="utf-8") as file:
            header, row = list(csv.reader(file))
        assert header == [*SECTION_COLUMNS, *GROUND_TRUTH_COLUMNS]
        cells = dict(zip(header, row, strict=True))
        assert cells["method"] == "" and cells["seconds"] == "" and cells["check_folding"] == ""
        assert cells["dice_thalamus"] == "" and cells["layer_boundary_median_um"] == ""
        assert float(cells["dice_ctx_layer_4"]) == evaluation.rows[0]["dice_ctx_layer_4"]

    def test_summary_is_strict_json_of_the_documented_layout(
        self, groups: StructureGroups, tmp_path: Path
    ) -> None:
        def refuse(constant: str) -> None:
            raise AssertionError(f"the summary holds {constant}")

        aligned = syn.write_labels(tmp_path / "aligned", {"s1": SHIFT, "s2": 0, "lost": 0})
        images = syn.write_images(tmp_path / "images", ["s1", "s2"])
        hand_drawn = syn.write_hand_labels(tmp_path / "hand", ["s1", "s2"])
        evaluation = evaluate_align(
            aligned,
            groups,
            images_dir=images,
            ground_truth_dir=hand_drawn,
            pixel_size_um=PIXEL_SIZE_UM,
            compare_dir=aligned,
        )

        _, summary_file = write_evaluation(evaluation, tmp_path / "out")[:2]

        summary = json.loads(summary_file.read_text(encoding="utf-8"), parse_constant=refuse)
        assert summary == evaluation.summary
        assert list(summary) == [
            "schema",
            "belljar_version",
            "align_dir",
            "scored_against",
            "sections",
            "flagged",
            "methods",
            "measures",
            "structures",
            "comparison",
        ]
        assert summary["schema"] == 1 and summary["align_dir"] == str(aligned)
        assert summary["scored_against"] == {
            "images_dir": str(images),
            "ground_truth_dir": str(hand_drawn),
            "tissue_masks_dir": None,
            "pixel_size_um": PIXEL_SIZE_UM,
            "recompute": False,
            "measures_mask": "tissue_reference_mask",
        }
        assert summary["sections"] == {
            "scored": 2,
            "measures_from_report": 0,
            "measures_from_pixels": 2,
            "labels_resampled": [],
            "with_ground_truth": 2,
            "without_ground_truth": [],
            "skipped": {"lost": f"no image named lost in {images}"},
        }
        assert list(summary["measures"]) == [
            column for column in (*SECTION_COLUMNS[8:], *GROUND_TRUTH_COLUMNS[:8])
        ]
        # Dice of layer 4 is 16 / 20 for the section moved by SHIFT and 1 for the other.
        assert summary["measures"]["mean_layer_dice"]["n"] == 2
        assert list(summary["structures"]) == list(SCORED_STRUCTURES)
        assert summary["structures"]["Ctx layer 4"]["dice"] == {
            "n": 2,
            "mean": pytest.approx((1 + 16 / 20) / 2),
            "median": pytest.approx((1 + 16 / 20) / 2),
        }
        assert summary["structures"]["Ctx layer 4"]["hausdorff95_um"]["mean"] == pytest.approx(
            SHIFT * PIXEL_SIZE_UM / 2
        )
        assert summary["structures"]["Thalamus"]["dice"] == {"n": 0, "mean": None, "median": None}
        assert list(summary["comparison"]) == [
            "a",
            "b",
            "sections_in_both",
            "n_in_both",
            "only_in_a",
            "only_in_b",
            "skipped_in_b",
            "measures",
        ]
        assert summary["comparison"]["skipped_in_b"] == summary["sections"]["skipped"]

    def test_summary_without_hand_drawn_labels_has_no_structures(
        self, synthetic_align_run: world.Run, slide_groups: StructureGroups
    ) -> None:
        summary = evaluate_align(synthetic_align_run.output_dir, slide_groups).summary

        assert summary["structures"] is None
        assert summary["sections"]["with_ground_truth"] is None
        assert summary["sections"]["without_ground_truth"] is None
        assert summary["methods"] == {"dense": len(world.ALIGNED)}
        assert summary["measures"]["outline"]["n"] == len(world.ALIGNED)
        assert summary["measures"]["seconds"]["mean"] > 0
        json.dumps(summary, allow_nan=False)

    def test_table_has_a_line_per_section_and_names_what_was_skipped(
        self, groups: StructureGroups, tmp_path: Path
    ) -> None:
        aligned = syn.write_labels(tmp_path / "aligned", {"s1": 100, "s2": 0, "lost": 0})
        images = syn.write_images(tmp_path / "images", ["s1", "s2"])

        text = format_evaluation(
            evaluate_align(aligned, groups, images_dir=images, polarity="fluorescence")
        )

        lines = text.splitlines()
        assert lines[0].split() == [
            "section",
            "method",
            "candidate",
            "outline",
            "coverage",
            "step",
            "l4_offset",
            "check",
            "seconds",
        ]
        assert lines[1].split()[0] == "s1" and lines[1].split()[-2] == "position"
        assert lines[2].split()[0] == "s2" and lines[2].split()[-2] == "-"
        assert "2 sections scored inside tissue_reference_mask" in text
        assert "to check: 1 (0 for folding, 1 for position); folding not known for 2" in text
        assert f"skipped lost: no image named lost in {images}" in text


class TestInputs:
    def test_directory_that_is_not_there_is_refused(
        self, groups: StructureGroups, tmp_path: Path
    ) -> None:
        aligned = syn.write_labels(tmp_path / "aligned", {"s1": 0})

        with pytest.raises(NotADirectoryError, match="not a directory: .*nowhere"):
            evaluate_align(tmp_path / "nowhere", groups)
        for argument in ("images_dir", "ground_truth_dir", "tissue_masks_dir", "compare_dir"):
            with pytest.raises(NotADirectoryError, match="nowhere"):
                evaluate_align(aligned, groups, **{argument: tmp_path / "nowhere"})

    def test_directory_without_the_labels_of_a_section_is_refused(
        self, groups: StructureGroups, tmp_path: Path
    ) -> None:
        empty = syn.write_images(tmp_path / "empty", ["s1"])
        np.savez(empty / "Masks_s1.npz", tissue=syn.cortex_tissue_mask())

        with pytest.raises(ValueError, match="holds the labels of no section"):
            evaluate_align(empty, groups)
        aligned = syn.write_labels(tmp_path / "aligned", {"s1": 0})
        with pytest.raises(ValueError, match="empty holds the labels of no section"):
            evaluate_align(aligned, groups, images_dir=empty, compare_dir=empty)

    @pytest.mark.parametrize("size", [0.0, -1.0, float("nan"), float("inf")])
    def test_pixel_size_has_to_be_a_finite_number_above_zero(
        self, size: float, groups: StructureGroups, tmp_path: Path
    ) -> None:
        aligned = syn.write_labels(tmp_path / "aligned", {"s1": 0})

        with pytest.raises(ValueError, match="pixel size has to be a finite number above zero"):
            evaluate_align(aligned, groups, pixel_size_um=size)

    def test_structure_columns_are_named_after_their_structures(self) -> None:
        assert structure_column("dice", "Ammon's horn") == "dice_ammons_horn"
        assert structure_column("hausdorff95_px", "Ctx layer 2/3") == "hausdorff95_px_ctx_layer_2_3"
