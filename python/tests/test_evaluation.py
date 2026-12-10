"""Scores of an alignment and of counts: the measures, an align run, and ``belljar evaluate``."""

from __future__ import annotations

import csv
import json
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest

from belljar.cli import main
from belljar.config import BelljarConfig
from belljar.evaluation.align_run import (
    GROUND_TRUTH_COLUMNS,
    SECTION_COLUMNS,
    evaluate_align,
    structure_column,
)
from belljar.evaluation.measures import SectionMeasures, coverage, outline_dice, section_measures
from belljar.evaluation.metrics import (
    compare_paired,
    layer_accuracy,
)
from belljar.evaluation.structures import StructureGroups
from tests import alignment_synthetic as world
from tests import evaluation_synthetic as syn

if TYPE_CHECKING:
    from pathlib import Path

SHIFT = 4
PIXEL_SIZE_UM = 2.5


@pytest.fixture(scope="module")
def groups() -> StructureGroups:
    return StructureGroups.from_structure_map(syn.synthetic_structure_map())


def test_layer_accuracy_of_shifted_labels_is_the_share_of_rows_still_in_their_layer(
    groups: StructureGroups,
) -> None:
    accuracy = layer_accuracy(syn.cortex_labels(10), syn.cortex_labels(), groups)
    # Of each layer's rows, all but the first 10 keep their layer: 10 + 30 + 10 + 30 + 30.
    assert accuracy == pytest.approx(110 / 160)


def test_paired_comparison_of_a_hand_computed_case() -> None:
    b = [0.50, 0.60, 0.70, 0.80, 0.90, 1.00]
    a = [0.51, 0.62, 0.73, 0.84, 0.95, 1.06]
    result = compare_paired(a, b)

    assert result.n == 6
    assert result.mean_a == pytest.approx(0.785)
    assert result.mean_b == pytest.approx(0.75)
    assert result.a_wins == 6
    # Six differences of one sign: only 2 of the 2**6 sign patterns are as extreme.
    assert result.p_value == pytest.approx(2 / 64)


def test_outline_and_coverage_of_a_shifted_mask_are_the_analytic_overlap() -> None:
    labels = np.zeros((200, 100), dtype=np.uint32)
    labels[20:120] = 7
    tissue_mask = np.zeros((200, 100), dtype=bool)
    tissue_mask[30:130] = True
    assert outline_dice(labels, tissue_mask) == pytest.approx(0.9)
    assert coverage(labels, tissue_mask) == pytest.approx(0.9)


def test_every_measure_is_filled_for_a_complete_section(groups: StructureGroups) -> None:
    tissue, mask = syn.cortex_tissue(), syn.cortex_tissue_mask()
    labels = syn.cortex_labels()
    result = section_measures(tissue, labels, mask, groups)

    assert isinstance(result, SectionMeasures)
    assert all(value is not None for value in result.to_dict().values())
    assert result.outline == 1.0
    assert result.coverage == 1.0
    assert result.step == pytest.approx(1.45, abs=0.02)
    assert result.l4_band == pytest.approx(1.81, abs=0.02)
    assert result.l4_offset == 0.0
    assert result.granule == pytest.approx(2.28, abs=0.02)
    assert result.l23_l1 == pytest.approx(1.71, abs=0.02)
    assert result.variance_explained == pytest.approx(0.974, abs=0.005)
    assert result.edge_alignment == pytest.approx(6.87, abs=0.05)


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


def test_align_directory_that_is_not_there_is_refused(
    groups: StructureGroups, tmp_path: Path
) -> None:
    aligned = syn.write_labels(tmp_path / "aligned", {"s1": 0})

    with pytest.raises(NotADirectoryError, match="not a directory: .*nowhere"):
        evaluate_align(tmp_path / "nowhere", groups)
    for argument in ("images_dir", "ground_truth_dir", "tissue_masks_dir", "compare_dir"):
        with pytest.raises(NotADirectoryError, match="nowhere"):
            evaluate_align(aligned, groups, **{argument: tmp_path / "nowhere"})


@pytest.fixture
def config(tmp_path: Path) -> str:
    """A configuration whose home directory is empty; the commands read nothing from it."""
    path = tmp_path / "config.json"
    BelljarConfig(home_dir=tmp_path / "home").save(path)
    return str(path)


class TestEvaluateAlign:
    def test_run_with_reports_is_printed_and_written_with_the_atlas_of_the_settings(
        self,
        synthetic_align_run: world.Run,
        config: str,
        tmp_path: Path,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        output = tmp_path / "scores"

        code = main(
            [
                "--config",
                config,
                "evaluate",
                "align",
                "--align-dir",
                str(synthetic_align_run.output_dir),
                "--output",
                str(output),
            ]
        )

        assert code == 0
        printed = capsys.readouterr().out
        lines = printed.splitlines()
        assert [line.split()[0] for line in lines[1:4]] == sorted(world.ALIGNED)
        assert "3 sections scored inside tissue_reference_mask: 3 from their reports" in printed
        assert sorted(path.name for path in output.iterdir()) == ["sections.csv", "summary.json"]
        with open(output / "sections.csv", newline="", encoding="utf-8") as file:
            header, *rows = list(csv.reader(file))
        assert header == list(SECTION_COLUMNS) and len(rows) == len(world.ALIGNED)
        summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
        assert summary["sections"]["scored"] == len(world.ALIGNED)
        assert summary["align_dir"] == str(synthetic_align_run.output_dir)
        assert not (tmp_path / "home").exists()


class TestEvaluateCount:
    COUNT_TABLE = (
        "section,region_id,acronym,name,parent_acronym,depth,is_leaf,channel,count,area_px,"
        "area_um2,density_per_mm2\n"
        "s1,453,SS,Somatosensory,,1,true,0,5,900,380.25,13149.2\n"
        "s1,500,MO,Somatomotor,,1,true,0,3,400,169,17751.5\n"
        "s1,0,outside,Outside tissue,,,,0,7,100,42.25,165680\n"
    )

    @pytest.fixture
    def counts(self, tmp_path: Path) -> Path:
        path = tmp_path / "count_results.csv"
        path.write_text(self.COUNT_TABLE, encoding="utf-8")
        return path

    def test_counts_are_compared_printed_and_written(
        self, counts: Path, config: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        hand_counts = tmp_path / "hand.csv"
        hand_counts.write_text("Region Acronym,Count\nSS,4\nVIS,2\n", encoding="utf-8")

        code = main(
            [
                "--config",
                config,
                "evaluate",
                "count",
                "--counts",
                str(counts),
                "--hand-counts",
                str(hand_counts),
                "--output",
                str(tmp_path / "scores"),
            ]
        )

        assert code == 0
        printed = capsys.readouterr().out.splitlines()
        assert printed[1].split()[-4:] == ["5", "4", "1", "25.0%"]
        assert printed[-3:] == [
            "1 regions in both files",
            "only in the counts: MO (3)",
            "only in the hand counts: VIS (2)",
        ]
        with open(tmp_path / "scores" / "count_comparison.csv", newline="") as file:
            rows = list(csv.reader(file))
        assert [row[0] for row in rows] == ["Region Acronym", "SS", "MO", "VIS", "Total"]
        assert [row[-2] for row in rows[1:4]] == ["both", "counts", "hand counts"]
