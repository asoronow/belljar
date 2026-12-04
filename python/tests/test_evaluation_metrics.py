"""Tests for the measures against hand-drawn labels and the paired comparison."""

from __future__ import annotations

import math

import numpy as np
import pytest

from belljar.evaluation import metrics
from belljar.evaluation.metrics import (
    BRAIN_OUTLINE,
    LAYER_INTERFACES,
    boundary_amplitude,
    compare_paired,
    dice_per_structure,
    hausdorff95_per_structure,
    jaggedness,
    layer_accuracy,
    layer_boundary_distances,
    layer_code_map,
    mean_dice,
    mean_layer_dice,
    waviness,
)
from belljar.evaluation.structures import DICE_GROUP_ROOTS, LAYER_NAMES, StructureGroups
from tests import evaluation_synthetic as syn


@pytest.fixture(scope="module")
def groups() -> StructureGroups:
    return StructureGroups.from_structure_map(syn.synthetic_structure_map())


class TestDicePerStructure:
    def test_lists_groups_then_layers_then_outline(self, groups: StructureGroups) -> None:
        labels = syn.cortex_labels()
        table = dice_per_structure(labels, labels, groups)
        assert list(table) == [*DICE_GROUP_ROOTS, *LAYER_NAMES, BRAIN_OUTLINE]
        assert len(table) == 16

    def test_identical_labels_score_one_where_the_structure_exists(
        self, groups: StructureGroups
    ) -> None:
        labels = syn.cortex_labels()
        table = dice_per_structure(labels, labels, groups)
        present = [
            "Isocortex",
            "Hippocampal formation",
            "Dentate gyrus",
            "Striatum",
            "Fiber tracts",
            *LAYER_NAMES,
            BRAIN_OUTLINE,
        ]
        for name in present:
            assert table[name] == 1.0
        for name in ("Ammon's horn", "Thalamus", "Hypothalamus", "Midbrain", "Ventricles"):
            assert table[name] is None

    def test_shifted_labels_give_the_analytic_overlap(self, groups: StructureGroups) -> None:
        shift = 10
        table = dice_per_structure(syn.cortex_labels(shift), syn.cortex_labels(), groups)
        # A band of height h moved by s rows keeps h - s rows in common: Dice = (h - s) / h.
        assert table["Isocortex"] == pytest.approx((160 - shift) / 160)
        assert table["Ctx layer 1"] == pytest.approx((20 - shift) / 20)
        assert table["Ctx layer 2/3"] == pytest.approx((40 - shift) / 40)
        assert table["Ctx layer 4"] == pytest.approx((20 - shift) / 20)
        assert table["Ctx layer 5"] == pytest.approx((40 - shift) / 40)
        assert table["Ctx layer 6"] == pytest.approx((40 - shift) / 40)
        assert table["Fiber tracts"] == pytest.approx((20 - shift) / 20)
        assert table["Dentate gyrus"] == pytest.approx((40 - shift) / 40)
        labelled_rows = syn.HEIGHT - syn.PIA_ROW
        assert table[BRAIN_OUTLINE] == pytest.approx(
            2 * (labelled_rows - shift) / (2 * labelled_rows - shift)
        )

    def test_structures_small_in_the_reference_are_skipped(self, groups: StructureGroups) -> None:
        reference = np.zeros((100, 100), dtype=np.uint32)
        reference[10:20, 10:39] = syn.CA1
        reference[50:90] = syn.CAUDOPUTAMEN
        assert int((reference == syn.CA1).sum()) == 290

        table = dice_per_structure(reference, reference, groups)
        assert table["Ammon's horn"] is None
        assert table["Striatum"] == 1.0

        table = dice_per_structure(reference, reference, groups, min_px=290)
        assert table["Ammon's horn"] == 1.0

    def test_unlabelled_images_have_no_outline_score(self, groups: StructureGroups) -> None:
        empty = np.zeros((20, 20), dtype=np.uint32)
        assert dice_per_structure(empty, empty, groups)[BRAIN_OUTLINE] is None

    def test_means_skip_missing_structures(self) -> None:
        table: dict[str, float | None] = dict.fromkeys(DICE_GROUP_ROOTS)
        table.update(dict.fromkeys(LAYER_NAMES))
        table[BRAIN_OUTLINE] = 1.0
        table["Isocortex"] = 0.8
        table["Ctx layer 1"] = 0.5
        table["Ctx layer 4"] = 0.3
        assert mean_dice(table) == pytest.approx((1.0 + 0.8 + 0.5 + 0.3) / 4)
        assert mean_layer_dice(table) == pytest.approx(0.4)

    def test_means_are_none_when_nothing_was_scored(self) -> None:
        table: dict[str, float | None] = dict.fromkeys([*LAYER_NAMES, BRAIN_OUTLINE])
        assert mean_dice(table) is None
        assert mean_layer_dice(table) is None


def _rectangle(left: int, width: int = 40, label: int = syn.CAUDOPUTAMEN) -> np.ndarray:
    """A structure 120 rows high and ``width`` columns wide, clear of the image edge."""
    labels = np.zeros((160, 160), dtype=np.uint32)
    labels[20:140, left : left + width] = label
    return labels


class TestHausdorff95PerStructure:
    def test_lists_the_structures_of_the_dice_table_in_its_order(
        self, groups: StructureGroups
    ) -> None:
        labels = syn.cortex_labels()
        table = hausdorff95_per_structure(labels, labels, groups)
        assert list(table) == list(dice_per_structure(labels, labels, groups))

    def test_identical_labels_are_at_distance_zero(self, groups: StructureGroups) -> None:
        labels = syn.cortex_labels()
        table = hausdorff95_per_structure(labels, labels, groups)
        present = [
            "Isocortex",
            "Hippocampal formation",
            "Dentate gyrus",
            "Striatum",
            "Fiber tracts",
            *LAYER_NAMES,
            BRAIN_OUTLINE,
        ]
        for name in present:
            assert table[name] == 0.0
        for name in ("Ammon's horn", "Thalamus", "Hypothalamus", "Midbrain", "Ventricles"):
            assert table[name] is None

    @pytest.mark.parametrize("shift", [1, 5, 12])
    def test_rectangle_moved_sideways_is_as_far_as_it_moved(
        self, shift: int, groups: StructureGroups
    ) -> None:
        # Both long sides move by the shift and no boundary pixel ends up further off, so
        # more than a twentieth of the boundary is at exactly the shift, either way.
        table = hausdorff95_per_structure(_rectangle(20 + shift), _rectangle(20), groups)

        assert table["Striatum"] == pytest.approx(shift)
        assert table[BRAIN_OUTLINE] == pytest.approx(shift)
        assert table["Isocortex"] is None

    def test_larger_of_the_two_directions_is_reported_whichever_image_comes_first(
        self, groups: StructureGroups
    ) -> None:
        reference = _rectangle(20)
        # A second piece whose far side lies 50 columns from the rectangle. Every boundary
        # pixel of the rectangle has one of the other image on it; not the other way round.
        with_a_second_piece = reference | _rectangle(100, width=10)

        forwards = hausdorff95_per_structure(with_a_second_piece, reference, groups)
        backwards = hausdorff95_per_structure(reference, with_a_second_piece, groups)

        assert forwards["Striatum"] == pytest.approx(50.0)
        assert backwards["Striatum"] == pytest.approx(50.0)

    @pytest.mark.parametrize(
        ("bar_rows", "expected"),
        [(10, 5.0), (40, 30.0)],
        ids=["under a twentieth of the boundary", "over a twentieth of the boundary"],
    )
    def test_far_piece_sets_the_distance_only_as_more_than_a_twentieth_of_the_boundary(
        self, bar_rows: int, expected: float, groups: StructureGroups
    ) -> None:
        reference = _rectangle(20)
        # The rectangle moved 5 columns has 316 boundary pixels, each within 5 of the other
        # image. The bar, one column wide, lies 30 columns from the nearest boundary pixel of
        # the other image and is boundary throughout: 10 of 326 pixels, or 40 of 356.
        predicted = _rectangle(25)
        predicted[60 : 60 + bar_rows, 89] = syn.CAUDOPUTAMEN

        table = hausdorff95_per_structure(predicted, reference, groups)

        assert table["Striatum"] == pytest.approx(expected)
        assert hausdorff95_per_structure(reference, predicted, groups)["Striatum"] == (
            pytest.approx(expected)
        )

    def test_distances_are_euclidean_to_the_last_digit(self, groups: StructureGroups) -> None:
        predicted = np.zeros((40, 40), dtype=np.uint32)
        reference = np.zeros((40, 40), dtype=np.uint32)
        predicted[13, 17] = syn.CAUDOPUTAMEN
        reference[10, 10] = syn.CAUDOPUTAMEN

        table = hausdorff95_per_structure(predicted, reference, groups, min_px=1)

        assert table["Striatum"] == pytest.approx(math.sqrt(3**2 + 7**2), abs=1e-12)

    def test_structure_too_small_in_either_image_is_not_scored(
        self, groups: StructureGroups
    ) -> None:
        small = np.zeros((100, 100), dtype=np.uint32)
        small[10:20, 10:39] = syn.CA1
        large = np.zeros((100, 100), dtype=np.uint32)
        large[10:40, 10:39] = syn.CA1
        assert int((small == syn.CA1).sum()) == 290

        assert hausdorff95_per_structure(small, large, groups)["Ammon's horn"] is None
        assert hausdorff95_per_structure(large, small, groups)["Ammon's horn"] is None
        assert hausdorff95_per_structure(large, small, groups, min_px=290)[
            "Ammon's horn"
        ] == pytest.approx(20.0)

    def test_structure_that_fills_an_image_has_no_boundary_to_measure(
        self, groups: StructureGroups
    ) -> None:
        everywhere = np.full((60, 60), syn.CAUDOPUTAMEN, dtype=np.uint32)

        table = hausdorff95_per_structure(everywhere, _rectangle(20)[:60, :60], groups)

        assert table["Striatum"] is None
        assert table[BRAIN_OUTLINE] is None


class TestLayerCodeMap:
    def test_codes_layers_from_the_pia_down(self, groups: StructureGroups) -> None:
        codes = layer_code_map(syn.cortex_labels(), groups)
        assert codes.dtype == np.uint8
        column = codes[:, 0]
        assert column[10] == 0
        assert column[30] == 1
        assert column[60] == 2
        assert column[90] == 3
        assert column[120] == 4
        assert column[160] == 5
        assert column[190] == 6
        assert codes[250, 100] == 6


class TestLayerAccuracy:
    def test_identical_labels(self, groups: StructureGroups) -> None:
        labels = syn.cortex_labels()
        assert layer_accuracy(labels, labels, groups) == 1.0

    def test_shifted_labels_give_the_share_of_rows_still_in_their_layer(
        self, groups: StructureGroups
    ) -> None:
        accuracy = layer_accuracy(syn.cortex_labels(10), syn.cortex_labels(), groups)
        # Of each layer's rows, all but the first 10 keep their layer: 10 + 30 + 10 + 30 + 30.
        assert accuracy == pytest.approx(110 / 160)

    def test_none_without_cortex_in_the_reference(self, groups: StructureGroups) -> None:
        reference = np.full((30, 30), syn.CAUDOPUTAMEN, dtype=np.uint32)
        assert layer_accuracy(syn.cortex_labels()[:30, :30], reference, groups) is None


class TestLayerBoundaryDistances:
    @pytest.mark.parametrize("shift", [1, 3, 5, 9])
    def test_boundary_moved_by_k_pixels(self, shift: int, groups: StructureGroups) -> None:
        result = layer_boundary_distances(syn.cortex_labels(shift), syn.cortex_labels(), groups)

        assert result.unit == "px"
        assert list(result.interfaces) == list(LAYER_INTERFACES)
        # An interface is the two rows that touch across it. Moved by k rows, each of
        # its rows is k from one row of the other interface and k - 1 from the nearer one,
        # so half of all distances are k and half are k - 1.
        for summary in result.interfaces.values():
            assert summary.median == pytest.approx(shift - 0.5)
            assert summary.mean == pytest.approx(shift - 0.5)
            assert summary.p95 == pytest.approx(shift)
            assert summary.within_50um is None
        assert result.pooled is not None
        assert result.pooled.median == pytest.approx(shift - 0.5)
        assert result.mean_of_medians == pytest.approx(shift - 0.5)

    def test_identical_labels_are_at_distance_zero(self, groups: StructureGroups) -> None:
        labels = syn.cortex_labels()
        result = layer_boundary_distances(labels, labels, groups)
        assert all(summary.median == 0.0 for summary in result.interfaces.values())
        assert all(summary.p95 == 0.0 for summary in result.interfaces.values())

    def test_micrometres_scale_the_distances(self, groups: StructureGroups) -> None:
        predicted, reference = syn.cortex_labels(3), syn.cortex_labels()
        result = layer_boundary_distances(predicted, reference, groups, um_per_px=20.0)

        assert result.unit == "um"
        first = result.interfaces[LAYER_INTERFACES[0]]
        assert first.median == pytest.approx(50.0)
        assert first.p95 == pytest.approx(60.0)
        # Distances are 40 um and 60 um in equal number.
        assert first.within_50um == pytest.approx(0.5)
        assert result.pooled is not None
        assert result.pooled.within_50um == pytest.approx(0.5)

        near = layer_boundary_distances(predicted, reference, groups, um_per_px=10.0)
        assert near.interfaces[LAYER_INTERFACES[0]].within_50um == 1.0

    def test_interfaces_missing_from_either_image_are_left_out(
        self, groups: StructureGroups
    ) -> None:
        reference = syn.cortex_labels()
        predicted = syn.cortex_labels(2)
        predicted[predicted == syn.SS_L4] = syn.SS_L5
        result = layer_boundary_distances(predicted, reference, groups)
        assert list(result.interfaces) == ["L1 | L2/3", "L5 | L6", "L6 | white matter"]

    def test_nothing_measurable(self, groups: StructureGroups) -> None:
        blank = np.zeros((40, 40), dtype=np.uint32)
        result = layer_boundary_distances(blank, blank, groups)
        assert result.interfaces == {}
        assert result.pooled is None
        assert result.mean_of_medians is None


def _toothed_labels(tooth: int) -> np.ndarray:
    """Synthetic cortex whose layer 4 | layer 5 boundary is a square wave ``tooth`` px high."""
    labels = syn.cortex_labels()
    boundary = 100
    columns = (np.arange(syn.WIDTH) // tooth) % 2 == 0
    labels[boundary : boundary + tooth, columns] = syn.SS_L4
    return labels


def _wavy_labels(amplitude: float, period: float, boundary: int = 100) -> np.ndarray:
    """Synthetic cortex with one layer boundary bent into a sine wave.

    ``boundary`` is the resting row of the bent boundary: 100 is layer 4 | layer 5 and
    80 is layer 2/3 | layer 4.
    """
    above, below = {100: (syn.SS_L4, syn.SS_L5), 80: (syn.SS_L23, syn.SS_L4)}[boundary]
    labels = syn.cortex_labels()
    rows = np.arange(syn.HEIGHT)[:, None]
    wave = boundary + np.round(amplitude * np.sin(2 * np.pi * np.arange(syn.WIDTH) / period))
    in_layers = (rows >= boundary - 20) & (rows < boundary + 20)
    labels[in_layers & (rows < wave)] = above
    labels[in_layers & (rows >= wave)] = below
    return labels


class TestBoundaryAmplitude:
    def test_straight_edges_have_none(self) -> None:
        mask = np.zeros((100, 100), dtype=bool)
        mask[:50] = True
        assert boundary_amplitude(mask, sigma=3.0) == 0.0

    def test_small_masks_are_not_measured(self) -> None:
        mask = np.zeros((100, 100), dtype=bool)
        mask[:3] = True
        assert boundary_amplitude(mask, sigma=3.0) is None


class TestJaggedness:
    def test_zero_for_straight_layer_boundaries(self, groups: StructureGroups) -> None:
        assert jaggedness(syn.cortex_labels(), groups) == 0.0

    def test_grows_with_the_size_of_the_teeth(self, groups: StructureGroups) -> None:
        fine = jaggedness(_toothed_labels(2), groups)
        coarse = jaggedness(_toothed_labels(4), groups)
        assert fine is not None
        assert coarse is not None
        assert 0.05 < fine < coarse

    def test_none_without_cortical_layers(self, groups: StructureGroups) -> None:
        labels = np.full((60, 60), syn.CAUDOPUTAMEN, dtype=np.uint32)
        assert jaggedness(labels, groups) is None


class TestWaviness:
    def test_near_zero_for_straight_layer_boundaries(self, groups: StructureGroups) -> None:
        flat = waviness(syn.cortex_labels(), groups)
        assert flat is not None
        assert flat < 0.2

    def test_reads_the_depth_spread_of_a_wavy_boundary(self, groups: StructureGroups) -> None:
        amplitude = 6.0
        wavy = waviness(_wavy_labels(amplitude, period=60.0), groups)
        assert wavy is not None
        # One interface of four waves; a sine of amplitude A has standard deviation A / sqrt(2).
        expected = amplitude / math.sqrt(2) / 4
        assert wavy == pytest.approx(expected, rel=0.25)

    def test_none_without_enough_cortex(self, groups: StructureGroups) -> None:
        labels = np.full((60, 60), syn.CAUDOPUTAMEN, dtype=np.uint32)
        assert waviness(labels, groups) is None

    def test_an_interface_in_scattered_fragments_is_skipped(self, groups: StructureGroups) -> None:
        # Layers 5 and 6 survive only in 12 px columns 80 px apart, so the two deepest
        # interfaces have over 100 pixels in total but never 31 of them inside one window.
        labels = np.tile(_wavy_labels(amplitude=6.0, period=60.0, boundary=80), (1, 3))
        columns = (np.arange(labels.shape[1]) - 20) % 80 < 12
        deep = np.isin(labels, [syn.SS_L5, syn.SS_L6A])
        labels[deep & ~columns] = syn.CORPUS_CALLOSUM

        fragmented = waviness(labels, groups)
        intact = waviness(_wavy_labels(amplitude=6.0, period=60.0, boundary=80), groups)

        assert fragmented is not None
        assert intact is not None
        # Two interfaces are left, one of them wavy, where the intact cortex has four. The
        # reading is only roughly doubled because the white matter border, and with it
        # the depth scale, now exists around the columns alone.
        assert fragmented == pytest.approx(2 * intact, rel=0.25)


class TestComparePaired:
    def test_hand_computed_case(self) -> None:
        b = [0.50, 0.60, 0.70, 0.80, 0.90, 1.00]
        a = [0.51, 0.62, 0.73, 0.84, 0.95, 1.06]
        result = compare_paired(a, b)

        assert result.n == 6
        assert result.mean_a == pytest.approx(0.785)
        assert result.mean_b == pytest.approx(0.75)
        assert result.a_wins == 6
        # Six differences of one sign: only 2 of the 2**6 sign patterns are as extreme.
        assert result.p_value == pytest.approx(2 / 64)

    def test_mixed_signs(self) -> None:
        a = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 0.0]
        b = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 7.0]
        result = compare_paired(a, b)

        assert result.n == 7
        assert result.a_wins == 6
        # The one negative difference has rank 7; 19 of the 2**7 subsets of ranks 1..7
        # sum to 7 or less.
        assert result.p_value == pytest.approx(2 * 19 / 128)

    def test_lower_is_better_flips_the_winner(self) -> None:
        a = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 0.0]
        b = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 7.0]
        result = compare_paired(a, b, higher_is_better=False)
        assert result.a_wins == 1
        assert result.p_value == pytest.approx(2 * 19 / 128)

    def test_missing_values_drop_the_pair(self) -> None:
        a = [1.0, None, 3.0, float("nan"), 5.0]
        b = [0.5, 2.0, None, 4.0, 6.0]
        result = compare_paired(a, b)

        assert result.n == 2
        assert result.mean_a == pytest.approx(3.0)
        assert result.mean_b == pytest.approx(3.25)
        assert result.a_wins == 1
        assert result.p_value is None

    def test_no_p_value_below_six_pairs(self) -> None:
        result = compare_paired([2.0] * 5, [1.0] * 5)
        assert result.n == 5
        assert result.a_wins == 5
        assert result.p_value is None

    def test_no_p_value_when_every_difference_is_zero(self) -> None:
        values = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7]
        result = compare_paired(values, values)
        assert result.n == 7
        assert result.a_wins == 0
        assert result.p_value is None

    def test_no_pairs_left(self) -> None:
        result = compare_paired([None, 1.0], [1.0, None])
        assert result.n == 0
        assert result.mean_a is None
        assert result.mean_b is None
        assert result.a_wins == 0
        assert result.p_value is None

    def test_unequal_lengths_are_rejected(self) -> None:
        with pytest.raises(ValueError, match="length"):
            compare_paired([1.0, 2.0], [1.0])


class TestBootstrapIntervalOfTheDifference:
    def test_constant_difference_gives_an_interval_collapsed_on_it(self) -> None:
        b = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]
        a = [value + 0.5 for value in b]

        result = compare_paired(a, b)

        assert result.difference_low == 0.5 and result.difference_high == 0.5

    def test_interval_is_of_the_first_run_less_the_second_whichever_way_is_better(self) -> None:
        b = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]
        a = [value + 0.5 for value in b]

        lower_is_better = compare_paired(a, b, higher_is_better=False)
        swapped = compare_paired(b, a)

        assert (lower_is_better.difference_low, lower_is_better.difference_high) == (0.5, 0.5)
        assert lower_is_better.a_wins == 0
        assert (swapped.difference_low, swapped.difference_high) == (-0.5, -0.5)

    def test_differences_that_cancel_out_give_an_interval_on_both_sides_of_zero(self) -> None:
        a = [1.0, 3.0, 1.0, 4.0, 1.0, 5.0, 2.0, 2.0]
        b = [2.0, 2.0, 3.0, 2.0, 4.0, 2.0, 2.0, 2.0]
        assert sum(a) == sum(b)

        result = compare_paired(a, b)

        assert result.difference_low is not None and result.difference_high is not None
        assert result.difference_low < 0 < result.difference_high
        # The mean difference of eight pairs cannot leave the range of the differences.
        assert result.difference_low >= -3.0 and result.difference_high <= 3.0

    def test_interval_holds_the_mean_difference_and_narrows_with_more_pairs(self) -> None:
        rng = np.random.default_rng(7)
        few = rng.normal(0.3, 1.0, size=12)
        many = rng.normal(0.3, 1.0, size=300)

        narrow = compare_paired(many, np.zeros(300))
        wide = compare_paired(few, np.zeros(12))

        assert narrow.difference_low is not None and narrow.difference_high is not None
        assert wide.difference_low is not None and wide.difference_high is not None
        assert narrow.difference_low < many.mean() < narrow.difference_high
        assert wide.difference_low < few.mean() < wide.difference_high
        # The standard error of the mean of 300 draws of unit spread is 0.058: the interval
        # is about 1.96 of it either way.
        assert narrow.difference_high - narrow.difference_low == pytest.approx(
            2 * 1.96 * many.std(ddof=1) / np.sqrt(300), rel=0.1
        )
        assert narrow.difference_high - narrow.difference_low < (
            wide.difference_high - wide.difference_low
        )

    def test_same_pairs_give_the_same_interval_every_time(self) -> None:
        rng = np.random.default_rng(11)
        a, b = rng.normal(size=20), rng.normal(size=20)

        first, second = compare_paired(a, b), compare_paired(a, b)

        assert first.difference_low == second.difference_low
        assert first.difference_high == second.difference_high
        assert first == second

    def test_no_interval_below_six_pairs(self) -> None:
        five = compare_paired([2.0] * 5, [1.0] * 5)
        six = compare_paired([2.0] * 6, [1.0] * 6)
        none = compare_paired([None, 1.0], [1.0, None])

        assert five.difference_low is None and five.difference_high is None
        assert (six.difference_low, six.difference_high) == (1.0, 1.0)
        assert none.difference_low is None and none.difference_high is None

    def test_pairs_without_a_value_are_left_out_of_the_draws(self) -> None:
        a = [1.5, None, 2.5, 3.5, float("nan"), 4.5, 5.5, 6.5]
        b = [1.0, 9.0, 2.0, 3.0, 9.0, 4.0, 5.0, 6.0]

        result = compare_paired(a, b)

        assert result.n == 6
        assert (result.difference_low, result.difference_high) == (0.5, 0.5)

    def test_number_of_draws_the_level_and_the_seed_are_named(self) -> None:
        assert metrics.BOOTSTRAP_RESAMPLES == 10_000
        assert metrics.BOOTSTRAP_CONFIDENCE == 0.95
        assert metrics.BOOTSTRAP_SEED == 0
        assert metrics.MIN_PAIRS_FOR_STATISTICS == 6


class TestLargeStructureIds:
    """Real atlases have ids far above 2**24; every metric must read them exactly."""

    def test_metrics_match_the_small_id_run(self, groups: StructureGroups) -> None:
        large_groups = StructureGroups.from_structure_map(syn.large_id_structure_map())
        small_predicted, small_reference = _toothed_labels(4), syn.cortex_labels(3)
        predicted = syn.large_id_labels(small_predicted)
        reference = syn.large_id_labels(small_reference)

        assert dice_per_structure(predicted, reference, large_groups) == dice_per_structure(
            small_predicted, small_reference, groups
        )
        assert layer_accuracy(predicted, reference, large_groups) == layer_accuracy(
            small_predicted, small_reference, groups
        )
        assert layer_boundary_distances(
            predicted, reference, large_groups
        ) == layer_boundary_distances(small_predicted, small_reference, groups)
        assert jaggedness(predicted, large_groups) == jaggedness(small_predicted, groups)
        assert waviness(predicted, large_groups) == waviness(small_predicted, groups)
        assert np.array_equal(
            layer_code_map(predicted, large_groups), layer_code_map(small_predicted, groups)
        )


class TestSmallImages:
    def test_nothing_raises_on_a_20_px_image(self, groups: StructureGroups) -> None:
        labels = np.full((20, 20), syn.SS_L23, dtype=np.uint32)
        labels[:5] = syn.SS_L1
        labels[10:15] = syn.SS_L4
        labels[15:] = syn.SS_L5

        # Only the whole image, the cortex down to layer 5, reaches the 400 px a region needs.
        assert jaggedness(labels, groups) == 0.0
        assert waviness(labels, groups) is None
        assert layer_accuracy(labels, labels, groups) == 1.0
        distances = layer_boundary_distances(labels, labels, groups)
        assert distances.interfaces == {}
        assert distances.pooled is None
        table = dice_per_structure(labels, labels, groups)
        assert table["Ctx layer 1"] is None
        assert table["Isocortex"] == 1.0
        assert table[BRAIN_OUTLINE] == 1.0


class TestInputsAreLeftAlone:
    def test_metrics(self, groups: StructureGroups) -> None:
        predicted, reference = _toothed_labels(4), syn.cortex_labels(3)
        originals = (predicted.copy(), reference.copy())

        dice_per_structure(predicted, reference, groups)
        layer_accuracy(predicted, reference, groups)
        layer_boundary_distances(predicted, reference, groups, um_per_px=10.0)
        layer_code_map(predicted, groups)
        jaggedness(predicted, groups)
        waviness(predicted, groups)

        assert np.array_equal(predicted, originals[0])
        assert np.array_equal(reference, originals[1])

    def test_boundary_amplitude(self) -> None:
        mask = np.zeros((100, 100), dtype=bool)
        mask[:50, ::2] = True
        original = mask.copy()
        assert boundary_amplitude(mask, sigma=3.0) is not None
        assert np.array_equal(mask, original)
