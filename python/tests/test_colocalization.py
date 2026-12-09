"""Cells of two channels that are the same cell, under each of the three rules."""

from __future__ import annotations

import time
from typing import TYPE_CHECKING, get_args

import numpy as np
import pytest

from belljar.detection.colocalization import as_boxes, colocalized
from belljar.pipeline.params import COLOCALIZATION_THRESHOLDS, ColocalizationMethod

if TYPE_CHECKING:
    from numpy.typing import NDArray

METHODS: tuple[ColocalizationMethod, ...] = get_args(ColocalizationMethod)


def _box(x: float, y: float, half: float = 2.0) -> list[float]:
    return [x - half, y - half, x + half, y + half]


def _found(
    a: list[list[float]],
    b: list[list[float]],
    method: ColocalizationMethod,
    threshold: float | None = None,
    pixel_size_um: float = 1.0,
) -> list[bool]:
    if threshold is None:
        threshold = COLOCALIZATION_THRESHOLDS.get(method)
    return colocalized(as_boxes(a), as_boxes(b), method, threshold, pixel_size_um).tolist()


def _iou(a: list[float], b: list[float]) -> float:
    """The overlap of two boxes over the area both cover, as earlier versions computed it."""
    overlap = max(0.0, min(a[2], b[2]) - max(a[0], b[0]) + 1) * max(
        0.0, min(a[3], b[3]) - max(a[1], b[1]) + 1
    )
    area_a = (a[2] - a[0] + 1) * (a[3] - a[1] + 1)
    area_b = (b[2] - b[0] + 1) * (b[3] - b[1] + 1)
    return overlap / (area_a + area_b - overlap)


def _centre(box: list[float]) -> tuple[float, float]:
    return (box[0] + box[2]) / 2, (box[1] + box[3]) / 2


def _holds(point: tuple[float, float], box: list[float]) -> bool:
    return box[0] <= point[0] <= box[2] and box[1] <= point[1] <= box[3]


# One cell of B sits 1 pixel from the first cell of A and one 3 pixels from the second; the
# third cell of each channel has nothing near it.
CHANNEL_A = [_box(10, 10), _box(50, 50), _box(100, 100)]
CHANNEL_B = [_box(11, 10), _box(53, 50), _box(200, 200)]


class TestCentroidDistance:
    def test_cells_with_a_centre_within_the_threshold_are_found(self) -> None:
        assert _found(CHANNEL_A, CHANNEL_B, "centroid_distance") == [True, True, False]

    def test_threshold_is_in_micrometres(self) -> None:
        at_5_um_per_pixel = _found(CHANNEL_A, CHANNEL_B, "centroid_distance", pixel_size_um=5.0)

        assert at_5_um_per_pixel == [True, False, False]

    def test_centre_at_the_threshold_exactly_is_within_it(self) -> None:
        assert _found([_box(0, 0)], [_box(3, 4)], "centroid_distance", threshold=5.0) == [True]
        assert _found([_box(0, 0)], [_box(3, 4)], "centroid_distance", threshold=4.99) == [False]

    def test_several_cells_may_share_one_cell_of_the_other_channel(self) -> None:
        crowded = [_box(10, 10), _box(12, 10), _box(10, 13)]

        assert _found(crowded, [_box(11, 11)], "centroid_distance") == [True, True, True]
        assert _found([_box(11, 11)], crowded, "centroid_distance") == [True]


class TestCentroidInBox:
    def test_cell_is_found_when_the_centre_of_either_lies_in_the_box_of_the_other(self) -> None:
        assert _found(CHANNEL_A, CHANNEL_B, "centroid_in_box") == [True, False, False]

    def test_small_cell_in_the_corner_of_a_large_one_is_found_from_both_sides(self) -> None:
        large, small = [0.0, 0.0, 100.0, 100.0], _box(90, 90)

        assert not _holds(_centre(large), small)
        assert _found([large], [small], "centroid_in_box") == [True]
        assert _found([small], [large], "centroid_in_box") == [True]

    def test_centre_on_the_edge_of_a_box_is_in_it(self) -> None:
        assert _found([_box(10, 10)], [_box(12, 10)], "centroid_in_box") == [True]
        assert _found([_box(10, 10)], [_box(12.5, 10)], "centroid_in_box") == [False]


class TestIoU:
    def test_cells_whose_boxes_overlap_above_the_threshold_are_found(self) -> None:
        assert _iou(CHANNEL_A[0], CHANNEL_B[0]) == pytest.approx(20 / 30)
        assert _iou(CHANNEL_A[1], CHANNEL_B[1]) == pytest.approx(10 / 40)

        assert _found(CHANNEL_A, CHANNEL_B, "iou") == [True, False, False]
        assert _found(CHANNEL_A, CHANNEL_B, "iou", threshold=0.2) == [True, True, False]

    def test_overlap_at_the_threshold_exactly_is_not_above_it(self) -> None:
        assert _found(CHANNEL_A[1:2], CHANNEL_B[1:2], "iou", threshold=0.25) == [False]

    def test_low_threshold_reaches_boxes_of_very_different_sizes(self) -> None:
        large, small = [0.0, 0.0, 99.0, 9.0], [90.0, 0.0, 99.0, 9.0]

        assert _iou(large, small) == pytest.approx(0.1)
        assert _found([large], [small], "iou", threshold=0.05) == [True]
        assert _found([small], [large], "iou", threshold=0.05) == [True]


class TestEveryMethod:
    @pytest.mark.parametrize("method", METHODS)
    def test_every_pair_of_overlapping_cells_is_found(self, method: ColocalizationMethod) -> None:
        a = [_box(40.0 * column, 40.0 * row, half=6) for row in range(8) for column in range(8)]
        b = [_box(x + 2, y + 1, half=6) for (x, y) in map(_centre, a)]
        apart = [_box(x + 20, y + 20, half=6) for (x, y) in map(_centre, a)]

        assert all(_found(a, b, method))
        assert not any(_found(a, apart, method))

    @pytest.mark.parametrize("method", METHODS)
    def test_channel_without_cells_has_nothing_found(self, method: ColocalizationMethod) -> None:
        assert _found(CHANNEL_A, [], method) == [False, False, False]
        assert _found([], CHANNEL_B, method) == []

    def test_result_is_that_of_comparing_every_cell_with_every_other(self) -> None:
        rng = np.random.default_rng(7)

        def boxes(number: int) -> list[list[float]]:
            corner = rng.uniform(0, 400, size=(number, 2))
            size = rng.uniform(1, 40, size=(number, 2))
            return np.hstack([corner, corner + size]).round(1).tolist()

        a, b = boxes(300), boxes(300)
        pixel_size_um = 0.5

        def expected(rule) -> list[bool]:
            return [any(rule(one, other) for other in b) for one in a]

        def near(one: list[float], other: list[float]) -> bool:
            (x, y), (u, v) = _centre(one), _centre(other)
            return float(np.hypot(x - u, y - v)) * pixel_size_um <= 10.0

        def in_box(one: list[float], other: list[float]) -> bool:
            return _holds(_centre(one), other) or _holds(_centre(other), one)

        assert _found(a, b, "centroid_distance", pixel_size_um=pixel_size_um) == expected(near)
        assert _found(a, b, "centroid_in_box") == expected(in_box)
        for threshold in (0.05, 0.3, 0.5, 0.9):
            assert _found(a, b, "iou", threshold=threshold) == expected(
                lambda one, other, threshold=threshold: _iou(one, other) > threshold
            )


class TestSpeed:
    @staticmethod
    def _grid(shift: float) -> NDArray[np.float64]:
        """10,000 cells on a grid of 100 by 100, 30 pixels apart, each 12 pixels wide."""
        columns, rows = np.meshgrid(np.arange(100.0), np.arange(100.0))
        centres = np.stack([columns.ravel(), rows.ravel()], axis=1) * 30.0 + shift
        return np.hstack([centres - 6.0, centres + 6.0])

    @pytest.mark.parametrize("method", METHODS)
    def test_ten_thousand_cells_against_ten_thousand_take_seconds_at_most(
        self, method: ColocalizationMethod
    ) -> None:
        # The cells are laid out by arithmetic and the bound is some hundred times what
        # the call takes, so that a loaded machine does not fail the test.
        a, b = self._grid(0.0), self._grid(2.0)

        started = time.perf_counter()
        found = colocalized(a, b, method, COLOCALIZATION_THRESHOLDS.get(method), 1.0)
        elapsed = time.perf_counter() - started

        assert found.all() and found.shape == (10_000,)
        assert elapsed < 5.0
