"""The laminar step of the refinement on a flat synthetic cortex with layers of known depth.

The cortex is a slab: rows of empty slide, layer 1, four more layers and
white matter, each of its own brightness. A section is made from the atlas
image by reading it at a known shift along depth that is zero at both
surfaces of the cortex.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import cv2
import numpy as np
import pytest

from belljar.config import RefinementConfig
from belljar.registration.refine_laminar import CortexDepth, cortex_depth, laminar_residual

if TYPE_CHECKING:
    from numpy.typing import NDArray

SHAPE = (260, 360)
LAYER_1, LAYER_2_3, LAYER_4, LAYER_5, LAYER_6, WHITE_MATTER = 11, 12, 13, 14, 15, 20
ROWS = {
    0: (0, 30),
    LAYER_1: (30, 50),
    LAYER_2_3: (50, 90),
    LAYER_4: (90, 110),
    LAYER_5: (110, 140),
    LAYER_6: (140, 170),
    WHITE_MATTER: (170, 260),
}
BRIGHTNESS = {
    0: 0,
    LAYER_1: 60,
    LAYER_2_3: 150,
    LAYER_4: 200,
    LAYER_5: 120,
    LAYER_6: 170,
    WHITE_MATTER: 70,
}
IDS: dict[str, Any] = {
    "isocortex_ids": np.array([LAYER_1, LAYER_2_3, LAYER_4, LAYER_5, LAYER_6]),
    "layer_1_ids": np.array([LAYER_1]),
    "layer_6_ids": np.array([LAYER_6]),
}

LAST_LAYER_1_ROW = ROWS[LAYER_1][1] - 1
FIRST_WHITE_MATTER_ROW = ROWS[WHITE_MATTER][0]
# From the last row of layer 1 to the first row of white matter.
THICKNESS = FIRST_WHITE_MATTER_ROW - LAST_LAYER_1_ROW
BELOW_LAYER_1 = slice(ROWS[LAYER_2_3][0], FIRST_WHITE_MATTER_ROW)
MIDDLE_ROW = 110
# Well inside the cortex: away from both surfaces and from the image sides.
CORE = (slice(60, 160), slice(30, 330))

SHIFT_PX = 5.0
EVERYWHERE = np.ones(SHAPE, bool)
SETTINGS = RefinementConfig(laminar_iterations=40)


def _slab() -> tuple[NDArray[np.uint8], NDArray[np.uint32]]:
    labels = np.zeros(SHAPE, np.uint32)
    grey = np.zeros(SHAPE, np.float32)
    for label_id, (first, stop) in ROWS.items():
        labels[first:stop] = label_id
        grey[first:stop] = BRIGHTNESS[label_id]
    return np.clip(cv2.GaussianBlur(grey, (0, 0), 2.0), 0, 255).astype(np.uint8), labels


def _depth_shift(amplitude: NDArray[np.float32]) -> NDArray[np.float32]:
    """A shift in pixels along depth, largest in the middle of the cortex and zero at its ends."""
    rows = np.mgrid[0 : SHAPE[0], 0 : SHAPE[1]][0]
    depth = np.clip((rows - LAST_LAYER_1_ROW) / THICKNESS, 0, 1)
    return (amplitude * np.sin(np.pi * depth)).astype(np.float32)


def _read_deeper(image: NDArray[np.uint8], shift: NDArray[np.float32]) -> NDArray[np.uint8]:
    """The image whose pixel shows what ``image`` shows ``shift`` pixels further down."""
    y, x = np.mgrid[0 : SHAPE[0], 0 : SHAPE[1]].astype(np.float32)
    return cv2.remap(image, x, y + shift, cv2.INTER_LINEAR)


@pytest.fixture(scope="module")
def atlas() -> NDArray[np.uint8]:
    return _slab()[0]


@pytest.fixture(scope="module")
def labels() -> NDArray[np.uint32]:
    return _slab()[1]


@pytest.fixture(scope="module")
def uniform_shift() -> NDArray[np.float32]:
    return _depth_shift(np.full(SHAPE, SHIFT_PX, np.float32))


@pytest.fixture(scope="module")
def residual(
    atlas: NDArray[np.uint8], labels: NDArray[np.uint32], uniform_shift: NDArray[np.float32]
) -> NDArray[np.float32]:
    tissue = _read_deeper(atlas, uniform_shift)
    return laminar_residual(tissue, atlas, labels, EVERYWHERE, settings=SETTINGS, **IDS)


class TestCortexDepth:
    @pytest.fixture(scope="class")
    def cortex(self, labels: NDArray[np.uint32]) -> CortexDepth:
        cortex = cortex_depth(labels, **IDS)
        assert cortex is not None
        return cortex

    def test_depth_runs_from_zero_in_layer_1_to_one_at_the_white_matter(
        self, cortex: CortexDepth
    ) -> None:
        column = cortex.depth[:, 100]

        assert cortex.depth.dtype == np.float32
        assert not column[slice(*ROWS[LAYER_1])].any()
        assert np.all(np.diff(column[LAST_LAYER_1_ROW : FIRST_WHITE_MATTER_ROW + 1]) > 0)
        assert column[MIDDLE_ROW] == pytest.approx((MIDDLE_ROW - LAST_LAYER_1_ROW) / THICKNESS)
        assert column[FIRST_WHITE_MATTER_ROW] == pytest.approx(1.0)

    def test_thickness_is_the_distance_between_the_two_surfaces(self, cortex: CortexDepth) -> None:
        assert cortex.thickness == pytest.approx(THICKNESS)

    def test_step_points_down_the_cortex_and_spans_it(self, cortex: CortexDepth) -> None:
        step = cortex.step[CORE]

        assert cortex.step.shape == (*SHAPE, 2)
        assert np.abs(step[..., 0]).max() < 1e-3
        np.testing.assert_allclose(step[..., 1], THICKNESS, rtol=0.01)

    def test_weight_is_one_inside_the_cortex_below_layer_1_and_zero_outside(
        self, cortex: CortexDepth, labels: NDArray[np.uint32]
    ) -> None:
        below_layer_1 = np.isin(labels, [LAYER_2_3, LAYER_4, LAYER_5, LAYER_6])

        assert not cortex.weight[~below_layer_1].any()
        np.testing.assert_allclose(cortex.weight[CORE], 1.0, atol=0.01)
        assert cortex.weight[below_layer_1].min() > 0.4

    def test_no_depth_where_the_surfaces_are_much_more_than_a_cortex_apart(
        self, labels: NDArray[np.uint32]
    ) -> None:
        # At the right the white matter is missing and layer 6 runs to the image edge.
        open_ended = labels.copy()
        open_ended[FIRST_WHITE_MATTER_ROW:, 300:] = LAYER_6

        cortex = cortex_depth(open_ended, **IDS)

        assert cortex is not None
        assert cortex.thickness == pytest.approx(THICKNESS)
        assert cortex.weight[250, 340] == 0
        assert cortex.weight[MIDDLE_ROW, 100] == pytest.approx(1.0, abs=0.01)

    @pytest.mark.parametrize(
        "changes",
        [
            {"layer_1_ids": np.array([], np.int64)},
            {"layer_6_ids": np.array([], np.int64)},
            {"isocortex_ids": np.array([], np.int64)},
            {"isocortex_ids": np.array([LAYER_1]), "layer_1_ids": np.array([LAYER_1])},
        ],
        ids=["no layer 1", "no layer 6", "no isocortex", "layer 1 alone"],
    )
    def test_cortex_without_one_of_its_surfaces_has_no_depth(
        self, labels: NDArray[np.uint32], changes: dict[str, Any]
    ) -> None:
        assert cortex_depth(labels, **{**IDS, **changes}) is None

    def test_cortex_of_a_few_pixels_has_no_depth(self, labels: NDArray[np.uint32]) -> None:
        sliver = labels.copy()
        sliver[:, 20:] = 0

        assert np.isin(sliver, IDS["isocortex_ids"]).sum() == 20 * 140
        assert cortex_depth(sliver, **IDS) is None

    def test_cortex_that_ends_on_the_image_edge_has_no_depth(self) -> None:
        # Nothing lies under layer 6, so there is no white matter to measure depth to.
        labels = _slab()[1][:FIRST_WHITE_MATTER_ROW]

        assert cortex_depth(labels, **IDS) is None


class TestLaminarResidual:
    def test_residual_is_a_shift_in_pixels_for_every_pixel(
        self, residual: NDArray[np.float32]
    ) -> None:
        assert residual.shape == (*SHAPE, 2)
        assert residual.dtype == np.float32
        assert np.isfinite(residual).all()

    def test_known_depth_shift_is_recovered(
        self, residual: NDArray[np.float32], uniform_shift: NDArray[np.float32]
    ) -> None:
        error = np.abs(residual[..., 1] - uniform_shift)[CORE]

        assert uniform_shift[CORE].max() == pytest.approx(SHIFT_PX, abs=0.01)
        assert error.max() < 1.0
        assert error.mean() < 0.4

    def test_shift_is_along_depth_alone(self, residual: NDArray[np.float32]) -> None:
        assert np.abs(residual[..., 0]).max() < 0.05
        assert np.abs(residual[..., 1]).max() > 4.0

    def test_nothing_outside_the_cortex_moves(
        self, residual: NDArray[np.float32], labels: NDArray[np.uint32]
    ) -> None:
        outside = ~np.isin(labels, IDS["isocortex_ids"])

        assert outside.any()
        assert not residual[outside].any()

    def test_layer_1_does_not_move(
        self, residual: NDArray[np.float32], labels: NDArray[np.uint32]
    ) -> None:
        assert not residual[labels == LAYER_1].any()

    def test_both_ends_of_the_depth_axis_are_pinned(self, residual: NDArray[np.float32]) -> None:
        along_depth = np.abs(residual[..., 1])

        assert along_depth[BELOW_LAYER_1.start].max() < 0.2
        assert along_depth[BELOW_LAYER_1.stop - 1].max() < 0.2
        assert along_depth[MIDDLE_ROW].min() > 4.0

    def test_shift_that_changes_along_the_cortex_is_followed(
        self, atlas: NDArray[np.uint8], labels: NDArray[np.uint32]
    ) -> None:
        columns = np.mgrid[0 : SHAPE[0], 0 : SHAPE[1]][1]
        # Deeper at the left, shallower at the right, nothing in the middle.
        amplitude = SHIFT_PX * np.cos(np.pi * columns / (SHAPE[1] - 1))
        shift = _depth_shift(amplitude.astype(np.float32))
        tissue = _read_deeper(atlas, shift)

        residual = laminar_residual(tissue, atlas, labels, EVERYWHERE, settings=SETTINGS, **IDS)

        assert np.abs(residual[..., 1] - shift)[CORE].max() < 2.0
        assert residual[MIDDLE_ROW, 50, 1] > 3.5
        assert residual[MIDDLE_ROW, 310, 1] < -3.5
        assert abs(residual[MIDDLE_ROW, 180, 1]) < 1.0

    def test_cortex_that_already_fits_barely_moves(
        self, atlas: NDArray[np.uint8], labels: NDArray[np.uint32]
    ) -> None:
        residual = laminar_residual(atlas, atlas, labels, EVERYWHERE, settings=SETTINGS, **IDS)

        assert np.abs(residual).max() < 0.6

    def test_no_knot_moves_farther_than_the_largest_shift(
        self, atlas: NDArray[np.uint8], labels: NDArray[np.uint32]
    ) -> None:
        shift = _depth_shift(np.full(SHAPE, 12.0, np.float32))
        tissue = _read_deeper(atlas, shift)
        limited = RefinementConfig(laminar_iterations=40, laminar_max_shift=0.02)

        residual = laminar_residual(tissue, atlas, labels, EVERYWHERE, settings=limited, **IDS)

        assert np.abs(residual).max() <= 0.02 * THICKNESS * 1.05
        assert np.abs(residual).max() > 0.01 * THICKNESS

    def test_section_with_too_little_cortex_passes_through_unchanged(
        self, atlas: NDArray[np.uint8], labels: NDArray[np.uint32]
    ) -> None:
        sliver = labels.copy()
        sliver[:, 20:] = WHITE_MATTER
        tissue = _read_deeper(atlas, _depth_shift(np.full(SHAPE, SHIFT_PX, np.float32)))

        residual = laminar_residual(tissue, atlas, sliver, EVERYWHERE, settings=SETTINGS, **IDS)

        assert residual.shape == (*SHAPE, 2)
        assert residual.dtype == np.float32
        assert not residual.any()

    def test_strip_too_narrow_to_reduce_does_not_move(self) -> None:
        # Two pixels wide: cortex in one column, white matter beside its layer 6 in the other.
        labels = np.full((4000, 2), WHITE_MATTER, np.uint32)
        labels[:60, 0] = LAYER_1
        labels[60:2000, 0] = LAYER_2_3
        labels[2000:, 0] = LAYER_6
        grey = np.full((4000, 2), 120, np.uint8)

        residual = laminar_residual(
            grey, grey, labels, np.ones((4000, 2), bool), settings=SETTINGS, **IDS
        )

        assert cortex_depth(labels, **IDS) is not None
        assert residual.shape == (4000, 2, 2)
        assert not residual.any()

    def test_cortex_that_is_not_tissue_does_not_move(
        self, atlas: NDArray[np.uint8], labels: NDArray[np.uint32]
    ) -> None:
        tissue = _read_deeper(atlas, _depth_shift(np.full(SHAPE, SHIFT_PX, np.float32)))
        white_matter_only = labels == WHITE_MATTER

        residual = laminar_residual(
            tissue, atlas, labels, white_matter_only, settings=SETTINGS, **IDS
        )

        assert not residual.any()

    @pytest.mark.parametrize(
        ("changed", "message"),
        [
            ({"tissue": np.zeros(SHAPE, np.float32)}, "section must be an 8-bit"),
            ({"atlas_on_section": np.zeros((10, 10), np.uint8)}, "atlas image on the section has"),
            ({"labels_on_section": np.zeros((10, 10), np.uint32)}, "labels on the section has"),
            ({"labels_on_section": np.zeros(SHAPE, np.float32)}, "must be integers"),
            ({"tissue_mask": np.ones((10, 10), bool)}, "tissue mask has shape"),
            ({"tissue_mask": np.ones(SHAPE, np.uint8)}, "tissue mask must be boolean"),
        ],
        ids=lambda value: value if isinstance(value, str) else None,
    )
    def test_inputs_that_are_not_on_the_section_grid_are_refused(
        self, changed: dict[str, NDArray], message: str
    ) -> None:
        inputs: dict[str, NDArray] = {
            "tissue": np.zeros(SHAPE, np.uint8),
            "atlas_on_section": np.zeros(SHAPE, np.uint8),
            "labels_on_section": np.zeros(SHAPE, np.uint32),
            "tissue_mask": EVERYWHERE,
        }
        inputs.update(changed)

        with pytest.raises(ValueError, match=message):
            laminar_residual(**inputs, **IDS)
