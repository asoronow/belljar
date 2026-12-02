"""The tile step of the refinement on textures shifted by a known amount."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import cv2
import numpy as np
import pytest
import torch

from belljar.config import RefinementConfig
from belljar.registration.field import covers_feature_grid
from belljar.registration.refine_tiles import (
    TileBox,
    blend_tiles,
    fit_tile,
    magnified_pair_features,
    spare_cortex,
    tile_boxes,
    tile_residual,
    tile_window,
)
from tests import registration_synthetic as synthetic

if TYPE_CHECKING:
    from numpy.typing import NDArray

    from belljar.registration.refine_tiles import TilePairFeatures

CORTEX, ELSEWHERE = 315, 7
CORTEX_IDS = np.array([CORTEX])
COMPONENTS = 6

SECTION_SHAPE = (240, 320)
CORTEX_COLUMNS = 120
# The atlas is read this far from where the section shows it: x, then y.
SHIFT = (2.5, -2.0)


def _texture(shape: tuple[int, int], seed: int) -> NDArray[np.uint8]:
    """Smooth grey blobs a few pixels across, different everywhere."""
    noise = np.random.default_rng(seed).standard_normal(shape).astype(np.float32)
    smooth = cv2.GaussianBlur(noise, (0, 0), 4.0)
    smooth = (smooth - smooth.min()) / (smooth.max() - smooth.min())
    return (40 + 200 * smooth).astype(np.uint8)


def _read_at(image: NDArray[np.uint8], shift: tuple[float, float]) -> NDArray[np.uint8]:
    """The image whose pixel ``p`` shows what ``image`` shows at ``p + shift``."""
    y, x = np.mgrid[0 : image.shape[0], 0 : image.shape[1]].astype(np.float32)
    return cv2.remap(
        image, x + shift[0], y + shift[1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT
    )


def _pair_features(long_side: int) -> TilePairFeatures:
    return magnified_pair_features(synthetic.derivative_features, long_side, COMPONENTS)


def _constant(x: float, y: float, points: int = 5) -> torch.Tensor:
    field = torch.zeros(1, 2, points, points)
    field[0, 0] = x
    field[0, 1] = y
    return field


def _settings(**changes: Any) -> RefinementConfig:
    return RefinementConfig(
        **{"tile_iterations": 30, "tile_long_side": 160, "tile_feature_components": 6, **changes}
    )


class TestTileBoxes:
    def test_tiles_start_a_step_apart_and_the_last_lies_flush_with_the_far_edge(self) -> None:
        boxes = tile_boxes((100, 230), side=60, overlap=0.5)

        assert sorted({box.left for box in boxes}) == [0, 30, 60, 90, 120, 150, 170]
        assert sorted({box.top for box in boxes}) == [0, 30, 40]
        assert len(boxes) == 7 * 3
        assert {box.shape for box in boxes} == {(60, 60)}
        assert max(box.right for box in boxes) == 230
        assert max(box.bottom for box in boxes) == 100

    def test_tiles_come_row_by_row_and_left_to_right(self) -> None:
        boxes = tile_boxes((100, 230), side=60, overlap=0.5)

        assert boxes == sorted(boxes, key=lambda box: (box.top, box.left))
        assert boxes[0] == TileBox(top=0, bottom=60, left=0, right=60)

    @pytest.mark.parametrize("overlap", [0.0, 0.25, 0.5, 0.8])
    @pytest.mark.parametrize("shape", [(100, 230), (61, 60), (59, 400), (7, 5)])
    def test_every_pixel_lies_in_a_tile(self, shape: tuple[int, int], overlap: float) -> None:
        covered = np.zeros(shape, int)

        for box in tile_boxes(shape, side=60, overlap=overlap):
            covered[box.window] += 1

        assert covered.min() >= 1

    def test_half_overlapping_tiles_cover_the_inside_twice_along_each_axis(self) -> None:
        covered = np.zeros((300, 300), int)

        for box in tile_boxes((300, 300), side=60, overlap=0.5):
            covered[box.window] += 1

        assert covered[30:-30, 30:-30].min() == 4
        assert covered[0, 0] == 1

    def test_tiles_overlapping_by_a_quarter_start_three_quarters_of_a_side_apart(self) -> None:
        boxes = tile_boxes((60, 300), side=60, overlap=0.25)

        assert [box.left for box in boxes] == [0, 45, 90, 135, 180, 225, 240]

    def test_tiles_without_overlap_abut(self) -> None:
        boxes = tile_boxes((60, 180), side=60, overlap=0.0)

        assert [(box.left, box.right) for box in boxes] == [(0, 60), (60, 120), (120, 180)]

    def test_axis_shorter_than_a_tile_gets_one_tile_cut_to_the_image(self) -> None:
        boxes = tile_boxes((40, 150), side=60, overlap=0.5)

        assert {(box.top, box.bottom) for box in boxes} == {(0, 40)}
        assert [box.left for box in boxes] == [0, 30, 60, 90]
        assert {box.shape for box in boxes} == {(40, 60)}

    def test_window_cuts_the_tile_out_of_an_image(self) -> None:
        image = np.arange(100 * 230).reshape(100, 230)
        box = TileBox(top=30, bottom=90, left=170, right=230)

        assert image[box.window].shape == box.shape == (60, 60)
        assert image[box.window][0, 0] == image[30, 170]

    @pytest.mark.parametrize(
        ("side", "overlap", "message"),
        [(0, 0.5, "side of at least one pixel"), (60, 1.0, "overlap"), (60, -0.1, "overlap")],
    )
    def test_unusable_layout_is_refused(self, side: int, overlap: float, message: str) -> None:
        with pytest.raises(ValueError, match=message):
            tile_boxes((100, 230), side=side, overlap=overlap)


class TestTileWindow:
    def test_weight_is_largest_in_the_middle_and_falls_to_the_edges(self) -> None:
        window = tile_window((40, 60))

        assert window.shape == (40, 60)
        assert window.dtype == np.float32
        assert window.argmax() in {19 * 60 + 29, 19 * 60 + 30, 20 * 60 + 29, 20 * 60 + 30}
        assert np.all(np.diff(window[20, :30]) > 0)
        assert np.all(np.diff(window[:20, 30]) > 0)
        np.testing.assert_array_equal(window, window[::-1, ::-1])

    def test_weight_is_positive_everywhere_and_small_at_the_corners(self) -> None:
        window = tile_window((40, 60))

        assert window.min() > 0
        assert window[0, 0] < 0.05 * window.max()


class TestBlendTiles:
    def test_constant_displacement_is_scaled_to_half_the_extent_of_its_tile(self) -> None:
        box = TileBox(top=10, bottom=50, left=20, right=80)

        blended = blend_tiles((60, 100), [(box, _constant(0.1, -0.2))])

        np.testing.assert_allclose(blended[box.window][..., 0], 0.1 * (60 - 1) / 2, rtol=1e-5)
        np.testing.assert_allclose(blended[box.window][..., 1], -0.2 * (40 - 1) / 2, rtol=1e-5)

    def test_corner_of_a_large_tile_keeps_the_displacement_of_the_tile(self) -> None:
        box = TileBox(top=0, bottom=300, left=0, right=300)

        blended = blend_tiles((300, 300), [(box, _constant(0.1, -0.2))])

        assert tile_window(box.shape)[0, 0] < 0.03
        np.testing.assert_allclose(blended[0, 0], (0.1 * 299 / 2, -0.2 * 299 / 2), rtol=1e-4)
        np.testing.assert_allclose(blended[-1, -1], blended[0, 0], rtol=1e-4)

    def test_nothing_moves_where_no_tile_was_fitted(self) -> None:
        box = TileBox(top=10, bottom=50, left=20, right=80)

        blended = blend_tiles((60, 100), [(box, _constant(0.1, -0.2))])

        outside = np.ones((60, 100), bool)
        outside[box.window] = False
        assert blended.shape == (60, 100, 2)
        assert blended.dtype == np.float32
        assert not blended[outside].any()
        assert not blend_tiles((60, 100), []).any()

    def test_control_points_are_spread_from_the_first_pixel_of_a_tile_to_its_last(self) -> None:
        field = torch.zeros(1, 2, 5, 5)
        field[0, 0] = torch.linspace(-0.2, 0.2, 5)
        box = TileBox(top=0, bottom=30, left=10, right=71)

        blended = blend_tiles((30, 80), [(box, field)])

        along_x = blended[15, 10:71, 0]
        assert along_x[0] == pytest.approx(-0.2 * 30, abs=1e-4)
        assert along_x[30] == pytest.approx(0.0, abs=1e-4)
        assert along_x[-1] == pytest.approx(0.2 * 30, abs=1e-4)
        assert np.all(np.diff(along_x) > 0)

    def test_overlapping_tiles_pass_into_each_other_without_a_step(self) -> None:
        left, right = TileBox(0, 40, 0, 60), TileBox(0, 40, 30, 90)
        # Both tiles are 60 wide, so the same normalised displacement is the same in pixels.
        low, high = 0.1 * (60 - 1) / 2, 0.3 * (60 - 1) / 2

        blended = blend_tiles((40, 90), [(left, _constant(0.1, 0.0)), (right, _constant(0.3, 0.0))])

        row = blended[20, :, 0]
        np.testing.assert_allclose(row[:30], low, rtol=1e-5)
        np.testing.assert_allclose(row[60:], high, rtol=1e-5)
        assert np.all(np.diff(row[30:60]) > 0)
        assert low < row[30] < row[59] < high
        assert np.abs(np.diff(row)).max() < 0.1 * (high - low)
        assert row[44] == pytest.approx((low + high) / 2, abs=0.05 * (high - low))


class TestSpareCortex:
    @pytest.fixture(scope="class")
    def spared(self) -> NDArray[np.float32]:
        labels = np.full((120, 200), ELSEWHERE, np.uint32)
        labels[:, :60] = CORTEX
        residual = np.full((120, 200, 2), 3.0, np.float32)
        return spare_cortex(residual, labels, CORTEX_IDS, growth_px=25, fade_sigma=6.0)

    def test_cortex_and_a_margin_around_it_do_not_move(self, spared: NDArray[np.float32]) -> None:
        # The margin is half the ellipse the cortex is grown by.
        assert np.abs(spared[:, :60]).max() < 0.1
        assert np.abs(spared[:, :72]).max() < 1.5
        assert np.abs(spared[:, :45]).max() < 1e-3

    def test_far_from_the_cortex_the_residual_is_kept(self, spared: NDArray[np.float32]) -> None:
        np.testing.assert_allclose(spared[:, 110:], 3.0, rtol=1e-4)

    def test_residual_falls_off_towards_the_cortex_without_a_step(
        self, spared: NDArray[np.float32]
    ) -> None:
        row = spared[60, :, 0]

        assert np.all(np.diff(row) >= 0)
        assert np.diff(row).max() < 0.3

    def test_labels_outside_the_cortex_spare_nothing(self) -> None:
        labels = np.full((120, 200), ELSEWHERE, np.uint32)
        residual = np.full((120, 200, 2), 3.0, np.float32)

        spared = spare_cortex(residual, labels, CORTEX_IDS, growth_px=25, fade_sigma=6.0)

        np.testing.assert_array_equal(spared, residual)


class TestFitTile:
    def test_known_small_shift_is_recovered(self) -> None:
        shift = (3.0, -2.0)
        atlas = _texture((96, 96), seed=3)
        tissue = _read_at(atlas, shift)
        everywhere = np.ones((96, 96), bool)
        tissue_features, atlas_features = _pair_features(192)(tissue, atlas)

        field = fit_tile(tissue_features, atlas_features, everywhere, everywhere, _settings())

        assert field.shape == (1, 2, 9, 9)
        moved = blend_tiles((96, 96), [(TileBox(0, 96, 0, 96), field)])
        np.testing.assert_allclose(moved[24:72, 24:72].mean(axis=(0, 1)), shift, atol=0.3)

    def test_tile_that_already_fits_stays_where_it_is(self) -> None:
        atlas = _texture((96, 96), seed=3)
        everywhere = np.ones((96, 96), bool)
        tissue_features, atlas_features = _pair_features(192)(atlas, atlas)

        field = fit_tile(tissue_features, atlas_features, everywhere, everywhere, _settings())

        # With nothing to gain the optimiser still takes its first steps along rounding noise.
        moved = blend_tiles((96, 96), [(TileBox(0, 96, 0, 96), field)])
        assert np.abs(moved).max() < 0.5

    def test_last_grid_of_the_settings_is_returned(self) -> None:
        atlas = _texture((96, 96), seed=3)
        everywhere = np.ones((96, 96), bool)
        features = _pair_features(96)(atlas, atlas)

        field = fit_tile(
            *features,
            everywhere,
            everywhere,
            _settings(tile_control_grids=(3, 7), tile_iterations=2),
        )

        assert field.shape == (1, 2, 7, 7)

    def test_tile_without_tissue_is_refused(self) -> None:
        atlas = _texture((96, 96), seed=3)
        features = _pair_features(96)(atlas, atlas)

        with pytest.raises(ValueError, match="tissue mask is empty"):
            fit_tile(*features, np.zeros((96, 96), bool), np.ones((96, 96), bool), _settings())


class TestMagnifiedPairFeatures:
    def test_both_tiles_are_described_at_the_long_side_and_reduced_together(self) -> None:
        asked: list[tuple[tuple[int, ...], int | None]] = []

        def extractor(image: NDArray[np.uint8], *, long_side: int | None = None) -> torch.Tensor:
            asked.append((image.shape, long_side))
            return synthetic.derivative_features(image, long_side=long_side)

        tissue_tile = _texture((40, 60), seed=1)
        atlas_tile = _texture((40, 60), seed=2)

        tissue_features, atlas_features = magnified_pair_features(extractor, 120, COMPONENTS)(
            tissue_tile, atlas_tile
        )

        assert asked == [((40, 60), 120), ((40, 60), 120)]
        # 60 pixels magnified to 120, one feature vector per cell of two pixels.
        assert tissue_features.shape == atlas_features.shape == (1, COMPONENTS, 40, 60)
        for features in (tissue_features, atlas_features):
            torch.testing.assert_close(
                features.norm(dim=1), torch.ones(1, 40, 60), rtol=0, atol=1e-5
            )
        assert not torch.equal(tissue_features, atlas_features)


class TestTileResidual:
    @pytest.fixture(scope="class")
    def atlas(self) -> NDArray[np.uint8]:
        return _texture(SECTION_SHAPE, seed=5)

    @pytest.fixture(scope="class")
    def tissue(self, atlas: NDArray[np.uint8]) -> NDArray[np.uint8]:
        return _read_at(atlas, SHIFT)

    @pytest.fixture(scope="class")
    def labels(self) -> NDArray[np.uint32]:
        labels = np.full(SECTION_SHAPE, ELSEWHERE, np.uint32)
        labels[:, :CORTEX_COLUMNS] = CORTEX
        return labels

    @pytest.fixture(scope="class")
    def residual(
        self, tissue: NDArray[np.uint8], atlas: NDArray[np.uint8], labels: NDArray[np.uint32]
    ) -> NDArray[np.float32]:
        return tile_residual(
            tissue,
            atlas,
            labels,
            np.ones(SECTION_SHAPE, bool),
            pair_features=_pair_features(160),
            isocortex_ids=CORTEX_IDS,
            settings=_settings(),
        )

    def test_residual_is_a_shift_in_pixels_for_every_pixel(
        self, residual: NDArray[np.float32]
    ) -> None:
        assert residual.shape == (*SECTION_SHAPE, 2)
        assert residual.dtype == np.float32
        assert np.isfinite(residual).all()

    def test_shift_is_recovered_away_from_the_cortex(self, residual: NDArray[np.float32]) -> None:
        far = residual[:, CORTEX_COLUMNS + 100 :]

        np.testing.assert_allclose(np.median(far, axis=(0, 1)), SHIFT, atol=0.5)

    def test_cortex_is_left_alone(self, residual: NDArray[np.float32]) -> None:
        # The texture is shifted over the cortex as well, and the fits there find it.
        assert np.abs(residual[:, : CORTEX_COLUMNS - 20]).max() < 0.01
        assert np.abs(residual[:, CORTEX_COLUMNS + 100 :]).max() > 1.0

    def test_without_cortex_ids_the_shift_is_recovered_there_too(
        self, tissue: NDArray[np.uint8], atlas: NDArray[np.uint8], labels: NDArray[np.uint32]
    ) -> None:
        residual = tile_residual(
            tissue,
            atlas,
            labels,
            np.ones(SECTION_SHAPE, bool),
            pair_features=_pair_features(160),
            isocortex_ids=np.array([], np.int64),
            settings=_settings(),
        )

        over_the_cortex = residual[:, 20 : CORTEX_COLUMNS - 20]
        np.testing.assert_allclose(np.median(over_the_cortex, axis=(0, 1)), SHIFT, atol=0.5)

    def test_tiles_with_too_little_tissue_are_not_fitted(
        self, tissue: NDArray[np.uint8], atlas: NDArray[np.uint8], labels: NDArray[np.uint32]
    ) -> None:
        settings = _settings()
        # Tissue from column 268 on: the tiles that end at column 271 hold three columns of it.
        tissue_mask = np.zeros(SECTION_SHAPE, bool)
        tissue_mask[:, 268:] = True
        side = int(round(settings.tile_side_share * max(SECTION_SHAPE)))
        boxes = tile_boxes(SECTION_SHAPE, side, settings.tile_overlap)
        with_tissue = [box for box in boxes if box.right > 268 + 0.05 * side]
        with_a_little = [box for box in boxes if 268 < box.right <= 268 + 0.05 * side]
        fitted: list[tuple[int, ...]] = []
        describe = _pair_features(160)

        def counting(
            tissue_tile: NDArray[np.uint8], atlas_tile: NDArray[np.uint8]
        ) -> tuple[torch.Tensor, torch.Tensor]:
            fitted.append(tissue_tile.shape)
            return describe(tissue_tile, atlas_tile)

        residual = tile_residual(
            tissue,
            atlas,
            labels,
            tissue_mask,
            pair_features=counting,
            isocortex_ids=np.array([], np.int64),
            settings=settings,
        )

        assert with_tissue and with_a_little
        assert fitted == [box.shape for box in with_tissue]
        reach = min(box.left for box in with_tissue)
        # Beyond the fitted tiles only the smoothing carries any shift, and not this far.
        assert not residual[:, : reach - 60].any()
        assert np.abs(residual[:, 280:]).max() > 1.0

    def test_smoothing_spreads_the_residual_and_can_be_switched_off(
        self, tissue: NDArray[np.uint8], atlas: NDArray[np.uint8], labels: NDArray[np.uint32]
    ) -> None:
        tissue_mask = np.zeros(SECTION_SHAPE, bool)
        tissue_mask[:, 250:] = True
        side = int(round(_settings().tile_side_share * max(SECTION_SHAPE)))
        reach = min(
            box.left
            for box in tile_boxes(SECTION_SHAPE, side, _settings().tile_overlap)
            if box.right > 250 + 0.05 * side
        )

        def residual(sigma: float) -> NDArray[np.float32]:
            return tile_residual(
                tissue,
                atlas,
                labels,
                tissue_mask,
                pair_features=_pair_features(160),
                isocortex_ids=np.array([], np.int64),
                settings=_settings(tile_smoothing_sigma=sigma),
            )

        unsmoothed, smoothed = residual(0.0), residual(8.0)

        assert not unsmoothed[:, :reach].any()
        assert unsmoothed[:, reach:].any()
        assert np.abs(smoothed[:, reach - 8 : reach]).max() > 0.01
        steepest = [np.abs(np.diff(field, axis=1)).max() for field in (unsmoothed, smoothed)]
        assert steepest[1] < steepest[0]

    @pytest.mark.parametrize(
        ("changed", "message"),
        [
            ({"tissue": np.zeros(SECTION_SHAPE, np.float32)}, "section must be an 8-bit"),
            ({"tissue": np.zeros((*SECTION_SHAPE, 3), np.uint8)}, "section must be an 8-bit"),
            ({"atlas_on_section": np.zeros(SECTION_SHAPE, np.uint16)}, "atlas image on the"),
            ({"atlas_on_section": np.zeros((10, 10), np.uint8)}, "atlas image on the section has"),
            ({"labels_on_section": np.zeros((10, 10), np.uint32)}, "labels on the section has"),
            ({"labels_on_section": np.zeros(SECTION_SHAPE, np.float32)}, "must be integers"),
            ({"tissue_mask": np.ones((10, 10), bool)}, "tissue mask has shape"),
            ({"tissue_mask": np.ones(SECTION_SHAPE, np.uint8)}, "tissue mask must be boolean"),
        ],
        ids=lambda value: value if isinstance(value, str) else None,
    )
    def test_inputs_that_are_not_on_the_section_grid_are_refused(
        self, changed: dict[str, NDArray], message: str
    ) -> None:
        inputs: dict[str, NDArray] = {
            "tissue": np.zeros(SECTION_SHAPE, np.uint8),
            "atlas_on_section": np.zeros(SECTION_SHAPE, np.uint8),
            "labels_on_section": np.zeros(SECTION_SHAPE, np.uint32),
            "tissue_mask": np.ones(SECTION_SHAPE, bool),
        }
        inputs.update(changed)

        with pytest.raises(ValueError, match=message):
            tile_residual(**inputs, pair_features=_pair_features(160), isocortex_ids=CORTEX_IDS)


class TestTilesThatCannotBeFitted:
    """Tiles the fit has nothing to hold on to are left out, and the others are fitted."""

    SHAPE = (120, 120)
    # A coarse feature grid: four cells across a tile of 41 pixels.
    LONG_SIDE = 8
    GRID = (4, 4)

    @pytest.fixture(scope="class")
    def atlas(self) -> NDArray[np.uint8]:
        return _texture(self.SHAPE, seed=9)

    @pytest.fixture(scope="class")
    def tissue(self, atlas: NDArray[np.uint8]) -> NDArray[np.uint8]:
        return _read_at(atlas, SHIFT)

    def _residual(
        self,
        tissue: NDArray[np.uint8],
        atlas: NDArray[np.uint8],
        tissue_mask: NDArray[np.bool_],
        counts: dict[str, int],
        **changes: Any,
    ) -> NDArray[np.float32]:
        """The tile residual, with the tiles that were described and those fitted counted."""
        describe = _pair_features(self.LONG_SIDE)

        def describing(
            tissue_tile: NDArray[np.uint8], atlas_tile: NDArray[np.uint8]
        ) -> tuple[torch.Tensor, torch.Tensor]:
            counts["described"] = counts.get("described", 0) + 1
            features = describe(tissue_tile, atlas_tile)
            assert features[0].shape[2:] == self.GRID
            return features

        def fitting(*arguments: Any) -> torch.Tensor:
            counts["fitted"] = counts.get("fitted", 0) + 1
            return fit_tile(*arguments)

        with pytest.MonkeyPatch.context() as patch:
            patch.setattr("belljar.registration.refine_tiles.fit_tile", fitting)
            return tile_residual(
                tissue,
                atlas,
                np.full(self.SHAPE, ELSEWHERE, np.uint32),
                tissue_mask,
                pair_features=describing,
                isocortex_ids=CORTEX_IDS,
                settings=_settings(tile_smoothing_sigma=0.0, **changes),
            )

    def test_tile_whose_tissue_is_a_thin_line_is_left_out(
        self, tissue: NDArray[np.uint8], atlas: NDArray[np.uint8]
    ) -> None:
        # A line two pixels wide in the leftmost tiles, and solid tissue at the right.
        tissue_mask = np.zeros(self.SHAPE, bool)
        tissue_mask[:, 8:10] = True
        tissue_mask[:, 70:] = True
        line_tile = tissue_mask[:41, :41]
        counts: dict[str, int] = {}

        residual = self._residual(tissue, atlas, tissue_mask, counts, tile_min_tissue_share=0.02)

        assert line_tile.mean() > 0.02
        assert not covers_feature_grid(line_tile, self.GRID)
        assert np.isfinite(residual).all()
        # Of the five columns of tiles the first holds the line alone, the second nothing,
        # and the other three solid tissue.
        assert counts == {"described": 4 * 5, "fitted": 3 * 5}
        assert not residual[:, :40].any()
        assert residual[:, 70:].any()

    def test_empty_tiles_are_left_out_whatever_the_smallest_tissue_share(
        self, tissue: NDArray[np.uint8], atlas: NDArray[np.uint8]
    ) -> None:
        tissue_mask = np.zeros(self.SHAPE, bool)
        tissue_mask[:, 70:] = True
        counts: dict[str, int] = {}

        residual = self._residual(tissue, atlas, tissue_mask, counts, tile_min_tissue_share=0.0)

        assert np.isfinite(residual).all()
        assert counts == {"described": 3 * 5, "fitted": 3 * 5}
        assert not residual[:, :40].any()
        assert residual[:, 70:].any()

    @pytest.mark.parametrize("share", [0.0, 0.05])
    def test_section_without_tissue_does_not_move(
        self, tissue: NDArray[np.uint8], atlas: NDArray[np.uint8], share: float
    ) -> None:
        counts: dict[str, int] = {}

        residual = self._residual(
            tissue, atlas, np.zeros(self.SHAPE, bool), counts, tile_min_tissue_share=share
        )

        assert residual.shape == (*self.SHAPE, 2)
        assert residual.dtype == np.float32
        assert not residual.any()
        assert not counts


class TestSmallSections:
    def _recovered(self, shape: tuple[int, int], **changes: Any) -> NDArray[np.float32]:
        """The tile residual of a section that shows its atlas ``SHIFT`` aside."""
        atlas = _texture(shape, seed=7) if min(shape) > 1 else np.full(shape, 90, np.uint8)
        return tile_residual(
            _read_at(atlas, SHIFT),
            atlas,
            np.full(shape, ELSEWHERE, np.uint32),
            np.ones(shape, bool),
            pair_features=_pair_features(160),
            isocortex_ids=CORTEX_IDS,
            settings=_settings(tile_smoothing_sigma=0.0, **changes),
        )

    def test_section_narrower_than_a_tile_is_fitted_in_tiles_cut_to_it(self) -> None:
        shape = (40, 240)
        assert [box.shape for box in tile_boxes(shape, 82, 0.5)][0] == (40, 82)

        residual = self._recovered(shape)

        assert residual.shape == (*shape, 2)
        np.testing.assert_allclose(np.median(residual[10:30, 20:-20], axis=(0, 1)), SHIFT, atol=0.6)

    def test_section_that_is_one_tile_is_fitted_as_a_whole(self) -> None:
        shape = (96, 96)

        residual = self._recovered(shape, tile_side_share=1.0)

        np.testing.assert_allclose(np.median(residual[24:72, 24:72], axis=(0, 1)), SHIFT, atol=0.6)

    @pytest.mark.parametrize("shape", [(1, 1), (2, 3), (9, 7), (1, 40)])
    def test_section_of_a_few_pixels_gets_a_residual_of_its_shape(
        self, shape: tuple[int, int]
    ) -> None:
        # Nine pixels at a twentieth of the long side round to a tile of no pixels.
        residual = self._recovered(shape, tile_side_share=0.05, tile_iterations=3)

        assert residual.shape == (*shape, 2)
        assert np.isfinite(residual).all()
