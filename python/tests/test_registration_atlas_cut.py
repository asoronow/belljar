"""The pieces of the atlas cut, each on masks and labels built by hand."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

import cv2
import numpy as np
import pytest
import SimpleITK as sitk

from belljar.evaluation.measures import outline_dice
from belljar.registration.atlas_cut import (
    CUT_WIDTH_UM,
    VENTRICLE_MARGIN_PX,
    Candidate,
    CutLengths,
    apply_cut,
    clear_gaps,
    cut_band,
    damage_share,
    locate_cut,
    map_to_atlas,
    near_ventricles,
    pick_candidate,
    thin_cut,
    tissue_fit,
    torn_tissue,
)
from belljar.registration.section_mask import SectionMasks

if TYPE_CHECKING:
    from numpy.typing import NDArray

    BoolImage = NDArray[np.bool_]

SHAPE = (200, 240)
CORTEX, STRIATUM, VENTRICLE, CANAL = 315, 484682520, 73, 164
VENTRICLE_IDS = np.array([VENTRICLE, 81, CANAL])

SECTION = (slice(40, 160), slice(50, 190))
TEAR = (slice(40, 160), slice(110, 122))

BRIGHT, DARK = 200, 20

LENGTHS = CutLengths.for_pixel(10.0)


def _box(rows: slice, columns: slice, shape: tuple[int, int] = SHAPE) -> BoolImage:
    mask = np.zeros(shape, bool)
    mask[rows, columns] = True
    return mask


def _masks(outline: BoolImage, gaps: BoolImage) -> SectionMasks:
    return SectionMasks(
        outline=outline, hull=outline | gaps, tissue=outline & ~gaps, gaps=gaps, rebuilt=False
    )


def _labelled(mask: BoolImage, label_id: int = CORTEX) -> NDArray[np.uint32]:
    return np.where(mask, label_id, 0).astype(np.uint32)


def _widest_px(mask: BoolImage) -> float:
    """Diameter of the largest disc that fits inside the mask."""
    padded = np.pad(mask.astype(np.uint8), 1)
    return 2 * float(cv2.distanceTransform(padded, cv2.DIST_L2, 5).max()) - 1


@pytest.fixture
def section() -> BoolImage:
    return _box(*SECTION)


@pytest.fixture
def tear() -> BoolImage:
    return _box(*TEAR)


class TestDamage:
    def test_intact_section_has_none(self, section: BoolImage) -> None:
        masks = _masks(section, np.zeros(SHAPE, bool))

        torn = torn_tissue(_labelled(section), masks, VENTRICLE_IDS)

        assert not torn.any()
        assert damage_share(torn, masks.tissue) == 0.0

    def test_labelled_tear_counts_by_its_share_of_the_tissue(
        self, section: BoolImage, tear: BoolImage
    ) -> None:
        masks = _masks(section, tear)

        torn = torn_tissue(_labelled(section), masks, VENTRICLE_IDS)

        np.testing.assert_array_equal(torn, tear)
        tear_width, section_width = 12, 140
        assert damage_share(torn, masks.tissue) == pytest.approx(
            tear_width / (section_width - tear_width), abs=1e-12
        )

    def test_tear_that_carries_no_label_is_not_damage(
        self, section: BoolImage, tear: BoolImage
    ) -> None:
        masks = _masks(section, tear)

        torn = torn_tissue(_labelled(section & ~tear), masks, VENTRICLE_IDS)

        assert not torn.any()

    def test_gap_on_a_ventricle_label_is_not_damage(
        self, section: BoolImage, tear: BoolImage
    ) -> None:
        masks = _masks(section, tear)
        labels = _labelled(section)
        labels[tear] = VENTRICLE

        torn = torn_tissue(labels, masks, VENTRICLE_IDS)

        assert not torn.any()
        assert damage_share(torn, masks.tissue) == 0.0

    def test_gap_beside_a_ventricle_label_counts_beyond_the_margin(
        self, section: BoolImage
    ) -> None:
        ventricle = _box(slice(90, 110), slice(100, 110))
        gap = _box(slice(90, 110), slice(100, 150))
        labels = _labelled(section)
        labels[ventricle] = VENTRICLE

        torn = torn_tissue(labels, _masks(section, gap), VENTRICLE_IDS)

        reach = VENTRICLE_MARGIN_PX // 2
        assert not torn[:, : 110 + reach].any()
        np.testing.assert_array_equal(torn[95:105, 110 + reach : 150], True)

    def test_channel_the_outline_does_not_enclose_is_not_damage(
        self, section: BoolImage, tear: BoolImage
    ) -> None:
        two_pieces = SectionMasks(
            outline=section & ~tear, hull=section, tissue=section & ~tear, gaps=tear, rebuilt=False
        )

        torn = torn_tissue(_labelled(section), two_pieces, VENTRICLE_IDS)

        assert not torn.any()

    def test_no_tissue_gives_no_share(self) -> None:
        empty = np.zeros(SHAPE, bool)

        assert damage_share(empty, empty) == 0.0


class TestCutLengths:
    def test_pixels_of_a_10_micrometre_atlas_are_the_lengths_the_cut_was_set_at(self) -> None:
        assert CutLengths.for_pixel(10.0) == CutLengths(
            ventricle_margin=19,
            closing=7,
            width=5,
            min_band=60.0,
            min_skeleton=8.0,
            ridge_sigma=1.5,
        )
        assert VENTRICLE_MARGIN_PX == 19

    def test_pixels_of_a_20_micrometre_atlas_are_the_odd_numbers_nearest_to_the_lengths(
        self,
    ) -> None:
        assert CutLengths.for_pixel(20.0) == CutLengths(
            ventricle_margin=9,
            closing=3,
            width=3,
            min_band=15.0,
            min_skeleton=4.0,
            ridge_sigma=0.75,
        )

    @pytest.mark.parametrize(
        ("pixel_um", "width"), [(25.0, 3), (12.5, 5), (6.25, 9), (5.0, 11)]
    )
    def test_width_half_way_between_two_odd_numbers_takes_the_larger(
        self, pixel_um: float, width: int
    ) -> None:
        assert (CUT_WIDTH_UM / pixel_um) % 2 == 0

        assert CutLengths.for_pixel(pixel_um).width == width

    @pytest.mark.parametrize("pixel_um", [5.0, 10.0, 20.0, 25.0, 50.0, 100.0, 400.0])
    def test_widths_of_the_kernels_are_odd_and_never_under_a_pixel(self, pixel_um: float) -> None:
        lengths = CutLengths.for_pixel(pixel_um)

        for width in (lengths.ventricle_margin, lengths.closing, lengths.width):
            assert isinstance(width, int) and width >= 1 and width % 2 == 1
        assert abs(lengths.ventricle_margin - 190.0 / pixel_um) <= 1.0 or pixel_um > 190.0

    @pytest.mark.parametrize("pixel_um", [0.0, -10.0, float("nan"), float("inf")])
    def test_pixel_size_that_is_no_length_is_refused(self, pixel_um: float) -> None:
        with pytest.raises(ValueError, match="micrometres"):
            CutLengths.for_pixel(pixel_um)

    def test_cut_of_a_coarser_atlas_is_fewer_pixels_wide(self) -> None:
        fine_band = _box(slice(88, 112), slice(40, 200))
        fine_atlas = np.full(SHAPE, BRIGHT, np.uint8)
        fine_atlas[100] = DARK
        coarse_band = _box(slice(44, 56), slice(20, 100), (100, 120))
        coarse_atlas = np.full((100, 120), BRIGHT, np.uint8)
        coarse_atlas[50] = DARK

        fine = thin_cut(fine_band, fine_atlas, CutLengths.for_pixel(10.0))
        coarse = thin_cut(coarse_band, coarse_atlas, CutLengths.for_pixel(20.0))

        in_pixels_of_the_fine_atlas = thin_cut(
            coarse_band, coarse_atlas, CutLengths.for_pixel(10.0)
        )
        assert 3 < _widest_px(fine) <= 5
        assert 1 < _widest_px(coarse) <= 3
        assert 3 < _widest_px(in_pixels_of_the_fine_atlas) <= 5


class TestNearVentricles:
    def test_margin_is_a_disc_around_every_ventricle_label(self) -> None:
        labels = _labelled(_box(*SECTION))
        labels[100, 120] = CANAL

        near = near_ventricles(labels, VENTRICLE_IDS, VENTRICLE_MARGIN_PX)

        reach = VENTRICLE_MARGIN_PX // 2
        rows, columns = np.where(near)
        assert near[100, 120 - reach] and near[100 - reach, 120]
        assert rows.min() == 100 - reach and rows.max() == 100 + reach
        assert columns.min() == 120 - reach and columns.max() == 120 + reach
        assert not near[100 - reach, 120 - reach]

    def test_slice_without_ventricles_has_no_margin(self) -> None:
        labels = _labelled(_box(*SECTION))

        assert not near_ventricles(labels, VENTRICLE_IDS, VENTRICLE_MARGIN_PX).any()

    def test_margin_is_as_wide_as_asked(self) -> None:
        labels = _labelled(_box(*SECTION))
        labels[100, 120] = CANAL

        near = near_ventricles(labels, VENTRICLE_IDS, 9)

        rows, columns = np.where(near)
        assert (rows.min(), rows.max()) == (96, 104)
        assert (columns.min(), columns.max()) == (116, 124)


class TestMapToAtlas:
    def test_every_pixel_lands_on_the_nearest_atlas_pixel(self, tear: BoolImage) -> None:
        shift = sitk.TranslationTransform(2, (3.4, -2.6))

        hits = map_to_atlas(tear, shift, SHAPE)

        np.testing.assert_array_equal(hits, _box(slice(37, 157), slice(113, 125)))
        assert hits.dtype == np.bool_

    def test_atlas_of_another_size_is_filled_where_the_pixels_land(self, tear: BoolImage) -> None:
        halve = sitk.ScaleTransform(2, (0.5, 0.5))

        hits = map_to_atlas(tear, halve, (100, 120))

        assert hits.shape == (100, 120)
        np.testing.assert_array_equal(hits, _box(slice(20, 81), slice(55, 61), (100, 120)))

    def test_pixels_sent_outside_the_atlas_are_dropped(self, tear: BoolImage) -> None:
        away = sitk.TranslationTransform(2, (125.0, 0.0))

        hits = map_to_atlas(tear, away, SHAPE)

        np.testing.assert_array_equal(hits, _box(slice(40, 160), slice(235, 240)))

    def test_empty_mask_hits_nothing(self) -> None:
        hits = map_to_atlas(np.zeros(SHAPE, bool), sitk.TranslationTransform(2), SHAPE)

        assert not hits.any()


class TestCutBand:
    def test_scattered_hits_close_into_a_band_on_labelled_atlas(self) -> None:
        hits = np.zeros(SHAPE, bool)
        hits[60:140:3, 100:112:3] = True
        labelled = _box(slice(40, 120), slice(50, 190))

        band = cut_band(hits, _labelled(labelled), VENTRICLE_IDS, LENGTHS)

        np.testing.assert_array_equal(band, _box(slice(60, 120), slice(100, 110)))

    def test_band_keeps_clear_of_atlas_ventricles(self) -> None:
        hits = _box(slice(60, 140), slice(100, 112))
        labels = _labelled(_box(*SECTION))
        labels[95:105, 100:112] = VENTRICLE

        band = cut_band(hits, labels, VENTRICLE_IDS, LENGTHS)

        reach = LENGTHS.ventricle_margin // 2
        assert not band[95 - reach : 105 + reach].any()
        np.testing.assert_array_equal(band[60 : 95 - reach, 100:112], True)
        np.testing.assert_array_equal(band[105 + reach : 140, 100:112], True)


class TestThinCut:
    BAND = (slice(88, 112), slice(40, 200))

    @staticmethod
    def _ridge() -> BoolImage:
        """A dark line that wanders up and down inside the band, one pixel per column."""
        ridge = np.zeros(SHAPE, bool)
        columns = np.arange(SHAPE[1])
        ridge[np.rint(100 + 7 * np.sin(columns / 14.0)).astype(int), columns] = True
        return ridge

    @classmethod
    def _atlas(cls) -> NDArray[np.uint8]:
        return np.where(cls._ridge(), DARK, BRIGHT).astype(np.uint8)

    def test_thick_band_becomes_a_line_of_the_cut_width(self) -> None:
        band = _box(*self.BAND)

        cut = thin_cut(band, self._atlas(), LENGTHS)

        assert cut.any()
        assert not (cut & ~band).any()
        assert _widest_px(band) > 4 * LENGTHS.width
        assert _widest_px(cut) <= LENGTHS.width

    def test_line_spans_the_band_from_end_to_end_in_one_piece(self) -> None:
        band = _box(*self.BAND)
        band_width = self.BAND[0].stop - self.BAND[0].start

        cut = thin_cut(band, self._atlas(), LENGTHS)

        columns = np.flatnonzero(cut.any(axis=0))
        assert columns.min() <= self.BAND[1].start + band_width
        assert columns.max() >= self.BAND[1].stop - band_width
        np.testing.assert_array_equal(np.diff(columns), 1)
        assert cv2.connectedComponents(cut.astype(np.uint8))[0] == 2

    def test_line_follows_the_dark_ridge_of_the_atlas(self) -> None:
        band = _box(*self.BAND)

        cut = thin_cut(band, self._atlas(), LENGTHS)

        columns = np.flatnonzero(cut.any(axis=0))
        between_the_ends = np.zeros(SHAPE, bool)
        between_the_ends[:, columns.min() + LENGTHS.width : columns.max() - LENGTHS.width] = True
        ridge = self._ridge() & between_the_ends
        assert ridge.sum() > 100
        assert (cut & ridge).sum() >= 0.95 * ridge.sum()

    def test_width_can_be_chosen(self) -> None:
        band = _box(*self.BAND)

        cut = thin_cut(band, self._atlas(), replace(LENGTHS, width=9))

        assert LENGTHS.width < _widest_px(cut) <= 9

    def test_component_below_the_smallest_band_is_dropped(self) -> None:
        speck = _box(slice(20, 27), slice(20, 28))
        assert speck.sum() < LENGTHS.min_band
        band = _box(*self.BAND) | speck

        cut = thin_cut(band, self._atlas(), LENGTHS)

        assert cut.any()
        assert not (cut & speck).any()

    def test_compact_component_with_no_line_to_follow_is_kept_whole(self) -> None:
        blob = _box(slice(20, 31), slice(20, 31))
        assert blob.sum() >= LENGTHS.min_band

        cut = thin_cut(blob, self._atlas(), LENGTHS)

        np.testing.assert_array_equal(cut, blob)

    def test_every_band_is_thinned_on_its_own(self) -> None:
        second = _box(slice(150, 174), slice(40, 200))
        band = _box(*self.BAND) | second

        cut = thin_cut(band, self._atlas(), LENGTHS)

        np.testing.assert_array_equal(
            cut & _box(slice(0, 130), slice(0, 240)),
            thin_cut(_box(*self.BAND), self._atlas(), LENGTHS),
        )
        assert (cut & second).any()
        assert _widest_px(cut & second) <= LENGTHS.width

    def test_empty_band_gives_no_cut(self) -> None:
        assert not thin_cut(np.zeros(SHAPE, bool), self._atlas(), LENGTHS).any()


class TestLocateCut:
    def test_torn_pixels_become_a_thin_cut_where_they_land_in_the_atlas(
        self, section: BoolImage, tear: BoolImage
    ) -> None:
        atlas_labels = _labelled(section)
        atlas = np.where(section, BRIGHT, 0).astype(np.uint8)
        atlas[:, 119] = DARK
        shift = sitk.TranslationTransform(2, (4.0, 0.0))

        cut = locate_cut(tear, shift, atlas, atlas_labels, VENTRICLE_IDS, LENGTHS)

        landed = _box(slice(40, 160), slice(114, 126))
        assert cut.any()
        assert not (cut & ~landed).any()
        assert _widest_px(cut) <= LENGTHS.width
        rows = np.flatnonzero(cut.any(axis=1))
        assert rows.min() <= 40 + 12 and rows.max() >= 160 - 12
        assert cut[60:140, 119].all()

    def test_tear_that_lands_on_an_atlas_ventricle_needs_no_cut(
        self, section: BoolImage, tear: BoolImage
    ) -> None:
        atlas_labels = _labelled(section)
        atlas_labels[tear] = VENTRICLE
        atlas = np.where(section, BRIGHT, 0).astype(np.uint8)

        still = sitk.TranslationTransform(2)

        cut = locate_cut(tear, still, atlas, atlas_labels, VENTRICLE_IDS, LENGTHS)

        assert not cut.any()


class TestApplyCut:
    def test_atlas_and_labels_are_emptied_along_the_cut(
        self, section: BoolImage, tear: BoolImage
    ) -> None:
        atlas = np.full(SHAPE, BRIGHT, np.uint8)
        atlas_labels = _labelled(section, STRIATUM)

        cut_atlas, cut_labels = apply_cut(atlas, atlas_labels, tear)

        assert not cut_atlas[tear].any() and not cut_labels[tear].any()
        np.testing.assert_array_equal(cut_atlas[~tear], atlas[~tear])
        np.testing.assert_array_equal(cut_labels[~tear], atlas_labels[~tear])
        assert cut_atlas.dtype == np.uint8 and cut_labels.dtype == np.uint32
        assert atlas[tear].all() and atlas_labels[tear].all()


class TestClearGaps:
    def test_labels_come_off_the_gaps_and_ventricle_labels_stay(
        self, section: BoolImage, tear: BoolImage
    ) -> None:
        labels = _labelled(section, STRIATUM)
        labels[40:100, 100:116] = VENTRICLE
        labels[100:160, 116:130] = CANAL

        cleared = clear_gaps(labels, tear, VENTRICLE_IDS)

        on_ventricle = np.isin(labels, VENTRICLE_IDS)
        assert (tear & on_ventricle).any() and (tear & ~on_ventricle).any()
        assert not cleared[tear & ~on_ventricle].any()
        np.testing.assert_array_equal(cleared[tear & on_ventricle], labels[tear & on_ventricle])
        np.testing.assert_array_equal(cleared[~tear], labels[~tear])
        assert cleared.dtype == np.uint32
        assert labels[tear].all()

    def test_without_gaps_the_labels_are_unchanged(self, section: BoolImage) -> None:
        labels = _labelled(section)

        np.testing.assert_array_equal(
            clear_gaps(labels, np.zeros(SHAPE, bool), VENTRICLE_IDS), labels
        )


class TestTissueFit:
    def test_labels_that_cover_the_tissue_exactly_fit_fully(self, section: BoolImage) -> None:
        assert tissue_fit(_labelled(section), section) == 1.0

    def test_fit_is_the_dice_overlap_of_the_labelled_area_and_the_tissue(self) -> None:
        tissue = _box(slice(40, 160), slice(50, 150))
        labelled = _box(slice(40, 160), slice(100, 200))

        assert tissue_fit(_labelled(labelled), tissue) == pytest.approx(0.5, abs=1e-12)

    def test_labels_off_the_tissue_lower_the_fit(self, section: BoolImage, tear: BoolImage) -> None:
        tissue = section & ~tear

        over_the_tear = tissue_fit(_labelled(section), tissue)

        assert over_the_tear < tissue_fit(_labelled(tissue), tissue) == 1.0

    def test_it_is_the_outline_measure_sections_are_scored_with(
        self, section: BoolImage, tear: BoolImage
    ) -> None:
        labels, tissue = _labelled(section), section & ~tear

        assert tissue_fit(labels, tissue) == outline_dice(labels, tissue)

    def test_nothing_labelled_and_no_tissue_fit_as_zero(self) -> None:
        empty = np.zeros(SHAPE, bool)

        assert tissue_fit(_labelled(empty), empty) == 0.0


class TestPickCandidate:
    MARGIN = 0.005

    @staticmethod
    def _pick(
        fit_first: float,
        kept: tuple[float, float | None],
        refit: tuple[float, float | None],
        margin: float = MARGIN,
    ) -> Candidate:
        """Choose between cut candidates given as (fit, brightness explained)."""
        return pick_candidate(
            fit_first=fit_first,
            fit_cut=kept[0],
            fit_cut_refit=refit[0],
            explained_cut=kept[1],
            explained_cut_refit=refit[1],
            margin=margin,
        )

    def test_candidate_that_explains_more_wins_though_the_other_fits_better(self) -> None:
        assert self._pick(0.93, (0.97, 0.48), (0.99, 0.38)) is Candidate.CUT
        assert self._pick(0.93, (0.99, 0.38), (0.97, 0.48)) is Candidate.CUT_REFIT

    def test_candidates_that_explain_alike_give_the_kept_affine_whatever_their_fits(self) -> None:
        assert self._pick(0.93, (0.97, 0.4), (0.99, 0.4)) is Candidate.CUT
        assert self._pick(0.93, (0.99, 0.4), (0.97, 0.4)) is Candidate.CUT

    @pytest.mark.parametrize(
        ("explained_cut", "explained_cut_refit"),
        [(None, 0.2), (0.2, None), (None, None)],
        ids=["kept affine", "fitted again", "both"],
    )
    def test_better_fit_wins_when_the_brightness_explained_is_unknown(
        self, explained_cut: float | None, explained_cut_refit: float | None
    ) -> None:
        def pick(fit_cut: float, fit_cut_refit: float) -> Candidate:
            return self._pick(0.93, (fit_cut, explained_cut), (fit_cut_refit, explained_cut_refit))

        assert pick(0.98, 0.97) is Candidate.CUT
        assert pick(0.97, 0.98) is Candidate.CUT_REFIT
        assert pick(0.97, 0.97) is Candidate.CUT

    def test_winner_within_the_margin_below_the_first_pass_is_used(self) -> None:
        assert self._pick(0.96, (0.9575, 0.5), (0.94, 0.3)) is Candidate.CUT
        assert self._pick(0.96, (0.94, 0.3), (0.9575, 0.5)) is Candidate.CUT_REFIT

    def test_winner_worse_by_more_than_the_margin_is_refused_though_the_other_fits(self) -> None:
        assert self._pick(0.96, (0.954, 0.5), (0.99, 0.3)) is Candidate.FIRST
        assert self._pick(0.96, (0.99, 0.3), (0.954, 0.5)) is Candidate.FIRST
        assert self._pick(0.96, (0.954, None), (0.95, None)) is Candidate.FIRST

    def test_margin_is_the_one_given(self) -> None:
        assert self._pick(0.96, (0.954, 0.5), (0.95, 0.3), margin=0.01) is Candidate.CUT
        assert self._pick(0.96, (0.9599, 0.5), (0.95, 0.3), margin=0.0) is Candidate.FIRST

    def test_candidates_carry_their_names(self) -> None:
        assert [candidate.value for candidate in Candidate] == ["first", "cut", "cut_refit"]
