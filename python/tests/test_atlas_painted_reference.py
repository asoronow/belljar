"""The reference slice painted from a label slice."""

from __future__ import annotations

import cv2
import numpy as np

from belljar.atlas.file_provider import load_structure_map
from belljar.atlas.painted_reference import BLUR_SIGMA_UM, paint_reference, structure_intensities

TUBEROMAMMILLARY = 1
GLOMERULAR_LAYER = 212
MAIN_OLFACTORY_BULB = 507
HIPPOCAMPAL_FORMATION = 1089
UNNAMED = 5


def _flat(structure_id: int) -> np.ndarray:
    return np.full((40, 40), structure_id, dtype=np.uint32)


def _median() -> float:
    return float(np.median(list(structure_intensities().values())))


class TestIntensities:
    def test_table_holds_one_intensity_per_structure_and_none_for_the_background(self) -> None:
        intensities = structure_intensities()

        assert len(intensities) == 687
        assert 0 not in intensities
        assert all(type(structure_id) is int for structure_id in intensities)
        assert all(0 < mean <= 255 for mean in intensities.values())

    def test_every_structure_with_an_intensity_is_one_of_the_2022_annotation(self) -> None:
        assert set(structure_intensities()) <= set(load_structure_map())


class TestPaintReference:
    def test_structure_takes_its_own_intensity(self) -> None:
        painted = paint_reference(_flat(TUBEROMAMMILLARY), load_structure_map(), 10.0)

        assert painted.dtype == np.float32
        np.testing.assert_allclose(painted, structure_intensities()[TUBEROMAMMILLARY], rtol=1e-5)

    def test_structure_without_one_takes_that_of_its_nearest_ancestor(self) -> None:
        structures = load_structure_map()
        assert GLOMERULAR_LAYER not in structure_intensities()
        assert structures[GLOMERULAR_LAYER]["id_path"].split("/")[-2:] == ["507", "212"]

        painted = paint_reference(_flat(GLOMERULAR_LAYER), structures, 10.0)

        np.testing.assert_allclose(
            painted, structure_intensities()[MAIN_OLFACTORY_BULB], rtol=1e-5
        )

    def test_structure_with_no_ancestor_that_has_one_takes_the_median(self) -> None:
        structures = {UNNAMED: {"id_path": f"3/4/{UNNAMED}"}}

        painted = paint_reference(_flat(UNNAMED), structures, 10.0)

        np.testing.assert_allclose(painted, _median(), rtol=1e-5)

    def test_structure_the_atlas_does_not_name_takes_the_median(self) -> None:
        painted = paint_reference(_flat(UNNAMED), {}, 10.0)

        np.testing.assert_allclose(painted, _median(), rtol=1e-5)

    def test_structure_the_atlas_does_not_name_still_takes_its_own_intensity(self) -> None:
        painted = paint_reference(_flat(TUBEROMAMMILLARY), {}, 10.0)

        np.testing.assert_allclose(painted, structure_intensities()[TUBEROMAMMILLARY], rtol=1e-5)

    def test_label_0_stays_0_and_the_blur_stays_inside_the_labels(self) -> None:
        labels = np.zeros((40, 40), dtype=np.uint32)
        labels[10:30, 10:30] = TUBEROMAMMILLARY

        painted = paint_reference(labels, load_structure_map(), 10.0)

        own = structure_intensities()[TUBEROMAMMILLARY]
        assert (painted[labels == 0] == 0).all()
        assert (painted[labels > 0] > 0).all()
        assert painted[10, 20] < own
        np.testing.assert_allclose(painted[20, 20], own, rtol=1e-5)

    def test_step_between_two_structures_is_blurred(self) -> None:
        labels = _flat(TUBEROMAMMILLARY)
        labels[:, 20:] = HIPPOCAMPAL_FORMATION
        low, high = sorted(
            structure_intensities()[structure_id]
            for structure_id in (TUBEROMAMMILLARY, HIPPOCAMPAL_FORMATION)
        )

        painted = paint_reference(labels, load_structure_map(), 10.0)

        beside_the_step = painted[20, 19:21]
        assert ((beside_the_step > low) & (beside_the_step < high)).all()
        far = 12
        np.testing.assert_allclose(
            sorted((painted[20, 20 - far], painted[20, 20 + far - 1])), (low, high), rtol=1e-4
        )

    def test_blur_is_15_micrometres_wide_which_is_one_and_a_half_pixels_of_10(self) -> None:
        labels = _flat(TUBEROMAMMILLARY)
        labels[:, 20:] = HIPPOCAMPAL_FORMATION
        intensities = structure_intensities()
        flat = np.where(
            labels == TUBEROMAMMILLARY,
            intensities[TUBEROMAMMILLARY],
            intensities[HIPPOCAMPAL_FORMATION],
        ).astype(np.float32)

        assert BLUR_SIGMA_UM == 15.0
        np.testing.assert_array_equal(
            paint_reference(labels, load_structure_map(), 10.0),
            cv2.GaussianBlur(flat, (0, 0), 1.5),
        )
        np.testing.assert_array_equal(
            paint_reference(labels, load_structure_map(), 20.0),
            cv2.GaussianBlur(flat, (0, 0), 0.75),
        )

    def test_same_labels_give_the_same_slice(self) -> None:
        labels = np.random.default_rng(3).choice(
            np.array(
                [0, TUBEROMAMMILLARY, GLOMERULAR_LAYER, UNNAMED, HIPPOCAMPAL_FORMATION],
                dtype=np.uint32,
            ),
            size=(60, 50),
        )
        structures = load_structure_map()

        np.testing.assert_array_equal(
            paint_reference(labels, structures, 10.0),
            paint_reference(labels.copy(), structures, 10.0),
        )
