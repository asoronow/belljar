"""Colouring of a label image by the structure map of its atlas."""

from __future__ import annotations

from typing import Any

import numpy as np

from belljar.atlas.file_provider import load_structure_map
from belljar.atlas.structures import colorize_annotation

LARGE_IDS = (2**24 + 1, 2**24 + 2, 484682520, 2**32 - 1)
STRUCTURES: dict[int, dict[str, Any]] = {
    0: {"color": (0, 0, 0)},
    7: {"color": (10, 20, 30)},
    315: {"color": (0, 200, 0)},
    2**24 + 1: {"color": (200, 0, 0)},
    2**24 + 2: {"color": (0, 0, 200)},
    484682520: {"color": (17, 34, 51)},
    2**32 - 1: {"color": (255, 255, 255)},
    # A structure no pixel of the image carries.
    999: {"color": (1, 2, 3)},
}
NOT_IN_THE_MAP = 2**24 + 3


def _compared_with_every_structure(
    labels: np.ndarray, structure_map: dict[int, dict[str, Any]]
) -> np.ndarray:
    """The colours by the definition: each structure of the map painted where its id is."""
    colours = np.zeros((*labels.shape, 3), dtype=np.uint8)
    for structure_id, entry in structure_map.items():
        colours[labels == structure_id] = entry["color"]
    return colours


def _label_image(ids: list[int], shape: tuple[int, int] = (60, 80)) -> np.ndarray:
    return np.random.default_rng(3).choice(np.array(ids, dtype=np.uint32), size=shape)


def test_every_pixel_gets_the_colour_of_its_structure() -> None:
    labels = _label_image([0, 7, 315, *LARGE_IDS])

    colours = colorize_annotation(labels, STRUCTURES)

    assert colours.dtype == np.uint8 and colours.shape == (*labels.shape, 3)
    np.testing.assert_array_equal(colours, _compared_with_every_structure(labels, STRUCTURES))
    for structure_id in (7, 315, *LARGE_IDS):
        assert (labels == structure_id).any()
        assert (colours[labels == structure_id] == STRUCTURES[structure_id]["color"]).all()


def test_ids_a_float_cannot_tell_apart_keep_their_own_colours() -> None:
    first, second = 2**24 + 1, 2**24 + 2
    assert np.float32(first) == np.float32(second - 1) == np.float32(2**24)
    labels = _label_image([first, second])

    colours = colorize_annotation(labels, STRUCTURES)

    assert (colours[labels == first] == (200, 0, 0)).all()
    assert (colours[labels == second] == (0, 0, 200)).all()


def test_id_that_is_not_in_the_structure_map_is_left_black() -> None:
    labels = _label_image([7, NOT_IN_THE_MAP, 2**24 + 1])

    colours = colorize_annotation(labels, STRUCTURES)

    assert (labels == NOT_IN_THE_MAP).any()
    assert not colours[labels == NOT_IN_THE_MAP].any()
    np.testing.assert_array_equal(colours, _compared_with_every_structure(labels, STRUCTURES))


def test_image_of_one_id_and_image_without_pixels_are_coloured() -> None:
    one_id = np.full((5, 4), 315, np.uint32)

    assert (colorize_annotation(one_id, STRUCTURES) == (0, 200, 0)).all()
    assert colorize_annotation(np.zeros((0, 4), np.uint32), STRUCTURES).shape == (0, 4, 3)


def test_labels_of_another_integer_type_are_coloured_alike() -> None:
    labels = _label_image([0, 7, 315, 484682520])

    np.testing.assert_array_equal(
        colorize_annotation(labels.astype(np.int64), STRUCTURES),
        colorize_annotation(labels, STRUCTURES),
    )


def test_structure_map_of_the_atlas_colours_as_comparing_with_each_of_its_structures() -> None:
    structure_map = load_structure_map()
    ids = [0, NOT_IN_THE_MAP, *list(structure_map)[::9]]
    labels = _label_image(ids, shape=(120, 150))

    colours = colorize_annotation(labels, structure_map)

    assert max(structure_map) > 2**24
    np.testing.assert_array_equal(colours, _compared_with_every_structure(labels, structure_map))
