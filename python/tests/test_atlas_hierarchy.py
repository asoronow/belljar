"""The tree of regions that counts are added up along."""

from __future__ import annotations

from typing import Any

from belljar.atlas.hierarchy import RegionHierarchy, is_layer
from belljar.atlas.source import lost_in_warp_entry
from tests.count_synthetic import AREA_A, AREA_B, LAYER_1, LAYER_2, ROOT, STRUCTURES


def _acronyms(hierarchy: RegionHierarchy) -> list[str]:
    return [region.acronym for region in hierarchy.regions.values()]


class TestWithLayers:
    def test_regions_are_listed_from_the_root_down(self) -> None:
        hierarchy = RegionHierarchy(STRUCTURES, include_layers=True)

        assert _acronyms(hierarchy) == ["root", "A", "A1", "A2", "B"]

    def test_region_knows_its_parent_its_level_and_whether_anything_is_below_it(self) -> None:
        regions = RegionHierarchy(STRUCTURES, include_layers=True).regions

        assert (regions[ROOT].parent_acronym, regions[ROOT].depth) == ("", 0)
        assert (regions[AREA_A].parent_acronym, regions[AREA_A].depth) == ("root", 1)
        assert (regions[LAYER_1].parent_acronym, regions[LAYER_1].depth) == ("A", 2)
        assert {region.acronym for region in regions.values() if region.is_leaf} == {
            "A1",
            "A2",
            "B",
        }

    def test_label_counts_for_its_region_and_every_region_above(self) -> None:
        hierarchy = RegionHierarchy(STRUCTURES, include_layers=True)

        layer = hierarchy.region_of_label(LAYER_2)

        assert layer is not None
        assert layer.path == (ROOT, AREA_A, LAYER_2)


class TestWithoutLayers:
    def test_layers_are_no_regions_and_count_for_the_area_above_them(self) -> None:
        hierarchy = RegionHierarchy(STRUCTURES, include_layers=False)

        assert _acronyms(hierarchy) == ["root", "A", "B"]
        for layer in (LAYER_1, LAYER_2):
            region = hierarchy.region_of_label(layer)
            assert region is not None and region.acronym == "A"
        by_acronym = hierarchy.region_of_acronym("A1")
        assert by_acronym is not None and by_acronym.region_id == AREA_A

    def test_area_whose_only_regions_below_are_layers_is_a_leaf(self) -> None:
        regions = RegionHierarchy(STRUCTURES, include_layers=False).regions

        assert regions[AREA_A].is_leaf and regions[AREA_B].is_leaf
        assert not regions[ROOT].is_leaf

    def test_layer_of_a_layer_counts_for_the_nearest_region_that_is_none(self) -> None:
        structures: dict[int, dict[str, Any]] = {
            **STRUCTURES,
            13: {"name": "Area A, layer 2a", "acronym": "A2a", "id_path": "997/10/12/13"},
        }

        region = RegionHierarchy(structures, include_layers=False).region_of_label(13)

        assert region is not None and region.acronym == "A"

    def test_layer_with_no_region_above_it_stays_a_region(self) -> None:
        structures = {7: {"name": "Molecular layer", "acronym": "mo", "id_path": "7"}}

        hierarchy = RegionHierarchy(structures, include_layers=False)

        assert _acronyms(hierarchy) == ["mo"]


class TestOddStructureMaps:
    def test_label_0_and_labels_the_map_does_not_have_are_no_regions(self) -> None:
        hierarchy = RegionHierarchy({**STRUCTURES, 0: lost_in_warp_entry()}, include_layers=True)

        assert 0 not in hierarchy.regions
        assert hierarchy.region_of_label(0) is None
        assert hierarchy.region_of_label(4242) is None
        assert hierarchy.region_of_acronym("LIW") is None
        assert hierarchy.region_of_acronym("nowhere") is None

    def test_region_whose_ancestors_the_map_lacks_keeps_its_level_and_has_no_parent(self) -> None:
        structures = {
            5: {"name": "Top", "acronym": "TOP", "id_path": "997/8/5"},
            6: {"name": "Under top", "acronym": "UND", "id_path": "997/8/5/6"},
        }

        regions = RegionHierarchy(structures, include_layers=True).regions

        assert (regions[5].parent_acronym, regions[5].depth, regions[5].path) == ("", 2, (5,))
        assert (regions[6].parent_acronym, regions[6].depth, regions[6].path) == ("TOP", 3, (5, 6))


def test_layer_is_told_by_its_name_whatever_the_case() -> None:
    assert is_layer("Primary visual area, Layer 6a")
    assert not is_layer("Primary visual area")
