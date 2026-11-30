"""Tests for the atlas structure groups used in scoring."""

from __future__ import annotations

import numpy as np
import pytest

from belljar.evaluation.structures import (
    DICE_GROUP_ROOTS,
    LAYER_NAMES,
    StructureGroups,
)
from tests import evaluation_synthetic as syn


@pytest.fixture(scope="module")
def groups() -> StructureGroups:
    return StructureGroups.from_structure_map(syn.synthetic_structure_map())


def _ids(array: np.ndarray) -> set[int]:
    return {int(i) for i in array}


class TestStructureGroups:
    def test_arrays_are_int64(self, groups: StructureGroups) -> None:
        arrays = [
            groups.isocortex,
            groups.sensory_cortex,
            groups.dentate_granule,
            groups.ventricles,
            groups.fiber_tracts,
            groups.any_region_layer_1,
            groups.any_region_layer_2_3,
            *groups.layers,
            *groups.named_groups.values(),
        ]
        assert all(a.dtype == np.int64 and a.ndim == 1 for a in arrays)

    def test_isocortex_holds_itself_and_descendants(self, groups: StructureGroups) -> None:
        iso = _ids(groups.isocortex)
        assert {syn.ISOCORTEX, syn.SOMATOSENSORY, syn.VISUAL, syn.MOTOR, syn.SS_L4} <= iso
        assert syn.MOTOR_L6A in iso
        assert not iso & {syn.ENTORHINAL_L1, syn.DENTATE_GRANULE, syn.CAUDOPUTAMEN, 0, syn.ROOT}

    def test_layers_are_isocortex_structures_matched_by_name_ending(
        self, groups: StructureGroups
    ) -> None:
        assert _ids(groups.layer_1) == {syn.SS_L1, syn.VIS_L1, syn.MOTOR_L1}
        assert _ids(groups.layer_2_3) == {syn.SS_L23, syn.VIS_L2, syn.VIS_L3, syn.MOTOR_L23}
        assert _ids(groups.layer_4) == {syn.SS_L4, syn.VIS_L4}
        assert _ids(groups.layer_5) == {syn.SS_L5, syn.VIS_L5, syn.MOTOR_L5}
        assert _ids(groups.layer_6) == {syn.SS_L6A, syn.SS_L6B, syn.VIS_L6, syn.MOTOR_L6A}

    def test_layers_run_from_pia_to_white_matter(self, groups: StructureGroups) -> None:
        assert LAYER_NAMES == (
            "Ctx layer 1",
            "Ctx layer 2/3",
            "Ctx layer 4",
            "Ctx layer 5",
            "Ctx layer 6",
        )
        expected = (
            groups.layer_1,
            groups.layer_2_3,
            groups.layer_4,
            groups.layer_5,
            groups.layer_6,
        )
        assert len(groups.layers) == 5
        for got, want in zip(groups.layers, expected, strict=True):
            assert got is want

    def test_any_region_sets_reach_outside_the_isocortex(self, groups: StructureGroups) -> None:
        assert _ids(groups.any_region_layer_1) == _ids(groups.layer_1) | {syn.ENTORHINAL_L1}
        assert _ids(groups.any_region_layer_2_3) == _ids(groups.layer_2_3) | {syn.ENTORHINAL_L2}

    def test_sensory_cortex_is_somatosensory_and_visual(self, groups: StructureGroups) -> None:
        sensory = _ids(groups.sensory_cortex)
        assert {syn.SOMATOSENSORY, syn.VISUAL, syn.SS_L4, syn.VIS_L6} <= sensory
        assert not sensory & {syn.MOTOR, syn.MOTOR_L1, syn.ISOCORTEX}

    def test_dentate_granule_layer(self, groups: StructureGroups) -> None:
        assert _ids(groups.dentate_granule) == {syn.DENTATE_GRANULE}

    def test_ventricles_and_fiber_tracts(self, groups: StructureGroups) -> None:
        assert _ids(groups.ventricles) == {syn.VENTRICLES, syn.LATERAL_VENTRICLE}
        assert _ids(groups.fiber_tracts) == {syn.FIBER_TRACTS, syn.CORPUS_CALLOSUM}

    def test_named_groups_are_the_ten_dice_structures(self, groups: StructureGroups) -> None:
        assert list(groups.named_groups) == list(DICE_GROUP_ROOTS)
        assert list(DICE_GROUP_ROOTS.items()) == [
            ("Isocortex", 315),
            ("Hippocampal formation", 1089),
            ("Dentate gyrus", 726),
            ("Ammon's horn", 375),
            ("Thalamus", 549),
            ("Hypothalamus", 1097),
            ("Midbrain", 313),
            ("Striatum", 477),
            ("Fiber tracts", 1009),
            ("Ventricles", 73),
        ]
        named = groups.named_groups
        assert _ids(named["Isocortex"]) == _ids(groups.isocortex)
        assert _ids(named["Dentate gyrus"]) == {
            syn.DENTATE_GYRUS,
            syn.DENTATE_GRANULE,
            syn.DENTATE_MOLECULAR,
        }
        assert _ids(named["Ammon's horn"]) == {syn.AMMONS_HORN, syn.CA1}
        assert _ids(named["Striatum"]) == {syn.STRIATUM, syn.CAUDOPUTAMEN}
        assert _ids(named["Fiber tracts"]) == _ids(groups.fiber_tracts)
        assert _ids(named["Ventricles"]) == _ids(groups.ventricles)
        assert {syn.ENTORHINAL_L1, syn.DENTATE_GRANULE, syn.CA1} <= _ids(
            named["Hippocampal formation"]
        )

    def test_dice_structures_lists_groups_then_layers(self, groups: StructureGroups) -> None:
        assert list(groups.dice_structures) == [*DICE_GROUP_ROOTS, *LAYER_NAMES]
        assert groups.dice_structures["Ctx layer 4"] is groups.layer_4

    def test_id_paths_with_surrounding_slashes(self) -> None:
        structure_map = {
            315: {"name": "Isocortex", "id_path": "/997/8/315/"},
            9: {"name": "Somewhere, layer 4", "id_path": "/997/8/315/9/"},
        }
        groups = StructureGroups.from_structure_map(structure_map)
        assert _ids(groups.isocortex) == {315, 9}
        assert _ids(groups.layer_4) == {9}


class TestMissing:
    def test_complete_atlas_has_nothing_missing(self, groups: StructureGroups) -> None:
        assert groups.missing() == []

    def test_names_the_groups_an_atlas_lacks(self) -> None:
        structure_map = syn.synthetic_structure_map()
        without_sensory_or_thalamus = {
            structure_id: entry
            for structure_id, entry in structure_map.items()
            if f"/{syn.SOMATOSENSORY}" not in entry["id_path"]
            and f"/{syn.VISUAL}" not in entry["id_path"]
            and structure_id != syn.THALAMUS
        }
        groups = StructureGroups.from_structure_map(without_sensory_or_thalamus)
        # Layer 4 exists only in the two sensory areas of the synthetic atlas.
        assert groups.missing() == ["layer_4", "sensory_cortex", "Thalamus"]

    def test_an_atlas_with_other_ids_misses_every_ancestor_group(self) -> None:
        shifted = {
            structure_id + 5000: {
                **entry,
                "id_path": "/".join(str(int(part) + 5000) for part in entry["id_path"].split("/")),
            }
            for structure_id, entry in syn.synthetic_structure_map().items()
        }
        missing = StructureGroups.from_structure_map(shifted).missing()
        assert missing == [
            "isocortex",
            "layer_1",
            "layer_2_3",
            "layer_4",
            "layer_5",
            "layer_6",
            "sensory_cortex",
            "ventricles",
            "fiber_tracts",
            *DICE_GROUP_ROOTS,
        ]


def test_package_exports_the_names_results_are_keyed_by() -> None:
    import belljar.evaluation as evaluation
    from belljar.evaluation import metrics

    assert evaluation.LAYER_NAMES is LAYER_NAMES
    assert evaluation.LAYER_INTERFACES is metrics.LAYER_INTERFACES
    assert evaluation.BRAIN_OUTLINE == "Brain outline"
    assert sorted(evaluation.__all__) == sorted(set(evaluation.__all__))
    assert all(hasattr(evaluation, name) for name in evaluation.__all__)
    assert not hasattr(evaluation, "fixtures")
