"""Groups of atlas structure ids that the registration scores are computed over.

A label image holds one atlas structure id per pixel. Scoring never looks at a
single id; it looks at sets of them: every structure inside the isocortex,
every "layer 4" of every cortical area, and so on. ``StructureGroups`` derives
those sets once from an atlas structure map.
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    from numpy.typing import NDArray

    IdArray = NDArray[np.int64]

ISOCORTEX_ID = 315
PRIMARY_SOMATOSENSORY_ID = 322
PRIMARY_VISUAL_ID = 385
VENTRICLES_ID = 73
FIBER_TRACTS_ID = 1009

DICE_GROUP_ROOTS: dict[str, int] = {
    "Isocortex": ISOCORTEX_ID,
    "Hippocampal formation": 1089,
    "Dentate gyrus": 726,
    "Ammon's horn": 375,
    "Thalamus": 549,
    "Hypothalamus": 1097,
    "Midbrain": 313,
    "Striatum": 477,
    "Fiber tracts": FIBER_TRACTS_ID,
    "Ventricles": VENTRICLES_ID,
}

LAYER_NAMES: tuple[str, ...] = (
    "Ctx layer 1",
    "Ctx layer 2/3",
    "Ctx layer 4",
    "Ctx layer 5",
    "Ctx layer 6",
)

_LAYER_1_SUFFIXES = ("layer 1",)
_LAYER_2_3_SUFFIXES = ("layer 2/3", "layer 2", "layer 3")
_LAYER_4_SUFFIXES = ("layer 4",)
_LAYER_5_SUFFIXES = ("layer 5",)
_LAYER_6_SUFFIXES = ("layer 6a", "layer 6b", "layer 6")

_DENTATE_GRANULE_NAME = "dentate gyrus, granule cell layer"


@dataclass(frozen=True, eq=False)
class StructureGroups:
    """Sets of structure ids, each a one-dimensional int64 array.

    Attributes:
        isocortex: The isocortex and everything below it in the ontology.
        layer_1: Isocortex structures whose name ends with "layer 1".
        layer_2_3: Isocortex structures whose name ends with "layer 2/3",
            "layer 2" or "layer 3".
        layer_4: Isocortex structures whose name ends with "layer 4".
        layer_5: Isocortex structures whose name ends with "layer 5".
        layer_6: Isocortex structures whose name ends with "layer 6a",
            "layer 6b" or "layer 6".
        sensory_cortex: Primary somatosensory and primary visual areas with
            their descendants, the cortex where layer 4 is a distinct band.
        dentate_granule: The granule cell layer of the dentate gyrus.
        ventricles: The ventricular system and its descendants.
        fiber_tracts: The fiber tracts and their descendants.
        named_groups: The ten large structures Dice is reported for, keyed by
            display name in the order of ``DICE_GROUP_ROOTS``.
        any_region_layer_1: Every structure whose name contains "layer 1":
            the isocortex layers plus the entorhinal, olfactory and
            cortical-amygdala ones.
        any_region_layer_2_3: Every structure whose name contains
            "layer 2/3", "layer 2" or "layer 3", over the same regions.
    """

    isocortex: IdArray
    layer_1: IdArray
    layer_2_3: IdArray
    layer_4: IdArray
    layer_5: IdArray
    layer_6: IdArray
    sensory_cortex: IdArray
    dentate_granule: IdArray
    ventricles: IdArray
    fiber_tracts: IdArray
    named_groups: Mapping[str, IdArray]
    # These two match by name alone, so on top of the isocortex they hold the
    # entorhinal, olfactory and cortical-amygdala layers. They are a different
    # definition from layer_1 and layer_2_3, not a superset to prefer:
    # ``pooled_layer_contrast`` is defined over all layered tissue and reads
    # these; the other layer measures are defined on the isocortex.
    any_region_layer_1: IdArray
    any_region_layer_2_3: IdArray

    @property
    def layers(self) -> tuple[IdArray, IdArray, IdArray, IdArray, IdArray]:
        """The five cortical layer sets from the pia down, matching ``LAYER_NAMES``."""
        return (self.layer_1, self.layer_2_3, self.layer_4, self.layer_5, self.layer_6)

    @property
    def dice_structures(self) -> dict[str, IdArray]:
        """The named groups followed by the five cortical layers, keyed by display name."""
        return {**self.named_groups, **dict(zip(LAYER_NAMES, self.layers, strict=True))}

    def missing(self) -> list[str]:
        """Name the groups that the atlas has no structure for.

        An empty group makes every measure that reads it report None, exactly
        as a section without that tissue does. This tells the two apart: a
        mouse atlas with the expected ids returns an empty list.

        Returns:
            Field names of the empty id sets, in field order, followed by the
            display names of the empty entries of ``named_groups``.
        """
        id_sets = {
            field.name: getattr(self, field.name)
            for field in fields(self)
            if field.name != "named_groups"
        }
        return [name for name, ids in {**id_sets, **self.named_groups}.items() if ids.size == 0]

    @classmethod
    def from_structure_map(cls, structure_map: Mapping[int, Mapping[str, Any]]) -> StructureGroups:
        """Derive the groups from an atlas structure map.

        Args:
            structure_map: Structure id -> entry with at least ``name`` and
                ``id_path``, the slash-separated ids of the structure's
                ancestors ending in its own id (e.g. ``"997/8/567/688/695/315"``).
                ``AtlasProvider.structure_map`` returns this shape.

        Returns:
            The id groups found in the map. A group the atlas does not have is
            an empty array.
        """
        paths: dict[int, frozenset[int]] = {}
        names: dict[int, str] = {}
        for structure_id, entry in structure_map.items():
            key = int(structure_id)
            paths[key] = frozenset(int(part) for part in str(entry["id_path"]).split("/") if part)
            names[key] = str(entry["name"]).lower()

        def select(keep: Callable[[int], bool]) -> IdArray:
            return np.array([i for i in paths if keep(i)], dtype=np.int64)

        def within(ancestor: int) -> IdArray:
            return select(lambda i: ancestor in paths[i])

        def cortical_layer(suffixes: tuple[str, ...]) -> IdArray:
            return select(lambda i: ISOCORTEX_ID in paths[i] and names[i].endswith(suffixes))

        def name_contains(*fragments: str) -> IdArray:
            return select(lambda i: any(fragment in names[i] for fragment in fragments))

        return cls(
            isocortex=within(ISOCORTEX_ID),
            layer_1=cortical_layer(_LAYER_1_SUFFIXES),
            layer_2_3=cortical_layer(_LAYER_2_3_SUFFIXES),
            layer_4=cortical_layer(_LAYER_4_SUFFIXES),
            layer_5=cortical_layer(_LAYER_5_SUFFIXES),
            layer_6=cortical_layer(_LAYER_6_SUFFIXES),
            sensory_cortex=select(
                lambda i: PRIMARY_SOMATOSENSORY_ID in paths[i] or PRIMARY_VISUAL_ID in paths[i]
            ),
            dentate_granule=name_contains(_DENTATE_GRANULE_NAME),
            ventricles=within(VENTRICLES_ID),
            fiber_tracts=within(FIBER_TRACTS_ID),
            named_groups={name: within(root) for name, root in DICE_GROUP_ROOTS.items()},
            any_region_layer_1=name_contains(*_LAYER_1_SUFFIXES),
            any_region_layer_2_3=name_contains(*_LAYER_2_3_SUFFIXES),
        )
