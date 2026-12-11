"""The regions of an atlas as a tree, for counts that are added up along it.

A structure map gives every region the ids from the root of the atlas down to
the region itself. `RegionHierarchy` reads the tree off those paths:
which regions a label counts for, how deep each region lies and which of them
have nothing below them.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from belljar.atlas.source import LOST_IN_WARP_ID, id_path

if TYPE_CHECKING:
    from collections.abc import Mapping

__all__ = ["Region", "RegionHierarchy", "is_layer", "layer_parents"]


def is_layer(name: str) -> bool:
    """Tell whether a region is a layer of the area above it, going by its name."""
    return "layer" in name.lower()


def layer_parents(structure_map: Mapping[int, Mapping[str, Any]]) -> dict[int, int]:
    """Return, for each layer of an atlas, the id of the region directly above it.

    Args:
        structure_map: Structure id -> entry with ``name`` and ``id_path``,
            as `belljar.atlas.source.AtlasSource.structure_map` gives it.

    Returns:
        Layer id -> the id before its own in its ``id_path``, for every
        region that `is_layer` and has a region above it.
    """
    parents: dict[int, int] = {}
    for structure_id, entry in structure_map.items():
        path = id_path(entry)
        if is_layer(str(entry["name"])) and len(path) > 1:
            parents[int(structure_id)] = path[-2]
    return parents


@dataclass(frozen=True)
class Region:
    """One region that counts are reported for.

    Attributes:
        region_id: Id of the region in the atlas.
        acronym: Its acronym.
        name: Its name.
        parent_acronym: Acronym of the nearest region above it that counts
            are reported for; empty for a region with none.
        depth: Level of the region in the atlas, the root being 0.
        is_leaf: Whether no region below it is reported.
        path: Ids of the reported regions from the outermost down to this
            one, which is the last.
    """

    region_id: int
    acronym: str
    name: str
    parent_acronym: str
    depth: int
    is_leaf: bool
    path: tuple[int, ...]


class RegionHierarchy:
    """The regions counts are reported for, and the region each label counts under.

    Label 0, the pixels no structure was warped onto, is no region. A region
    whose ancestors are missing from the structure map keeps its level in the
    atlas and takes the nearest ancestor the map has as its parent.

    Args:
        structure_map: Structure id -> entry with ``name``, ``acronym`` and
            ``id_path``, as `belljar.atlas.source.AtlasSource.structure_map`
            gives it.
        include_layers: Whether layers are regions of their own. When False,
            a region that `is_layer` is reported under the nearest
            region above it that is not a layer; a layer with no such region
            above it stays a region.
    """

    def __init__(
        self, structure_map: Mapping[int, Mapping[str, Any]], include_layers: bool
    ) -> None:
        entries = {
            int(structure_id): entry
            for structure_id, entry in structure_map.items()
            if int(structure_id) != LOST_IN_WARP_ID
        }
        id_paths = {
            structure_id: id_path(entry)
            for structure_id, entry in entries.items()
        }
        ancestors = {
            structure_id: tuple(
                ancestor for ancestor in id_path if ancestor != structure_id and ancestor in entries
            )
            for structure_id, id_path in id_paths.items()
        }

        self._reported_as: dict[int, int] = {}
        for structure_id, entry in entries.items():
            target = structure_id
            if not include_layers and is_layer(str(entry["name"])):
                above = [
                    ancestor
                    for ancestor in ancestors[structure_id]
                    if not is_layer(str(entries[ancestor]["name"]))
                ]
                target = above[-1] if above else structure_id
            self._reported_as[structure_id] = target

        reported = set(self._reported_as.values())
        paths = {
            structure_id: (
                *(ancestor for ancestor in ancestors[structure_id] if ancestor in reported),
                structure_id,
            )
            for structure_id in reported
        }
        with_regions_below = {ancestor for path in paths.values() for ancestor in path[:-1]}
        self.regions: dict[int, Region] = {
            structure_id: Region(
                region_id=structure_id,
                acronym=str(entries[structure_id]["acronym"]),
                name=str(entries[structure_id]["name"]),
                parent_acronym=str(entries[path[-2]]["acronym"]) if len(path) > 1 else "",
                depth=max(len(id_paths[structure_id]) - 1, 0),
                is_leaf=structure_id not in with_regions_below,
                path=path,
            )
            for structure_id, path in sorted(paths.items(), key=lambda item: item[1])
        }
        self._id_of_acronym = {
            str(entry["acronym"]): structure_id for structure_id, entry in entries.items()
        }

    def region_of_label(self, label: int) -> Region | None:
        """Return the region a pixel or a cell with this label counts under first.

        Returns:
            The region of the label, or the one a layer is reported under;
            None for label 0 and for a label the structure map does not have.
        """
        reported_as = self._reported_as.get(label)
        return None if reported_as is None else self.regions[reported_as]

    def region_of_acronym(self, acronym: str) -> Region | None:
        """Return the region the structure with this acronym counts under; None without one."""
        structure_id = self._id_of_acronym.get(acronym)
        return None if structure_id is None else self.region_of_label(structure_id)
