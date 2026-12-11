"""What the pipeline asks of an atlas, whichever provider serves it."""

from __future__ import annotations

import threading
from abc import ABC, abstractmethod
from functools import cached_property
from typing import TYPE_CHECKING, Any, Generic, TypeVar, overload

from belljar.config import PAINTED_REFERENCE
from belljar.types import PositionAtlas

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    import numpy as np
    from numpy.typing import NDArray

    from belljar.io.verified_files import RegisteredFile

LOST_IN_WARP_ID = 0

LOADING = threading.RLock()
"""Held while any atlas reads its files: the viewer thread and the worker share one atlas."""

_Loaded = TypeVar("_Loaded")


class loaded_once(Generic[_Loaded]):  # noqa: N801
    """A property computed once per object, under `LOADING`.

    ``functools.cached_property`` takes no lock from Python 3.12 on, so two
    threads that ask at once would both load.
    """

    def __init__(self, load: Callable[[Any], _Loaded]) -> None:
        self._load = load
        self._name = load.__name__
        self.__doc__ = load.__doc__

    @overload
    def __get__(self, instance: None, owner: type) -> loaded_once[_Loaded]: ...

    @overload
    def __get__(self, instance: object, owner: type) -> _Loaded: ...

    def __get__(self, instance: object | None, owner: type) -> loaded_once[_Loaded] | _Loaded:
        if instance is None:
            return self
        held = vars(instance)
        if self._name not in held:
            with LOADING:
                if self._name not in held:
                    held[self._name] = self._load(instance)
        return held[self._name]


def id_path(entry: Mapping[str, Any]) -> tuple[int, ...]:
    """Return the ids from the root of the hierarchy down to the structure of an entry."""
    return tuple(int(part) for part in str(entry["id_path"]).split("/") if part)


def lost_in_warp_entry() -> dict[str, Any]:
    """Return the structure map entry of id 0, the label of pixels no structure was warped onto."""
    return {
        "name": "Lost in Warp",
        "acronym": "LIW",
        "color": (0, 0, 0),
        "id_path": "0",
    }


class AtlasSource(ABC):
    """An atlas: a reference image and an annotation on one grid, and the names of its labels.

    The volumes have the axes (anterior-posterior, dorsal-ventral,
    medial-lateral), so that ``volume[i]`` is a coronal plane. They may be
    memory-mapped and read-only.

    Attributes:
        atlas_name: Name the atlas is configured by.
        reference_name: Name of the reference image served.
    """

    atlas_name: str
    reference_name: str

    @property
    def paints_reference(self) -> bool:
        """Whether the reference is painted from the labels of each slice.

        Such an atlas has no reference volume: a slice of its reference is
        what `belljar.atlas.painted_reference.paint_reference` makes
        of the same slice of ``annotation``.
        """
        return self.reference_name == PAINTED_REFERENCE

    @property
    @abstractmethod
    def reference(self) -> NDArray[np.uint8]:
        """3D reference image, in grey levels of 0 to 255.

        Raises:
            ValueError: If the reference is painted.
        """

    @property
    @abstractmethod
    def annotation(self) -> NDArray:
        """3D annotation: the structure id of every voxel."""

    @property
    @abstractmethod
    def structure_map(self) -> dict[int, dict[str, Any]]:
        """Structure id -> ``name``, ``acronym``, ``color`` (RGB) and ``id_path``.

        The ids are plain ints. ``id_path`` holds the ids from the root of
        the hierarchy down to the structure, joined by ``/``. Id 0 is
        `lost_in_warp_entry`.
        """

    @property
    @abstractmethod
    def shape(self) -> tuple[int, ...]:
        """Shape of the volumes."""

    @property
    @abstractmethod
    def resolution(self) -> tuple[float, ...]:
        """Size of a voxel along each axis, in micrometres."""

    @property
    def version(self) -> str | None:
        """The version its distributor gives the atlas, None when it states none."""
        return None

    @property
    def files(self) -> tuple[RegisteredFile, ...]:
        """The registered files the volumes are read from, the annotation first.

        None for an atlas that is not kept as registered files.
        """
        return ()

    @cached_property
    def labelled_planes(self) -> tuple[int, int]:
        """The first and the last coronal plane that hold a label: the two ends of the brain.

        The planes are read from either end until one holds a label, once for
        the atlas.

        Raises:
            ValueError: If no plane holds a label.
        """
        annotation = self.annotation
        planes = annotation.shape[0]
        first = next((plane for plane in range(planes) if annotation[plane].any()), None)
        if first is None:
            raise ValueError(f"the annotation of the atlas {self.atlas_name} holds no label")
        last = next(plane for plane in range(planes - 1, -1, -1) if annotation[plane].any())
        return first, last

    @cached_property
    def mirror_plane(self) -> float:
        """Where the plane between the two sides of the atlas lies, in columns.

        Found from the annotation as `belljar.atlas.sides` tells, once
        for the atlas.

        Raises:
            ValueError: If no plane holds a label.
        """
        # Imported where it is used: this module is read by a server that has yet to
        # load numpy.
        from belljar.atlas.sides import mirror_plane

        return mirror_plane(self.annotation, self.labelled_planes)

    def hemisphere_sides(self, hemisphere: str = "W") -> NDArray[np.uint8]:
        """Return the side of each column of the volume `hemisphere_annotation` gives.

        The columns of the whole volume are told apart by the plane between
        its sides. A half is the side it is named by throughout: an image
        of one half of a section shows that side and no other, wherever the
        plane lies among the columns the half was cut at.
        """
        from belljar.atlas.sides import side_of_columns, side_of_half

        if hemisphere == "W":
            return side_of_columns(self.shape[2], self.mirror_plane)
        columns = _hemisphere(self.annotation, hemisphere).shape[2]
        return side_of_half(columns, hemisphere)

    @cached_property
    def positions(self) -> PositionAtlas:
        """This atlas as the one positions are counted in: its planes and where its brain lies.

        Raises:
            ValueError: If fewer than two planes hold a label, so that the
                brain has no length to place a section along. The message
                names the atlas.
        """
        first_plane, last_plane = self.labelled_planes
        if first_plane == last_plane:
            raise ValueError(
                f"the annotation of the atlas {self.atlas_name} holds labels on plane "
                f"{first_plane} alone; a section cannot be placed along a brain of one plane"
            )
        return PositionAtlas(self.atlas_name, self.shape[0], first_plane, last_plane)

    @property
    def ap_range(self) -> tuple[int, int]:
        """Valid AP position range (0 to the number of coronal planes - 1)."""
        return (0, self.shape[0] - 1)

    def get_hemisphere(self, hemisphere: str = "W") -> tuple[NDArray, NDArray]:
        """Get atlas volumes for a specific hemisphere.

        Args:
            hemisphere: "W" for the whole volume, "L" for the half that lies on
                the left of a slice as it is shown, "R" for the half on its right.

        Returns:
            The reference volume and the annotation volume.

        Raises:
            ValueError: If the reference is painted.
        """
        return _hemisphere(self.reference, hemisphere), self.hemisphere_annotation(hemisphere)

    def hemisphere_annotation(self, hemisphere: str = "W") -> NDArray:
        """Return the annotation whole, or one half of its columns.

        The half is the first for ``"L"`` and the rest for ``"R"``.
        """
        return _hemisphere(self.annotation, hemisphere)


def painted_reference_has_no_volume(atlas_name: str) -> ValueError:
    """Return the error of asking a painted atlas for its reference volume."""
    return ValueError(
        f"the reference of the atlas {atlas_name} is painted from the labels of each slice "
        "and has no volume"
    )


def _hemisphere(volume: NDArray, hemisphere: str) -> NDArray:
    """Return a volume, or a row of its columns, whole or as one half of the columns."""
    middle = volume.shape[-1] // 2
    if hemisphere == "L":
        return volume[..., :middle]
    if hemisphere == "R":
        return volume[..., middle:]
    return volume
