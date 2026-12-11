"""BrainGlobe Atlas API integration.

Serves the atlases BrainGlobe distributes (Allen Mouse, Waxholm Rat, and 30+
others) with the interface of :class:`belljar.atlas.source.AtlasSource`. The
adult mouse atlas Belljar keeps as files of its own is served by
:mod:`belljar.atlas.file_provider`.
"""

from __future__ import annotations

import logging
import shutil
import tarfile
from typing import TYPE_CHECKING, Any, cast, get_args

from brainglobe_atlasapi.atlas_name import AtlasName

from belljar.atlas.brainglobe_files import local_atlas
from belljar.atlas.file_provider import load_structure_map
from belljar.atlas.intensity import rescale_reference
from belljar.atlas.source import (
    LOADING,
    LOST_IN_WARP_ID,
    AtlasSource,
    loaded_once,
    lost_in_warp_entry,
    painted_reference_has_no_volume,
)
from belljar.config import ADULT, AGE_RANGE_ATLASES, DEMBA_ATLAS_PREFIX

if TYPE_CHECKING:
    import numpy as np
    from numpy.typing import NDArray

logger = logging.getLogger(__name__)

KNOWN_ATLAS_NAMES: tuple[str, ...] = get_args(AtlasName)


def known_atlas_name(name: str) -> AtlasName:
    """Narrow a configured atlas name to one BrainGlobe can serve."""
    if name not in KNOWN_ATLAS_NAMES:
        raise ValueError(
            f"Unknown atlas {name!r}; BrainGlobe knows {len(KNOWN_ATLAS_NAMES)} atlases "
            f"such as {', '.join(KNOWN_ATLAS_NAMES[:3])}"
        )
    return cast("AtlasName", name)


class AtlasUnavailableError(OSError):
    """A BrainGlobe atlas cannot be loaded from this machine and was not downloaded.

    Attributes:
        atlas_name: The name of the atlas.
    """

    def __init__(self, message: str, atlas_name: str) -> None:
        super().__init__(message)
        self.atlas_name = atlas_name


def fetch_command(atlas_name: str) -> str:
    """The command that downloads a BrainGlobe atlas, for a message."""
    for age_range, atlas in AGE_RANGE_ATLASES.items():
        if age_range != ADULT and atlas.atlas_name == atlas_name:
            return f"belljar atlas fetch --age-range {age_range}"
    return f"belljar atlas fetch under a configuration whose atlas_name is {atlas_name}"


class AtlasProvider(AtlasSource):
    """Wrapper around BrainGlobe Atlas API for belljar.

    Lazily loads atlas data on first access and provides a structure_map
    compatible with the existing belljar pipeline. Only :meth:`prepare`
    downloads: an atlas that is not ready on this machine is downloaded by
    BrainGlobe, into BrainGlobe's own directory, when ``prepare`` is called
    with fetching on. Every other access loads what is on this machine or
    raises :class:`AtlasUnavailableError`.

    Args:
        atlas_name: BrainGlobe atlas identifier (e.g., "allen_mouse_10um").
        reference_name: Which reference volume to use. "default" returns the
            primary reference (STP for Allen Mouse), "painted" paints each
            slice from its labels. Other values (e.g. "nissl") are looked up
            via BrainGlobe's additional_references mechanism.
    """

    def __init__(
        self,
        atlas_name: str,
        reference_name: str = "default",
    ) -> None:
        self.atlas_name = atlas_name
        self.reference_name = reference_name
        self._atlas: Any = None

    @property
    def atlas(self) -> Any:
        """The BrainGlobe atlas, loaded from this machine when it is first asked for.

        Raises:
            AtlasUnavailableError: If the atlas is not ready on this machine.
        """
        with LOADING:
            if self._atlas is None:
                self.prepare(fetch=False)
            return self._atlas

    def prepare(self, *, fetch: bool = True) -> None:
        """Load the atlas, downloading it through BrainGlobe when it is not ready on this machine.

        An atlas is ready when BrainGlobe's directory holds one folder of it
        with the files :data:`belljar.atlas.brainglobe_files.REQUIRED_FILES`
        names. A folder that lacks one is removed and the atlas downloaded
        again when ``fetch`` is on, and left as it is when ``fetch`` is off.
        Several versions of the atlas are never touched: BrainGlobe loads
        none of them, and which to keep is not decided here.

        Args:
            fetch: Whether an atlas that is not ready may be downloaded.

        Raises:
            AtlasUnavailableError: If the atlas is not ready and ``fetch`` is
                off, its download failed, or there are several versions of
                it. The message names the atlas and what to do.
            ValueError: If BrainGlobe knows no atlas of this name.
        """
        with LOADING:
            if self._atlas is None:
                self._atlas = self._load(fetch)

    def _load(self, fetch: bool) -> Any:
        from brainglobe_atlasapi import BrainGlobeAtlas

        name = known_atlas_name(self.atlas_name)
        local = local_atlas(name)
        if len(local.folders) > 1:
            raise AtlasUnavailableError(
                f"BrainGlobe's directory holds several versions of the atlas {name}, and "
                "BrainGlobe loads none of them: "
                f"{', '.join(str(folder) for folder in local.folders)}. Remove all but one.",
                name,
            )
        folder = local.folders[0] if local.folders else None
        if folder is not None and local.missing:
            lacks = f"{folder} lacks {', '.join(local.missing)}"
            if not fetch:
                raise AtlasUnavailableError(
                    f"The atlas {name} is incomplete on this machine: {lacks}. Nothing is "
                    f"downloaded with fetching off. Run {fetch_command(name)} to download it "
                    "again.",
                    name,
                )
            logger.warning(
                "The atlas %s is incomplete: %s. It is removed and downloaded again.", name, lacks
            )
            if folder.is_dir() and not folder.is_symlink():
                shutil.rmtree(folder)
            else:
                folder.unlink()
        if folder is None and not fetch:
            raise AtlasUnavailableError(
                f"The atlas {name} is not on this machine, and nothing is downloaded with "
                f"fetching off. Run {fetch_command(name)} to download it.",
                name,
            )
        logger.info("Loading atlas: %s", name)
        try:
            # The version on disk is the one used: asking BrainGlobe for the latest would put
            # every load on the network.
            atlas = BrainGlobeAtlas(name, check_latest=False)
        except (OSError, tarfile.TarError) as error:
            if local.ready:
                raise
            raise AtlasUnavailableError(
                f"The atlas {name} is not on this machine and could not be downloaded through "
                f"BrainGlobe: {error}. Run {fetch_command(name)} once the machine is online.",
                name,
            ) from error
        logger.info(
            "Atlas loaded: %s (shape=%s, resolution=%sum)", name, atlas.shape, atlas.resolution
        )
        return atlas

    @loaded_once
    def reference(self) -> NDArray[np.uint8]:
        """3D reference volume (grayscale atlas image) rescaled to uint8.

        Returns the default (STP) reference or an additional reference
        (e.g. Nissl) depending on ``self.reference_name``. The raw BrainGlobe
        volume is uint16; it is rescaled on first access and cached.

        Raises:
            ValueError: If the reference is painted.
        """
        if self.paints_reference:
            raise painted_reference_has_no_volume(self.atlas_name)
        return rescale_reference(self._raw_reference())

    def _raw_reference(self) -> NDArray:
        if self.reference_name == "default":
            return self.atlas.reference

        additional = self.atlas.additional_references
        if self.reference_name not in additional:
            available = list(additional.keys()) if additional else []
            raise ValueError(
                f"Reference '{self.reference_name}' not available for "
                f"atlas '{self.atlas_name}'. Available additional references: {available}. "
                f"To add one, place '{self.reference_name}.tiff' in the atlas directory "
                f"and add it to metadata.json 'additional_references' list."
            )
        ref = additional[self.reference_name]
        logger.info("Using additional reference: %s", self.reference_name)
        return ref

    @property
    def version(self) -> str | None:
        """The version in the metadata of the atlas BrainGlobe loaded."""
        version = self.atlas.metadata.get("version")
        return None if version is None else str(version)

    @loaded_once
    def annotation(self) -> NDArray:
        """3D annotation volume (uint32 region IDs)."""
        return self.atlas.annotation

    @property
    def shape(self) -> tuple[int, ...]:
        """Shape of the atlas volume (Z, Y, X).

        Read from the annotation so shape queries never trigger the
        reference rescale.
        """
        return self.annotation.shape

    @property
    def resolution(self) -> tuple[float, ...]:
        """Voxel resolution in micrometers."""
        return self.atlas.resolution

    @loaded_once
    def structure_map(self) -> dict[int, dict[str, Any]]:
        """Build a belljar-compatible structure map from BrainGlobe structures.

        Returns a dict mapping region_id (int) -> {name, acronym, color, id_path}.
        Keys are plain ints so lookups work with values read from JSON or from
        uint32 annotation arrays alike.
        """
        smap: dict[int, dict[str, Any]] = {}

        for structure_id, structure in self.atlas.structures.items():
            # BrainGlobe provides RGB color as a list
            rgb = structure.get("rgb_triplet", [128, 128, 128])
            color = tuple(rgb[:3]) if isinstance(rgb, (list, tuple)) else (128, 128, 128)

            # Build id_path from structure_id_path
            id_path = "/".join(str(x) for x in structure.get("structure_id_path", [structure_id]))

            smap[int(structure_id)] = {
                "name": structure.get("name", "Unknown"),
                "acronym": structure.get("acronym", "?"),
                "color": color,
                "id_path": id_path,
            }

        if self.atlas_name.startswith(DEMBA_ATLAS_PREFIX):
            # The DeMBA annotations carry the hippocampal strata and the olfactory bulb layers
            # of the 2022 Allen CCFv3 release, which the structure lists BrainGlobe ships with
            # them leave out. Only the ids those lists lack are taken from the 2022 list; an
            # entry BrainGlobe has is kept as BrainGlobe states it.
            for structure_id, entry in load_structure_map().items():
                if structure_id != LOST_IN_WARP_ID:
                    smap.setdefault(structure_id, entry)

        smap[LOST_IN_WARP_ID] = lost_in_warp_entry()

        return smap
