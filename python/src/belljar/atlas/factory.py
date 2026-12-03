"""Builds the atlas provider a configuration selects."""

from __future__ import annotations

from typing import TYPE_CHECKING

from belljar.atlas.file_provider import FileAtlasProvider
from belljar.atlas.files import is_file_atlas
from belljar.atlas.provider import AtlasProvider

if TYPE_CHECKING:
    from belljar.atlas.nrrd_cache import DecodeProgress
    from belljar.atlas.source import AtlasSource
    from belljar.config import BelljarConfig


def create_atlas_provider(
    config: BelljarConfig, *, progress: DecodeProgress | None = None
) -> AtlasSource:
    """Return the provider of the atlas named in ``config.atlas``.

    The atlas kept as files is served by :class:`FileAtlasProvider`, every
    other name by BrainGlobe through :class:`AtlasProvider`. Neither reads
    anything until it is asked for a volume.

    Args:
        config: Application settings.
        progress: Called while a volume of the atlas kept as files is
            decoded into the cache; BrainGlobe reports no progress.
    """
    if is_file_atlas(config.atlas):
        return FileAtlasProvider(config, progress=progress)
    return AtlasProvider(config.atlas.atlas_name, reference_name=config.atlas.reference_name)
