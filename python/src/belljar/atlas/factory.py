"""Builds the atlas provider a configuration selects."""

from __future__ import annotations

from typing import TYPE_CHECKING

from belljar.atlas.file_provider import FileAtlasProvider
from belljar.atlas.files import is_file_atlas
from belljar.atlas.provider import AtlasProvider

if TYPE_CHECKING:
    from belljar.atlas.source import AtlasSource
    from belljar.config import BelljarConfig


def create_atlas_provider(config: BelljarConfig) -> AtlasSource:
    """Return the provider of the atlas ``config.atlas`` selects, by name or by age range.

    The atlas kept as files is served by :class:`FileAtlasProvider`, every
    other name by BrainGlobe through :class:`AtlasProvider`. Neither reads
    anything until it is asked for a volume.

    Args:
        config: Application settings.
    """
    if is_file_atlas(config.atlas):
        return FileAtlasProvider(config)
    return AtlasProvider(
        config.atlas.selected_atlas_name, reference_name=config.atlas.selected_reference_name
    )
