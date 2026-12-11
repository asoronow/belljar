"""The one atlas of a process, read by the pipeline steps and by the viewer alike."""

from __future__ import annotations

import threading
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from belljar.atlas.source import AtlasSource
    from belljar.config import BelljarConfig

__all__ = ["SharedAtlas"]


class SharedAtlas:
    """Hands out one atlas provider, made for the settings it was last asked under."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._key: str | None = None
        self._provider: AtlasSource | None = None

    def provider(self, config: BelljarConfig) -> AtlasSource:
        """Return the atlas ``config`` names, the same object for every caller.

        It is made again, and the one before let go, only when the atlas
        settings or the directories of its files differ from those of the
        last call.
        """
        # Imported here: a server that is never asked for an atlas loads none of its libraries.
        from belljar.atlas import factory

        key = "\n".join(
            (
                config.atlas.model_dump_json(),
                str(config.atlas_files_dir),
                str(config.atlas_cache_dir),
            )
        )
        with self._lock:
            if self._provider is None or key != self._key:
                self._provider = factory.create_atlas_provider(config)
                self._key = key
            return self._provider
