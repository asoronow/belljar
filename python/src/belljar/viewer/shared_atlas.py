"""The one atlas of a process, read by the pipeline steps and by the viewer alike.

The volumes of an atlas are several gigabytes and are loaded once, whichever
thread asks first. This module imports nothing of the atlas until a provider
is asked for.
"""

from __future__ import annotations

import threading
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from belljar.atlas.source import AtlasSource
    from belljar.config import BelljarConfig

__all__ = ["SharedAtlas"]

_LOADED = ("reference", "annotation", "structure_map")
"""What of an atlas is read from disk the first time it is asked for."""


class SharedAtlas:
    """Hands out one atlas provider, made for the settings it was last asked under.

    The provider reads its volumes when they are first asked for, under a
    lock: of two threads that ask at once, one loads and the other waits for
    it and gets the same arrays.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._key: str | None = None
        self._provider: AtlasSource | None = None

    def provider(self, config: BelljarConfig) -> AtlasSource:
        """The atlas ``config`` names, the same object for every caller.

        It is made again, and the one before let go, only when the atlas
        settings or the directories of its files differ from those of the
        last call.
        """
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
                self._provider = _loading_once(factory.create_atlas_provider(config))
                self._key = key
            return self._provider


def _loading_once(provider: AtlasSource) -> AtlasSource:
    """Make the first reads of a provider wait for one another.

    The provider keeps its class, which the steps tell providers apart by,
    under a subclass that takes a lock around what reads the volumes.
    """
    base = type(provider)
    lock = threading.RLock()

    def locked(name: str) -> property:
        def read(self: Any) -> Any:
            with lock:
                return getattr(super(guarded, self), name)

        return property(read)

    members: dict[str, Any] = {name: locked(name) for name in _LOADED}
    prepare = getattr(base, "prepare", None)
    if prepare is not None:

        def prepare_locked(self: AtlasSource, *args: Any, **kwargs: Any) -> None:
            with lock:
                prepare(self, *args, **kwargs)

        members["prepare"] = prepare_locked
    guarded = type(base.__name__, (base,), members)
    provider.__class__ = guarded
    return provider
