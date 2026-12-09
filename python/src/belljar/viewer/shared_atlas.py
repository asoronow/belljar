"""The one atlas of a process, read by the pipeline steps and by the viewer alike.

The volumes of an atlas are several gigabytes and are loaded once, whichever
thread asks first. This module imports nothing of the atlas until a provider
is asked for.
"""

from __future__ import annotations

import contextlib
import inspect
import threading
from functools import cached_property
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

    from belljar.atlas.source import AtlasSource
    from belljar.config import BelljarConfig

__all__ = ["SharedAtlas"]

_LOADING = ("atlas", "reference", "annotation", "structure_map", "shape", "resolution")
"""The members of a provider that read from disk the first time one of them is asked for."""

_WAIT_SECONDS = 0.1


class SharedAtlas:
    """Hands out one atlas provider, made for the settings it was last asked under.

    The provider reads its files when they are first asked for, under a
    lock: of two threads that ask at once, one loads and the other waits for
    it and gets the same arrays.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._key: str | None = None
        self._provider: AtlasSource | None = None
        self._waiting = threading.local()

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
                made = factory.create_atlas_provider(config)
                self._provider = _loading_once(made, self._while_waiting)
                self._key = key
            return self._provider

    @contextlib.contextmanager
    def cancellable(self, check: Callable[[], None]) -> Iterator[None]:
        """Let the calling thread give up waiting for the atlas, within the block.

        Args:
            check: Called every tenth of a second while this thread waits
                for another to finish loading; what it raises ends the wait
                and is passed on to whoever asked for the atlas.
        """
        self._waiting.check = check
        try:
            yield
        finally:
            del self._waiting.check

    def _while_waiting(self) -> None:
        check = getattr(self._waiting, "check", None)
        if check is not None:
            check()


def _loading_once(provider: AtlasSource, while_waiting: Callable[[], None]) -> AtlasSource:
    """Make the first reads of a provider wait for one another.

    The provider keeps its class, which the steps tell providers apart by,
    under a subclass that takes a lock around every member that can read
    from disk.

    Args:
        provider: The provider; it is changed in place and returned.
        while_waiting: Called again and again by a thread that waits for the
            lock; it may raise to end the wait.
    """
    base = type(provider)
    lock = threading.RLock()

    @contextlib.contextmanager
    def held() -> Iterator[None]:
        while not lock.acquire(timeout=_WAIT_SECONDS):
            while_waiting()
        try:
            yield
        finally:
            lock.release()

    def locked(member: property | cached_property[object]) -> property:
        def read(self: AtlasSource) -> object:
            with held():
                return member.__get__(self, type(self))

        return property(read)

    members: dict[str, Any] = {}
    for name in _LOADING:
        member = inspect.getattr_static(base, name, None)
        if isinstance(member, (property, cached_property)):
            members[name] = locked(member)
    prepare = getattr(base, "prepare", None)
    if prepare is not None:

        def prepare_locked(self: AtlasSource, *args: Any, **kwargs: Any) -> None:
            with held():
                prepare(self, *args, **kwargs)

        members["prepare"] = prepare_locked
    provider.__class__ = type(base.__name__, (base,), members)
    return provider
