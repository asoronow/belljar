"""The models of a process, each loaded once and handed to every run that asks for the same one.

Loading a model takes seconds to tens of seconds, and a server runs a step
many times. A holder keeps one model under each name, with the key it was
loaded under: the weight file as it is on the disk, the device, and whatever
else decides what the loader returns. A run that asks under the same key gets
the same object; a run that asks under another gets a model loaded anew, and
the one before is let go first, so that the two are never in memory together.

A step that is given no holder has one of its own, which lasts as long as the
step does: a command that runs one step and ends loads each model once, as it
would without a holder.

This module imports nothing of torch. It finds torch among the modules
already imported when a model that was on a CUDA device is let go.
"""

from __future__ import annotations

import gc
import sys
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, TypeVar, cast

if TYPE_CHECKING:
    from collections.abc import Callable, Hashable, Iterable

__all__ = ["AUTOMATIC_DEVICE", "SharedModels", "WeightsIdentity", "weights_identity"]

AUTOMATIC_DEVICE = "automatic"
"""The device of a key when the loader is left to choose it.

What the loader chooses depends on the machine alone, so it is the same for
every load of a process.
"""

_Model = TypeVar("_Model")


@dataclass(frozen=True)
class WeightsIdentity:
    """What tells a weight file from another, or from itself once it was written again.

    Attributes:
        path: The file, with links followed.
        size: Its size in bytes; -1 for a file that cannot be found.
        modified_ns: When it was last written, in nanoseconds; -1 for a file
            that cannot be found.
    """

    path: str
    size: int
    modified_ns: int


def weights_identity(path: Path | str) -> WeightsIdentity:
    """Read the identity of a weight file from the filesystem.

    A file that cannot be found has an identity too, so that the loader is
    the one to say what is wrong with it.
    """
    resolved = Path(path).expanduser()
    try:
        resolved = resolved.resolve()
        found = resolved.stat()
    except OSError:
        return WeightsIdentity(str(resolved), -1, -1)
    return WeightsIdentity(str(resolved), found.st_size, found.st_mtime_ns)


@dataclass
class _Held:
    key: Hashable
    model: Any


class SharedModels:
    """Holds one model under each name, loaded under the key it was last asked for.

    Every method may be called from any thread. A load runs under the lock
    of the holder: of two threads that ask at once, one loads and the other
    waits for it and gets the same model.
    """

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._held: dict[str, _Held] = {}

    def model(self, name: str, key: Hashable, load: Callable[[], _Model]) -> _Model:
        """The model of ``name`` under ``key``, loaded when it is not the one held.

        Args:
            name: Which model: the holder keeps one under each name.
            key: Everything that decides what ``load`` returns.
            load: Loads the model. What it raises is passed on, and nothing
                is then held under the name.

        Returns:
            The model, the same object for every call under the same key.
        """
        with self._lock:
            held = self._held.get(name)
            if held is not None and held.key == key:
                return cast("_Model", held.model)
            del held
            self.release(name)
            model = load()
            self._held[name] = _Held(key, model)
            return model

    def release(self, name: str | None = None) -> None:
        """Let go of the model under a name, or of every model.

        The memory of a model goes when its last user lets go of it too. The
        memory torch keeps set aside on a CUDA device is given back here when
        a model that was on one is let go.
        """
        with self._lock:
            names = list(self._held) if name is None else [name]
            was_on_cuda = False
            for held_name in names:
                held = self._held.pop(held_name, None)
                if held is not None:
                    was_on_cuda = was_on_cuda or _is_on_cuda(held.model)
                del held
            if was_on_cuda:
                torch = sys.modules.get("torch")
                if torch is not None:
                    # A model holds itself in cycles, which keep its tensors until collected.
                    gc.collect()
                    torch.cuda.empty_cache()

    def holds(self, name: str) -> bool:
        """Whether a model is held under the name."""
        with self._lock:
            return name in self._held


def _is_on_cuda(model: object) -> bool:
    """Whether a model says it is on a CUDA device, or its first parameter is on one."""
    device = getattr(model, "device", None)
    if device is None:
        parameters = getattr(model, "parameters", None)
        if callable(parameters):
            for parameter in cast("Iterable[object]", parameters()):
                device = getattr(parameter, "device", None)
                break
    return str(device).startswith("cuda")
