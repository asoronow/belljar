"""The models of a process, each loaded once and handed to every run that asks for the same one.

Loading a model takes seconds to tens of seconds, and a server runs a step
many times. A holder keeps one model of each kind, with the key it was loaded
under: the weight file as it is on the disk, the device, and whatever else
decides what the loader returns. A run that asks under the same key gets the
same object; a run that asks under another gets a model loaded anew, and the
one before is let go first, so that the two are never in memory together.

A run that fails lets go of the models it used, so that a model a fault of
its backend left in an unknown state is not handed to the next run. A run
that is cancelled keeps them: it stopped between two sections, where the
models are as they are between any two.

A step that is given no holder has one of its own, which lasts as long as the
step does: a command that runs one step and ends loads each model once, as it
would without a holder.

This module imports nothing of torch until a model that was on an accelerator
is let go, by when the model has brought torch in.
"""

from __future__ import annotations

import gc
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Generic, Protocol, TypeVar, runtime_checkable

if TYPE_CHECKING:
    from collections.abc import Callable, Hashable, Iterable

    from sahi.models.base import DetectionModel
    from torch import nn

    from belljar.registration.features import FeatureExtractor
    from belljar.registration.section_mask import PointPromptPredictor

__all__ = [
    "AUTOMATIC_DEVICE",
    "HeldModel",
    "SharedModels",
    "WeightsIdentity",
    "weights_identity",
]

AUTOMATIC_DEVICE = "automatic"
"""The device of a key when the loader is left to choose it.

What the loader chooses depends on the machine alone, so it is the same for
every load of a process.
"""

_Model = TypeVar("_Model")


@dataclass(frozen=True)
class WeightsIdentity:
    """What tells a weight file from another, or from itself once it was written again.

    A file put in the place of another has another inode, and one written
    in place another change time, whatever was done to keep its size and the
    time of its last writing.

    Attributes:
        path: The file, with links followed.
        size: Its size in bytes; -1 for a file that cannot be found.
        modified_ns: When it was last written, in nanoseconds; -1 for a file
            that cannot be found.
        inode: The inode of the file; -1 for a file that cannot be found.
        changed_ns: When the file or what the filesystem keeps of it last
            changed, in nanoseconds; -1 for a file that cannot be found.
    """

    path: str
    size: int
    modified_ns: int
    inode: int
    changed_ns: int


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
        return WeightsIdentity(str(resolved), -1, -1, -1, -1)
    return WeightsIdentity(
        str(resolved), found.st_size, found.st_mtime_ns, found.st_ino, found.st_ctime_ns
    )


@runtime_checkable
class _OnADevice(Protocol):
    """What says where it is: a predictor, an extractor, a parameter of a module."""

    @property
    def device(self) -> object: ...


@runtime_checkable
class _WithParameters(Protocol):
    """A module, which is where its parameters are."""

    def parameters(self) -> Iterable[object]: ...


@dataclass
class _Held(Generic[_Model]):
    key: Hashable
    model: _Model


class HeldModel(Generic[_Model]):
    """Holds one model, loaded under the key it was last asked for.

    Every method may be called from any thread. A load runs under the lock
    of the holder: of two threads that ask at once, one loads and the other
    waits for it and gets the same model.
    """

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._held: _Held[_Model] | None = None

    def model(self, key: Hashable, load: Callable[[], _Model]) -> _Model:
        """The model under ``key``, loaded when it is not the one held.

        Args:
            key: Everything that decides what ``load`` returns.
            load: Loads the model. What it raises is passed on, and nothing
                is then held.

        Returns:
            The model, the same object for every call under the same key.
        """
        with self._lock:
            if self._held is not None and self._held.key == key:
                return self._held.model
            self.release()
            model = load()
            self._held = _Held(key, model)
            return model

    def release(self) -> None:
        """Let go of the model.

        The memory of a model goes when its last user lets go of it too. A
        model that was on an accelerator is collected here, and the memory
        torch keeps set aside on that accelerator given back.
        """
        with self._lock:
            if self._held is None:
                return
            device = _device_of(self._held.model)
            self._held = None
        _free(device)

    @property
    def held(self) -> bool:
        """Whether a model is held."""
        with self._lock:
            return self._held is not None


class SharedModels:
    """The models of the steps, one holder for each.

    Attributes:
        segmentation: The model that finds a section on its slide.
        features: The feature extractor of the dense registration.
        estimator: The slice position estimator.
        detector: The cell detection model.
    """

    def __init__(self) -> None:
        self.segmentation: HeldModel[PointPromptPredictor] = HeldModel()
        self.features: HeldModel[FeatureExtractor] = HeldModel()
        self.estimator: HeldModel[nn.Module] = HeldModel()
        self.detector: HeldModel[DetectionModel] = HeldModel()

    def release(self) -> None:
        """Let go of every model."""
        self.segmentation.release()
        self.features.release()
        self.estimator.release()
        self.detector.release()


def _device_of(model: object) -> str:
    """Where a model says it is, or where the first parameter of a module is; "" if neither."""
    if isinstance(model, _OnADevice):
        return str(model.device)
    if isinstance(model, _WithParameters):
        for parameter in model.parameters():
            if isinstance(parameter, _OnADevice):
                return str(parameter.device)
            break
    return ""


def _free(device: str) -> None:
    """Give back what torch keeps set aside on the accelerator a model was on."""
    kind = device.partition(":")[0]
    if kind not in ("cuda", "mps"):
        return
    # A model holds itself in cycles, which keep its tensors until collected.
    gc.collect()
    # A model was on the accelerator, so torch is imported already.
    import torch

    if kind == "cuda":
        torch.cuda.empty_cache()
    elif hasattr(torch, "mps") and hasattr(torch.mps, "empty_cache"):
        torch.mps.empty_cache()
