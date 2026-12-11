"""The models of a process, each loaded once and handed to every run that asks for the same one.

Loading a model takes seconds to tens of seconds, and a server runs a step
many times. A holder keeps one model of each kind, with the key it was loaded
under: the weight file as it is on the disk and whatever else decides what
the loader returns. A run that asks under the same key gets the same object;
a run that asks under another gets a model loaded anew, and the one before is
let go first, so that the two are never in memory together.

This module imports nothing of torch: it gives back the memory of an
accelerator only when a model has brought torch in.
"""

from __future__ import annotations

import gc
import json
import sys
from typing import TYPE_CHECKING, Generic, TypeVar

from belljar.io.verified_files import file_identity
from belljar.pipeline.progress import StepCancelled

if TYPE_CHECKING:
    from collections.abc import Callable, Hashable
    from pathlib import Path

    from sahi.models.base import DetectionModel
    from torch import nn

    from belljar.registration.features import FeatureExtractor
    from belljar.registration.section_mask import PointPromptPredictor
    from belljar.types import StepResult

__all__ = ["HeldModel", "SharedModels", "released_on_failure", "weights_key"]

_Model = TypeVar("_Model", covariant=True)


def weights_key(path: Path) -> Hashable:
    """Return what tells a weight file from another, or from itself once written again."""
    return json.dumps(file_identity(path))


class HeldModel(Generic[_Model]):
    """Holds one model, loaded under the key it was last asked for.

    It takes no lock: the worker thread of the server is the only one that
    runs steps.
    """

    def __init__(self) -> None:
        self._key: Hashable = None
        self._model: _Model | None = None

    def model(self, key: Hashable, load: Callable[[], _Model]) -> _Model:
        """Return the model under ``key``, loading it when it is not the one held.

        Args:
            key: Everything that decides what ``load`` returns.
            load: Loads the model. What it raises is passed on, and nothing
                is then held.
        """
        if self._model is None or self._key != key:
            self.release()
            self._model = load()
            self._key = key
        return self._model

    def release(self) -> None:
        """Let go of the model and give back the memory torch set aside on an accelerator."""
        if self._model is None:
            return
        self._model = None
        # A model holds itself in cycles, which keep its tensors until collected.
        gc.collect()
        torch = sys.modules.get("torch")
        if torch is None:
            return
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        elif torch.backends.mps.is_available():
            torch.mps.empty_cache()

    @property
    def held(self) -> bool:
        """Whether a model is held."""
        return self._model is not None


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
        for held in (self.segmentation, self.features, self.estimator, self.detector):
            held.release()


def released_on_failure(work: Callable[[], StepResult], *held: HeldModel[object]) -> StepResult:
    """Do the work of a run and let go of its models when it fails.

    A fault of its backend may leave a model in any state, so a run that
    raised or did not succeed does not hand its models to the next. A
    cancelled run keeps them: it stopped between two sections, where the
    models are as they are between any two.
    """
    try:
        result = work()
    except StepCancelled:
        raise
    except BaseException:
        for model in held:
            model.release()
        raise
    if not result.success:
        for model in held:
            model.release()
    return result
