"""Loading of the Segment Anything model that proposes section masks."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch

    from belljar.registration.section_mask import PointPromptPredictor

__all__ = ["SAM_MODEL_TYPE", "load_sam_predictor"]

logger = logging.getLogger(__name__)

SAM_MODEL_TYPE = "vit_b"


def load_sam_predictor(
    weights_path: Path | str, device: str | torch.device | None = None
) -> PointPromptPredictor:
    """Load the ViT-B Segment Anything model from local weights.

    The checkpoint is a pickle, and it is read as tensors only: a file that
    carries anything else, code to run included, is refused whoever passes it.

    Args:
        weights_path: The ``sam_vit_b`` checkpoint file.
        device: Device to run the model on. When omitted, the Apple GPU is
            preferred, then CUDA, then the CPU, and a model that cannot be
            moved to the chosen accelerator runs on the CPU instead, with a
            logged warning naming the failure. A device given explicitly is
            used as it is, and a failure to move the model there is raised.

    Returns:
        A predictor ready for :func:`belljar.registration.section_mask.isolate_section`.

    Raises:
        FileNotFoundError: If the weights file does not exist.
        RuntimeError: If the file is there but is not a checkpoint this model
            can be built from.
    """
    path = Path(weights_path).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"Segment Anything weights not found: {path}")

    import torch
    from segment_anything import SamPredictor, sam_model_registry

    # The library's own reading of a checkpoint unpickles whatever the file holds, so the
    # model is built empty and filled here. A file that is not a checkpoint fails in the
    # unpickler, in the archive reader or in the state-dict check, each with its own error
    # type and none of them naming the file.
    try:
        state = torch.load(path, map_location="cpu", weights_only=True)
        model = sam_model_registry[SAM_MODEL_TYPE](checkpoint=None)
        model.load_state_dict(state, strict=True)
    except Exception as error:
        raise RuntimeError(
            f"Segment Anything weights could not be loaded from {path} "
            f"({type(error).__name__}: {error})"
        ) from error
    if device is not None:
        return SamPredictor(model.to(device))

    if torch.backends.mps.is_available():
        preferred = "mps"
    elif torch.cuda.is_available():
        preferred = "cuda"
    else:
        preferred = "cpu"
    try:
        model = model.to(preferred)
    # An accelerator can reject the model in backend-specific ways (an operator or a dtype it
    # lacks), and none of them should stop the model from running on the CPU.
    except Exception as error:
        logger.warning(
            "Segment Anything could not be moved to %s (%s: %s); running it on the CPU",
            preferred,
            type(error).__name__,
            error,
        )
        model = model.to("cpu")
    return SamPredictor(model)
