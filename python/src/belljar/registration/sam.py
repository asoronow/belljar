"""Loading of the Segment Anything model that proposes section masks."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch

    from belljar.registration.section_mask import PointPromptPredictor

__all__ = ["SAM_MODEL_TYPE", "load_sam_predictor"]

SAM_MODEL_TYPE = "vit_b"


def load_sam_predictor(
    weights_path: Path | str, device: str | torch.device | None = None
) -> PointPromptPredictor:
    """Load the ViT-B Segment Anything model from local weights.

    Args:
        weights_path: The ``sam_vit_b`` checkpoint file.
        device: Device to run the model on. When omitted, the Apple GPU is
            preferred, then CUDA, then the CPU, and a model that cannot be
            moved to the chosen accelerator runs on the CPU instead. A device
            given explicitly is used as it is, and a failure to move the model
            there is raised.

    Returns:
        A predictor ready for :func:`belljar.registration.section_mask.isolate_section`.

    Raises:
        FileNotFoundError: If the weights file does not exist.
    """
    path = Path(weights_path).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"Segment Anything weights not found: {path}")

    import torch
    from segment_anything import SamPredictor, sam_model_registry

    model = sam_model_registry[SAM_MODEL_TYPE](checkpoint=str(path))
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
    except Exception:
        model = model.to("cpu")
    return SamPredictor(model)
