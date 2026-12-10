"""Image features that a section and an atlas slice can be compared on.

A section and the atlas slice it shows differ in stain, contrast and noise, so
their grey values cannot be compared pixel by pixel. A vision transformer
trained without labels describes each patch of an image by what the patch
shows, and those descriptions are alike where the two images show the same
anatomy.

    extraction  An image is scaled so that its long side spans a set number of
                pixels, cut into patches of ``PATCH_SIZE`` pixels, and each
                patch comes back as one feature vector: a feature map of
                shape (1, channels, rows, columns).
    reduction   The feature maps of a section and its atlas slice are
                projected together onto the few directions along which their
                pooled patches vary most, and each vector is scaled to unit
                length, so that the dot product of two vectors is their
                cosine similarity.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING, Protocol, cast

import cv2
import numpy as np

if TYPE_CHECKING:
    import torch
    from numpy.typing import NDArray

    GreyImage = NDArray[np.uint8]

__all__ = [
    "DINOV2_MODEL",
    "FEATURE_COMPONENTS",
    "FEATURE_LONG_SIDE",
    "PATCH_SIZE",
    "WEIGHTS_SUFFIX",
    "FeatureExtractor",
    "load_dinov2_extractor",
    "reduce_pair",
]

logger = logging.getLogger(__name__)

DINOV2_MODEL = "vit_small_patch14_dinov2.lvd142m"
WEIGHTS_SUFFIX = ".safetensors"
PATCH_SIZE = 14
FEATURE_LONG_SIDE = 1260
FEATURE_COMPONENTS = 24

_IMAGENET_MEAN = (0.485, 0.456, 0.406)
_IMAGENET_STD = (0.229, 0.224, 0.225)


class FeatureExtractor(Protocol):
    """Turns an 8-bit grayscale image into a map of feature vectors."""

    def __call__(self, image: GreyImage, *, long_side: int | None = None) -> torch.Tensor:
        """Describe the image patch by patch.

        Args:
            image: 8-bit grayscale image.
            long_side: Length in pixels the long side of the image is scaled
                to for this call; the extractor's own when omitted. A tile of
                an image, given a long side of its own, is described more
                finely than it is within the whole image.

        Returns:
            Float tensor of shape (1, channels, rows, columns) on the CPU, one
            feature vector per patch, the rows and columns laid out as the
            patches are in the image.
        """
        ...


class _TokenModel(Protocol):
    """The part of a vision transformer that feature extraction uses."""

    num_prefix_tokens: int

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        """Return the tokens of a batch, the class and register tokens first."""
        ...


class _Dinov2Extractor:
    """A DINOv2 vision transformer applied to grey images scaled to a set long side."""

    def __init__(self, model: _TokenModel, device: str | torch.device, long_side: int) -> None:
        self._model = model
        self._device = device
        self._long_side = long_side

    @property
    def device(self) -> str | torch.device:
        """The device the model runs on."""
        return self._device

    def __call__(self, image: GreyImage, *, long_side: int | None = None) -> torch.Tensor:
        import torch

        if image.ndim != 2 or image.dtype != np.uint8:
            raise ValueError(
                "features are taken from an 8-bit grayscale image, "
                f"got {image.dtype} with shape {image.shape}"
            )
        if image.size == 0:
            raise ValueError(
                f"features cannot be taken from an image without pixels, got shape {image.shape}"
            )
        if long_side is None:
            long_side = self._long_side
        height, width = image.shape
        scale = long_side / max(height, width)
        rows = max(int(round(height * scale / PATCH_SIZE)), 1)
        columns = max(int(round(width * scale / PATCH_SIZE)), 1)
        resized = cv2.resize(
            image, (columns * PATCH_SIZE, rows * PATCH_SIZE), interpolation=cv2.INTER_CUBIC
        )
        grey = torch.from_numpy(resized.astype(np.float32) / 255)
        batch = grey[None, None].repeat(1, 3, 1, 1)
        mean = torch.tensor(_IMAGENET_MEAN).view(1, 3, 1, 1)
        std = torch.tensor(_IMAGENET_STD).view(1, 3, 1, 1)
        batch = ((batch - mean) / std).to(self._device)

        with torch.no_grad():
            tokens = self._model.forward_features(batch)
        patches = tokens[:, self._model.num_prefix_tokens :]
        return patches.reshape(1, rows, columns, -1).permute(0, 3, 1, 2).float().cpu()


def load_dinov2_extractor(
    weights_path: Path | str,
    device: str | torch.device | None = None,
    long_side: int = FEATURE_LONG_SIDE,
) -> FeatureExtractor:
    """Load the DINOv2 ViT-S/14 model ``DINOV2_MODEL`` from local weights.

    The ``timm`` library builds the model and fills it from the file alone:
    nothing is asked of the Hugging Face hub and nothing is read from its
    cache, so loading works the same with and without a network.

    A registration normally gets its extractor from
    :func:`belljar.registration.dense.load_feature_extractor`, which takes the
    long side from the registration settings, so that the settings stay the
    one place it is chosen.

    Only moving the model to a device is guarded here. An operator the
    accelerator lacks is not met until an image goes through the model, and
    the error is then raised by that call: there is no fallback to the CPU
    once the extractor is loaded.

    Args:
        weights_path: The weights of ``DINOV2_MODEL`` as a safetensors file,
            the one :data:`belljar.registration.weights.DINOV2_VIT_S14`
            describes.
        device: Device to run the model on. When omitted, the Apple GPU is
            preferred, then CUDA, then the CPU, and a model that cannot be
            moved to the chosen accelerator runs on the CPU instead, with a
            logged warning naming the failure. A device given explicitly is
            used as it is, and a failure to move the model there is raised.
        long_side: Length in pixels the long side of an image is scaled to
            before it is cut into patches, unless a call asks for another.
            Each side is rounded to a whole number of patches.

    Returns:
        An extractor giving one feature vector per ``PATCH_SIZE`` pixel patch
        of the scaled image.

    Raises:
        FileNotFoundError: If the weights file does not exist.
        ValueError: If the file is not named as a safetensors file.
        RuntimeError: If the file is there but is not weights this model can
            be filled from.
    """
    path = Path(weights_path).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"DINOv2 weights not found: {path}")
    # timm picks the reader by the file name, and reads any other name with the unpickler,
    # which runs code the file carries.
    if path.suffix != WEIGHTS_SUFFIX:
        raise ValueError(f"DINOv2 weights must be a {WEIGHTS_SUFFIX} file, got {path}")

    import timm
    import torch

    # A file named in the pretrained settings takes precedence over the hub as the source of
    # the weights, and they go through the same conversion as the ones the hub serves.
    try:
        model = timm.create_model(
            DINOV2_MODEL,
            pretrained=True,
            pretrained_cfg_overlay={"file": str(path)},
            dynamic_img_size=True,
            num_classes=0,
        ).eval()
    # A file that is not these weights fails in the safetensors reader or in the state-dict
    # check, each with its own error type and neither naming the file.
    except Exception as error:
        raise RuntimeError(
            f"DINOv2 weights could not be loaded from {path} ({type(error).__name__}: {error})"
        ) from error
    if device is not None:
        return _extractor(model.to(device), device, long_side)

    if torch.backends.mps.is_available():
        preferred = "mps"
    elif torch.cuda.is_available():
        preferred = "cuda"
    else:
        preferred = "cpu"
    try:
        model = model.to(preferred)
    # Moving a model fails in backend-specific ways (a dtype the accelerator lacks, no memory
    # left on it), and none of them should stop the model from running on the CPU.
    except Exception as error:
        logger.warning(
            "DINOv2 could not be moved to %s (%s: %s); running it on the CPU",
            preferred,
            type(error).__name__,
            error,
        )
        preferred = "cpu"
        model = model.to(preferred)
    return _extractor(model, preferred, long_side)


def reduce_pair(
    first: torch.Tensor, second: torch.Tensor, components: int = FEATURE_COMPONENTS
) -> tuple[torch.Tensor, torch.Tensor]:
    """Project two feature maps onto the principal components of their pooled vectors.

    The components are the eigenvectors of the pooled vectors' scatter matrix
    with the largest eigenvalues, found by an exact decomposition in double
    precision, so the same input always gives the same output. An eigenvector
    is only defined up to its sign; each is turned so that its
    largest-magnitude loading is positive.

    Args:
        first: Feature map of shape (1, channels, rows, columns).
        second: Feature map with the same number of channels; its rows and
            columns may differ.
        components: Number of principal components to keep.

    Returns:
        The two maps with ``components`` channels each, every feature vector
        scaled to unit length.

    Raises:
        ValueError: If the maps differ in their number of channels, or have
            fewer channels than ``components``.
    """
    import torch
    from torch.nn import functional

    channels = first.shape[1]
    if second.shape[1] != channels:
        raise ValueError(
            "the two feature maps must have the same number of channels, "
            f"got {channels} and {second.shape[1]}"
        )
    if components > channels:
        raise ValueError(
            f"cannot keep {components} components of features with {channels} channels"
        )

    pooled = torch.cat([first.flatten(2), second.flatten(2)], dim=2)[0].T.double()
    mean = pooled.mean(dim=0, keepdim=True)
    centred = pooled - mean
    # eigh returns eigenvalues in ascending order, so the largest are the last columns.
    axes = torch.linalg.eigh(centred.T @ centred)[1][:, -components:].flip(1)
    largest_loading = axes.gather(0, axes.abs().argmax(dim=0, keepdim=True))
    axes = (axes * torch.sign(largest_loading)).float()
    mean = mean.float()

    def project(features: torch.Tensor) -> torch.Tensor:
        vectors = (features.flatten(2)[0].T - mean) @ axes
        reduced = vectors.T.reshape(1, components, *features.shape[2:])
        return functional.normalize(reduced, dim=1)

    return project(first), project(second)


def _extractor(
    model: torch.nn.Module, device: str | torch.device, long_side: int
) -> _Dinov2Extractor:
    # timm declares its factory as returning a plain module; the vision transformers it builds
    # carry the token interface.
    return _Dinov2Extractor(cast("_TokenModel", model), device, long_side)
