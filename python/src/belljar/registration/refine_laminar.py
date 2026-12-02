"""Laminar refinement: cortical depth redistributed between two pinned surfaces.

Cortical layers differ along the depth of the cortex and look alike along
it, so what a registration can still get wrong inside the cortex is how deep
each layer boundary lies. The correction is therefore a shift along depth
alone::

    shift(p) = sum over knots k of  c_k(p) * B_k(depth(p))

``depth`` is the relative cortical depth of a pixel: 0 at the bottom of layer
1 and 1 at the white matter. The ``B_k`` are hat functions on evenly spaced
depth knots, and each ``c_k`` is a coarse smooth field over the section. The
shift is thereby fine along depth, a knot every fraction of the cortex, and
smooth along the cortex. The knots at depth 0 and depth 1 carry no shift, so
the shift is zero at both surfaces: layer 1 and everything outside the cortex
stay where the registration put them.

The fields ``c_k`` are fitted on brightness: the atlas image, read at the
shifted depth, is correlated with the section inside a window about as large
as the cortex is thick, which follows the bands of the layers through
changes in staining. Three penalties keep the shift plausible: it may change
little along the cortex, bend little along depth, and never thin a layer
towards inversion.

The result is a residual in section pixels, x before y: a registration
refined by a residual ``r`` sends the section pixel ``p`` to where it sent
``p + r(p)`` before.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import cv2
import numpy as np
import torch
from torch.nn import functional

from belljar.config import RefinementConfig
from belljar.registration._section_grid import require_section_grid
from belljar.registration.dense import CONTRAST_CLIP_LIMIT, CONTRAST_TILES

if TYPE_CHECKING:
    from numpy.typing import NDArray

    BoolImage = NDArray[np.bool_]
    GreyImage = NDArray[np.uint8]

__all__ = ["CortexDepth", "cortex_depth", "laminar_residual"]

_MIN_CORTEX_PX = 3000
_MIN_SURFACE_PX = 50
# Where the two surfaces lie much nearer or farther apart than the cortex is thick, at the
# midline and where the cortex ends, a depth between them means nothing.
_THICKNESS_BAND = (0.6, 1.6)
_DEPTH_BLUR_SIGMA = 3
_WEIGHT_BLUR_SIGMA = 4
_NEIGHBOURHOOD = np.ones((3, 3), np.uint8)
_DISTANCE_MASK = 5

_BRIGHTNESS_BLUR_SIGMA = 1.0
_MIN_WINDOW = 5
_MIN_VARIANCE = 1e-4
# A layer may thin by this share of its thickness in the atlas before the penalty on
# inversion sets in.
_FREE_THINNING = 0.6


@dataclass(frozen=True, eq=False)
class CortexDepth:
    """The depth coordinate of the cortex of a label image.

    Attributes:
        depth: Relative cortical depth of every pixel: its distance to layer
            1 over the sum of its distances to layer 1 and to the white
            matter. 0 in layer 1, 1 on the white matter.
        step: The displacement in pixels, x before y, that takes a pixel one
            whole cortical depth deeper, of shape (height, width, 2): a shift
            of ``s`` in relative depth is a displacement of ``s * step``.
        weight: How far a pixel counts as cortex with a depth: 1 inside
            well-formed cortex below layer 1, falling to 0 at its borders and
            where the two surfaces are not about a cortex apart.
        thickness: Median over the cortex below layer 1 of the summed
            distances to the two surfaces, in pixels.
    """

    depth: NDArray[np.float32]
    step: NDArray[np.float32]
    weight: NDArray[np.float32]
    thickness: float


def cortex_depth(
    labels: NDArray[np.integer],
    *,
    isocortex_ids: NDArray[np.integer],
    layer_1_ids: NDArray[np.integer],
    layer_6_ids: NDArray[np.integer],
) -> CortexDepth | None:
    """Lay a depth coordinate over the cortex of a label image.

    Depth is measured from layer 1 and not from the pia, so the whole of
    layer 1 has depth 0 and its lower boundary stays where the registration
    put it.

    Args:
        labels: Atlas labels on the section grid.
        isocortex_ids: Structure ids of the isocortex and everything in it.
        layer_1_ids: Structure ids of the cortical layer 1 of every area.
        layer_6_ids: Structure ids of the cortical layer 6 of every area.

    Returns:
        The depth coordinate, or None when the image holds too little cortex
        to lay one: fewer than ``_MIN_CORTEX_PX`` cortex pixels, no cortex
        below layer 1, or fewer than ``_MIN_SURFACE_PX`` pixels of layer 1 or
        of white matter under layer 6.
    """
    isocortex = np.isin(labels, isocortex_ids)
    if isocortex.sum() < _MIN_CORTEX_PX:
        return None
    layer_1 = np.isin(labels, layer_1_ids)
    layer_6 = np.isin(labels, layer_6_ids)
    white_matter = ~isocortex & cv2.dilate(layer_6.astype(np.uint8), _NEIGHBOURHOOD).astype(bool)
    cortex = isocortex & ~layer_1
    if not cortex.any() or layer_1.sum() < _MIN_SURFACE_PX or white_matter.sum() < _MIN_SURFACE_PX:
        return None

    from_layer_1 = cv2.distanceTransform((~layer_1).astype(np.uint8), cv2.DIST_L2, _DISTANCE_MASK)
    from_white_matter = cv2.distanceTransform(
        (~white_matter).astype(np.uint8), cv2.DIST_L2, _DISTANCE_MASK
    )
    span = from_layer_1 + from_white_matter
    thickness = float(np.median(span[cortex]))
    depth = (from_layer_1 / (span + 1e-6)).astype(np.float32)
    thinnest, thickest = _THICKNESS_BAND
    well_formed = cortex & (span > thinnest * thickness) & (span < thickest * thickness)

    along_y, along_x = np.gradient(cv2.GaussianBlur(depth, (0, 0), _DEPTH_BLUR_SIGMA))
    # Depth rises by one over the thickness of the cortex, so its gradient is about one over
    # that thickness. Where it is flatter than half of that, the step is held to twice the
    # thickness instead of growing without bound.
    squared_gradient = np.maximum(along_x**2 + along_y**2, (1 / (2 * thickness)) ** 2)
    step = np.stack([along_x / squared_gradient, along_y / squared_gradient], -1)
    weight = cv2.GaussianBlur(well_formed.astype(np.float32), (0, 0), _WEIGHT_BLUR_SIGMA) * cortex
    return CortexDepth(
        depth=depth,
        step=step.astype(np.float32),
        weight=weight.astype(np.float32),
        thickness=thickness,
    )


def laminar_residual(
    tissue: GreyImage,
    atlas_on_section: GreyImage,
    labels_on_section: NDArray[np.integer],
    tissue_mask: BoolImage,
    *,
    isocortex_ids: NDArray[np.integer],
    layer_1_ids: NDArray[np.integer],
    layer_6_ids: NDArray[np.integer],
    settings: RefinementConfig | None = None,
) -> NDArray[np.float32]:
    """Fit the shift along cortical depth at which the atlas's layers lie on the section's.

    The fit runs on the images reduced so that their long side spans
    ``settings.laminar_working_side`` pixels, on the contrast-enhanced
    section and the atlas image, both lightly blurred. Its loss has four
    parts.

        brightness    One minus the correlation of the section with the
                      shifted atlas image inside a window around every
                      pixel, averaged over the cortex that is tissue.
        along cortex  ``laminar_along_cortex_weight`` times the squared
                      number of control points per side, times the mean
                      squared difference of neighbouring control points.
        along depth   ``laminar_along_depth_weight`` times the squared number
                      of knots, times the mean squared second difference of
                      the shift from knot to knot, the two ends taken as
                      zero.
        inversion     ``laminar_inversion_weight`` times the mean squared
                      amount by which the stretch between two knots thins
                      beyond ``_FREE_THINNING`` of itself.

    A shift is the hyperbolic tangent of a free value times
    ``laminar_max_shift``, so no knot moves farther than that share of the
    cortical depth.

    Only cortex inside ``tissue_mask`` enters the loss, but the fitted shift
    is applied to all of the cortex. Cortex that lies on a gap is therefore
    moved by a shift carried over from the tissue around it, which no
    brightness of its own was compared for.

    Args:
        tissue: 8-bit grayscale section image, bright where there is tissue.
        atlas_on_section: Atlas reference image on the section grid, under
            the registration to refine.
        labels_on_section: Atlas labels on the section grid, under the same
            registration.
        tissue_mask: The section's solid tissue.
        isocortex_ids: Structure ids of the isocortex and everything in it.
        layer_1_ids: Structure ids of the cortical layer 1 of every area.
        layer_6_ids: Structure ids of the cortical layer 6 of every area.
        settings: Refinement settings; the defaults when omitted.

    Returns:
        Array of shape (height, width, 2): the x and y displacement of each
        section pixel, in pixels. It is zero outside the cortex and in layer
        1, and zero everywhere when the labels hold too little cortex for a
        depth coordinate, none of it is tissue, or the reduced image is less
        than two pixels wide or high.

    Raises:
        ValueError: If ``tissue`` or ``atlas_on_section`` is not an 8-bit
            grayscale image, or the images, labels and mask differ in shape.
    """
    if settings is None:
        settings = RefinementConfig()
    require_section_grid(tissue, atlas_on_section, labels_on_section, tissue_mask)
    height, width = tissue.shape
    still = np.zeros((height, width, 2), np.float32)
    cortex = cortex_depth(
        labels_on_section,
        isocortex_ids=isocortex_ids,
        layer_1_ids=layer_1_ids,
        layer_6_ids=layer_6_ids,
    )
    if cortex is None:
        return still

    scale = min(settings.laminar_working_side / max(height, width), 1.0)
    rows, columns = int(round(height * scale)), int(round(width * scale))
    if min(rows, columns) < 2:
        return still

    def reduced(image: NDArray, interpolation: int = cv2.INTER_AREA) -> NDArray:
        return cv2.resize(image, (columns, rows), interpolation=interpolation)

    def brightness(image: GreyImage) -> torch.Tensor:
        return _as_batch(cv2.GaussianBlur(reduced(image), (0, 0), _BRIGHTNESS_BLUR_SIGMA) / 255.0)

    contrast_tissue = np.asarray(
        cv2.createCLAHE(CONTRAST_CLIP_LIMIT, CONTRAST_TILES).apply(tissue), dtype=np.uint8
    )
    tissue_brightness = brightness(contrast_tissue)
    atlas_brightness = brightness(atlas_on_section)
    depth = _as_batch(reduced(cortex.depth, cv2.INTER_LINEAR))
    weight = _as_batch(reduced(cortex.weight * tissue_mask, cv2.INTER_LINEAR))
    if not weight.sum() > 0:
        return still

    knots = settings.laminar_depth_knots
    points = settings.laminar_grid
    # One unit of relative depth as a displacement in the normalised coordinates of the
    # reduced image, where -1 and 1 are the centres of its first and last pixel.
    step = torch.from_numpy(reduced(cortex.step, cv2.INTER_LINEAR) * scale)
    normalised_step = torch.stack(
        [step[..., 0] * 2 / (columns - 1), step[..., 1] * 2 / (rows - 1)], -1
    )[None]
    positions = functional.affine_grid(
        torch.eye(2, 3)[None], [1, 1, rows, columns], align_corners=True
    )
    hats = _depth_hats(depth, knots) * weight.clamp(max=1)
    window = max(
        int(settings.laminar_window_share * cortex.thickness * scale) // 2 * 2 + 1, _MIN_WINDOW
    )

    free = torch.zeros(1, knots - 1, points, points, requires_grad=True)
    optimiser = torch.optim.Adam([free], lr=settings.laminar_learning_rate)
    for _ in range(settings.laminar_iterations):
        control = settings.laminar_max_shift * torch.tanh(free)
        shift = (
            functional.interpolate(control, (rows, columns), mode="bicubic", align_corners=True)
            * hats
        ).sum(1)
        shifted_atlas = functional.grid_sample(
            atlas_brightness,
            positions + shift[..., None] * normalised_step,
            mode="bilinear",
            padding_mode="border",
            align_corners=True,
        )
        loss = 1 - _local_correlation(tissue_brightness, shifted_atlas, weight, window)
        # A knot of zero shift is put at either end of the depth axis: the two surfaces.
        pinned = functional.pad(control, (0, 0, 0, 0, 1, 1))
        between_knots = pinned[:, 1:] - pinned[:, :-1]
        along_cortex = (control[:, :, 1:] - control[:, :, :-1]).pow(2).mean() + (
            control[:, :, :, 1:] - control[:, :, :, :-1]
        ).pow(2).mean()
        along_depth = (between_knots[:, 1:] - between_knots[:, :-1]).pow(2).mean()
        inversion = torch.relu(-between_knots * knots - _FREE_THINNING).pow(2).mean()
        optimiser.zero_grad()
        (
            loss
            + settings.laminar_along_cortex_weight * points * points * along_cortex
            + settings.laminar_along_depth_weight * knots * knots * along_depth
            + settings.laminar_inversion_weight * inversion
        ).backward()
        optimiser.step()

    control = (settings.laminar_max_shift * torch.tanh(free)).detach()
    dense = functional.interpolate(control, (height, width), mode="bicubic", align_corners=True)
    shift = (dense * _depth_hats(_as_batch(cortex.depth), knots)).sum(1)[0].numpy() * cortex.weight
    return (shift[..., None] * cortex.step).astype(np.float32)


def _as_batch(image: NDArray) -> torch.Tensor:
    """An image as a float32 tensor of shape (1, 1, rows, columns)."""
    return torch.from_numpy(np.ascontiguousarray(image))[None, None].float()


def _depth_hats(depth: torch.Tensor, knots: int) -> torch.Tensor:
    """The hat function of every knot inside the cortex, evaluated at each pixel's depth.

    Args:
        depth: Relative depth, of shape (1, 1, rows, columns).
        knots: Number of knot spacings between depth 0 and depth 1.

    Returns:
        Tensor of shape (1, knots - 1, rows, columns): channel ``k`` is 1
        where depth is ``(k + 1) / knots`` and falls linearly to 0 at the
        knots on either side.
    """
    inner_knots = torch.arange(1, knots).view(1, -1, 1, 1)
    return torch.clamp(1 - torch.abs(depth * knots - inner_knots), min=0)


def _box_mean(image: torch.Tensor, window: int) -> torch.Tensor:
    """Mean over a square window around every pixel, counting only pixels inside the image."""
    half = window // 2
    along_y = functional.avg_pool2d(image, (window, 1), 1, (half, 0), count_include_pad=False)
    return functional.avg_pool2d(along_y, (1, window), 1, (0, half), count_include_pad=False)


def _local_correlation(
    first: torch.Tensor, second: torch.Tensor, weight: torch.Tensor, window: int
) -> torch.Tensor:
    """Correlation of two images inside a window around every pixel, averaged under a weight.

    Variances are held above ``_MIN_VARIANCE``, so a window of one brightness
    gives a correlation of zero and not a division by zero.
    """
    first_mean = _box_mean(first, window)
    second_mean = _box_mean(second, window)
    covariance = _box_mean(first * second, window) - first_mean * second_mean
    first_variance = _box_mean(first * first, window) - first_mean * first_mean
    second_variance = _box_mean(second * second, window) - second_mean * second_mean
    correlation = covariance / torch.sqrt(
        torch.clamp(first_variance, min=_MIN_VARIANCE)
        * torch.clamp(second_variance, min=_MIN_VARIANCE)
    )
    return (correlation * weight).sum() / weight.sum()
