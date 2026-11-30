"""Label-free measures of how well atlas labels sit on a tissue section.

None of these needs hand-drawn labels: each compares the registered label
image with the brightness of the section itself, inside a mask of the tissue.

    outline             Dice between the labelled area and the tissue.
    coverage            Share of the tissue that carries a label.
    step                Brightness just below the layer 1 | layer 2/3 boundary
                        minus just above it, in tissue standard deviations.
                        Two-sided: it falls when the boundary is drawn too
                        shallow as well as too deep.
    l4_band             Layer 4 minus layer 5 brightness in sensory cortex, in
                        tissue standard deviations.
    l4_offset           Depth shift, in percent of cortical thickness, that
                        would put the layer 4 label on the bright band. 0 is on
                        the band; negative means the band is shallower than the
                        label.
    granule             Dentate granule layer brightness against the tissue
                        mean, in tissue standard deviations.
    l23_l1              Layer 2/3 minus layer 1 brightness, in tissue standard
                        deviations, pooled over every layered structure of the
                        section. One-sided: it falls when the boundary is drawn
                        too deep and hardly moves when it is drawn too shallow.
    variance_explained  Share of the tissue's brightness variance explained by
                        giving every label its mean brightness.
    edge_alignment      Mean brightness gradient on label boundaries over the
                        mean gradient across the tissue interior. Above 1 when
                        boundaries follow edges in the image.

Every measure except variance explained and edge alignment assumes that bright
means more cell bodies, so brightfield images must be inverted before they are
scored. Those two are stain-independent.

All functions take the section as an 8-bit grayscale image, the labels as an
integer image of atlas structure ids (0 for unlabelled) and the tissue mask as
a boolean image, all of the same shape. Each raises ``ValueError`` before
computing anything when an image is not two-dimensional, when two images
differ in shape, or when the section is not uint8.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING

import cv2
import numpy as np

from belljar.evaluation._geometry import (
    cortical_borders,
    dilate,
    disc,
    distance_to,
    require_images,
)

if TYPE_CHECKING:
    from numpy.typing import NDArray

    from belljar.evaluation.structures import StructureGroups

    BoolImage = NDArray[np.bool_]
    FloatImage = NDArray[np.float32]
    LabelImage = NDArray[np.integer]
    TissueImage = NDArray[np.uint8]

SMOOTHING_SIGMA = 1.5
LAYER4_SHIFTS_PERCENT = np.arange(-14, 15, 1.0)

_SPREAD_FLOOR = 1e-6


@dataclass(frozen=True)
class Layer4Offset:
    """Where the layer 4 label sits against the bright band of sensory cortex.

    Attributes:
        best_percent: Depth shift of the labels, in percent of cortical
            thickness, with the highest layer 4 minus layer 5 contrast.
            Positive moves the labels deeper.
        contrast_at_zero: The contrast with the labels where they are, or None
            when either layer covers too little sensory cortex there.
        contrast_at_best: The contrast at ``best_percent``.
        thickness_px: Median cortical thickness in pixels.
    """

    best_percent: float
    contrast_at_zero: float | None
    contrast_at_best: float
    thickness_px: float


@dataclass(frozen=True)
class SectionMeasures:
    """Every label-free measure for one section; None where one cannot be computed."""

    outline: float
    coverage: float
    step: float | None
    l4_band: float | None
    l4_offset: float | None
    granule: float | None
    l23_l1: float | None
    variance_explained: float | None
    edge_alignment: float | None

    def to_dict(self) -> dict[str, float | None]:
        """Return the measures keyed by field name."""
        return asdict(self)


def tissue_reference_mask(tissue: TissueImage) -> BoolImage:
    """Find the tissue of a section for scoring.

    Thresholds the blurred image at half its Otsu level, closes small holes,
    and keeps every connected piece holding at least 3% of the foreground, so
    a section torn in two keeps both halves while debris is dropped.

    Args:
        tissue: 8-bit grayscale section, bright tissue on a dark slide.

    Returns:
        Boolean mask of the tissue.
    """
    require_images(tissue=tissue)
    blurred = cv2.GaussianBlur(tissue, (0, 0), 3)
    otsu_level, _ = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    foreground = (blurred > 0.5 * otsu_level).astype(np.uint8)
    closed = cv2.morphologyEx(foreground, cv2.MORPH_CLOSE, disc(7))
    count, components, stats, _ = cv2.connectedComponentsWithStats(closed)
    if count <= 1:
        return closed.astype(bool)
    areas = stats[1:, cv2.CC_STAT_AREA]
    kept = 1 + np.flatnonzero(areas >= 0.03 * areas.sum())
    return np.isin(components, kept)


def outline_dice(labels: LabelImage, tissue_mask: BoolImage) -> float:
    """Dice overlap between the labelled area and the tissue.

    Args:
        labels: Label image; any nonzero pixel counts as labelled.
        tissue_mask: Boolean mask of the tissue.

    Returns:
        Dice coefficient in [0, 1]; 0 when both are empty.
    """
    require_images(labels=labels, tissue_mask=tissue_mask)
    labelled = labels > 0
    tissue_mask = _as_mask(tissue_mask)
    overlap = (labelled & tissue_mask).sum()
    return float(2 * overlap / max(labelled.sum() + tissue_mask.sum(), 1))


def coverage(labels: LabelImage, tissue_mask: BoolImage) -> float:
    """Share of the tissue that carries a label.

    Args:
        labels: Label image; any nonzero pixel counts as labelled.
        tissue_mask: Boolean mask of the tissue.

    Returns:
        Fraction in [0, 1]; 0 when the mask is empty.
    """
    require_images(labels=labels, tissue_mask=tissue_mask)
    tissue_mask = _as_mask(tissue_mask)
    return float(((labels > 0) & tissue_mask).sum() / max(tissue_mask.sum(), 1))


def boundary_step(
    tissue: TissueImage,
    labels: LabelImage,
    tissue_mask: BoolImage,
    groups: StructureGroups,
    radius: int = 6,
) -> float | None:
    """Brightness step across the layer 1 | layer 2/3 boundary.

    Compares the layer 2/3 pixels within ``radius`` of the boundary with the
    layer 1 pixels within ``radius`` of it. Layer 1 is cell-sparse, so the step
    is largest when the boundary is drawn where the tissue brightens.

    Args:
        tissue: 8-bit grayscale section.
        labels: Label image.
        tissue_mask: Boolean mask of the tissue.
        groups: Structure id groups of the atlas the labels come from.
        radius: Half-width in pixels of the strip compared on each side.

    Returns:
        Layer 2/3 minus layer 1 brightness in tissue standard deviations, or
        None when too little of the boundary lies inside the tissue.
    """
    require_images(tissue=tissue, labels=labels, tissue_mask=tissue_mask)
    tissue_mask = _as_mask(tissue_mask)
    layer_1 = np.isin(labels, groups.layer_1)
    layer_2_3 = np.isin(labels, groups.layer_2_3)
    boundary = (dilate(layer_1) & layer_2_3) | (dilate(layer_2_3) & layer_1)
    # A boundary on the tissue edge compares tissue with slide, not layer with layer.
    boundary &= cv2.erode(tissue_mask.astype(np.uint8), disc(radius)).astype(bool)
    if boundary.sum() < 100:
        return None
    near = cv2.dilate(boundary.astype(np.uint8), disc(radius)).astype(bool) & tissue_mask
    above = near & layer_1
    below = near & layer_2_3
    if above.sum() < 200 or below.sum() < 200:
        return None
    smooth = _smoothed(tissue)
    return _contrast(smooth, below, above, _spread(smooth, tissue_mask))


def layer4_band(
    tissue: TissueImage,
    labels: LabelImage,
    tissue_mask: BoolImage,
    groups: StructureGroups,
) -> float | None:
    """Layer 4 minus layer 5 brightness in sensory cortex.

    Args:
        tissue: 8-bit grayscale section.
        labels: Label image.
        tissue_mask: Boolean mask of the tissue.
        groups: Structure id groups of the atlas the labels come from.

    Returns:
        The contrast in tissue standard deviations, or None when either layer
        covers 300 pixels or fewer of sensory cortex.
    """
    require_images(tissue=tissue, labels=labels, tissue_mask=tissue_mask)
    tissue_mask = _as_mask(tissue_mask)
    sensory = np.isin(labels, groups.sensory_cortex) & tissue_mask
    layer_4 = np.isin(labels, groups.layer_4) & sensory
    layer_5 = np.isin(labels, groups.layer_5) & sensory
    if layer_4.sum() <= 300 or layer_5.sum() <= 300:
        return None
    smooth = _smoothed(tissue)
    return _contrast(smooth, layer_4, layer_5, _spread(smooth, tissue_mask))


def layer4_offset(
    tissue: TissueImage,
    labels: LabelImage,
    tissue_mask: BoolImage,
    groups: StructureGroups,
    region: BoolImage | None = None,
) -> Layer4Offset | None:
    """Find the depth shift that would put the layer 4 label on the bright band.

    Slides the layer 4 and layer 5 labels along the cortical depth axis, from
    14% of the cortical thickness shallower to 14% deeper in 1% steps, and
    reports the shift with the highest layer 4 minus layer 5 contrast in
    sensory cortex.

    Args:
        tissue: 8-bit grayscale section.
        labels: Label image.
        tissue_mask: Boolean mask of the tissue.
        groups: Structure id groups of the atlas the labels come from.
        region: Optional boolean mask restricting the measurement to part of
            the sensory cortex.

    Returns:
        The offset, or None when the section has too little cortex, no
        labelled pia or white matter border, or too little sensory cortex.
    """
    require_images(tissue=tissue, labels=labels, tissue_mask=tissue_mask, region=region)
    tissue_mask = _as_mask(tissue_mask)
    borders = cortical_borders(labels, groups, min_cortex_px=3000)
    if borders is None:
        return None
    cortex, pia, white_matter = borders
    sensory = np.isin(labels, groups.sensory_cortex) & tissue_mask
    if region is not None:
        sensory &= _as_mask(region)
    if sensory.sum() < 1500:
        return None

    depth = cv2.GaussianBlur(distance_to(pia), (0, 0), 2)
    thickness = float(np.median((depth + distance_to(white_matter))[cortex]))
    down_y, down_x = np.gradient(depth)
    length = np.sqrt(down_x**2 + down_y**2) + 1e-6
    down_x, down_y = down_x / length, down_y / length
    rows, cols = np.mgrid[0 : labels.shape[0], 0 : labels.shape[1]].astype(np.float32)

    # cv2.remap takes no 32-bit integer image, and a float32 copy cannot hold
    # structure ids above 2**24 exactly, so the two layers travel as small codes.
    codes = np.zeros(labels.shape, np.uint8)
    codes[np.isin(labels, groups.layer_4)] = 1
    codes[np.isin(labels, groups.layer_5)] = 2

    smooth = _smoothed(tissue)
    spread = _spread(smooth, tissue_mask)
    contrasts = np.full(len(LAYER4_SHIFTS_PERCENT), np.nan)
    for index, percent in enumerate(LAYER4_SHIFTS_PERCENT):
        # A float32 scalar keeps the sampling grid in single precision under both
        # NumPy 1 and NumPy 2 promotion rules; a float64 one would not under NumPy 2.
        shift_px = np.float32(percent / 100 * thickness)
        moved = cv2.remap(
            codes,
            (cols - shift_px * down_x).astype(np.float32),
            (rows - shift_px * down_y).astype(np.float32),
            cv2.INTER_NEAREST,
        )
        layer_4 = (moved == 1) & sensory
        layer_5 = (moved == 2) & sensory
        if layer_4.sum() > 150 and layer_5.sum() > 150:
            contrasts[index] = _contrast(smooth, layer_4, layer_5, spread)
    if np.isnan(contrasts).all():
        return None
    best = int(np.nanargmax(contrasts))
    at_zero = contrasts[len(LAYER4_SHIFTS_PERCENT) // 2]
    return Layer4Offset(
        best_percent=float(LAYER4_SHIFTS_PERCENT[best]),
        contrast_at_zero=None if np.isnan(at_zero) else float(at_zero),
        contrast_at_best=float(contrasts[best]),
        thickness_px=thickness,
    )


def granule_score(
    tissue: TissueImage,
    labels: LabelImage,
    tissue_mask: BoolImage,
    groups: StructureGroups,
) -> float | None:
    """Dentate granule layer brightness against the tissue mean.

    The granule layer is the densest band of cell bodies in the section, so a
    label that sits on it reads several standard deviations above the mean.

    Args:
        tissue: 8-bit grayscale section.
        labels: Label image.
        tissue_mask: Boolean mask of the tissue.
        groups: Structure id groups of the atlas the labels come from.

    Returns:
        The z-score of the labelled granule layer, or None when it covers 50
        pixels or fewer of the tissue.
    """
    require_images(tissue=tissue, labels=labels, tissue_mask=tissue_mask)
    tissue_mask = _as_mask(tissue_mask)
    return _z_score(_smoothed(tissue), labels, groups.dentate_granule, tissue_mask)


def pooled_layer_contrast(
    tissue: TissueImage,
    labels: LabelImage,
    tissue_mask: BoolImage,
    groups: StructureGroups,
) -> float | None:
    """Brightness of all layer 2/3 minus all layer 1, pooled over the section.

    Reads the any-region layer sets of ``StructureGroups``, so layered
    structures outside the isocortex count. The measure is one-sided: labels
    drawn too deep put bright layer 2/3 tissue under the layer 1 label and
    lower it, while labels drawn too shallow leave the layer 1 label on the
    dim outer fringe of the tissue and hardly move it. ``boundary_step``
    reacts to both.

    Args:
        tissue: 8-bit grayscale section.
        labels: Label image.
        tissue_mask: Boolean mask of the tissue.
        groups: Structure id groups of the atlas the labels come from.

    Returns:
        Difference of the two z-scores, or None when either layer covers 50
        pixels or fewer of the tissue.
    """
    require_images(tissue=tissue, labels=labels, tissue_mask=tissue_mask)
    tissue_mask = _as_mask(tissue_mask)
    smooth = _smoothed(tissue)
    layer_2_3 = _z_score(smooth, labels, groups.any_region_layer_2_3, tissue_mask)
    layer_1 = _z_score(smooth, labels, groups.any_region_layer_1, tissue_mask)
    if layer_2_3 is None or layer_1 is None:
        return None
    return layer_2_3 - layer_1


def variance_explained(
    tissue: TissueImage, labels: LabelImage, tissue_mask: BoolImage
) -> float | None:
    """Share of the tissue's brightness variance explained by the labels.

    Replaces every pixel with the mean brightness of its label and measures
    how much of the variance survives. Unlabelled tissue counts as one label.

    Args:
        tissue: 8-bit grayscale section.
        labels: Label image.
        tissue_mask: Boolean mask of the tissue.

    Returns:
        Fraction in [0, 1], or None when the mask is empty or the tissue has
        no brightness variation.
    """
    require_images(tissue=tissue, labels=labels, tissue_mask=tissue_mask)
    tissue_mask = _as_mask(tissue_mask)
    values = _smoothed(tissue).astype(np.float64)[tissue_mask]
    if values.size == 0:
        return None
    total = ((values - values.mean()) ** 2).sum()
    if total == 0:
        return None
    _, label_index = np.unique(labels[tissue_mask], return_inverse=True)
    label_means = np.bincount(label_index, weights=values) / np.bincount(label_index)
    residual = ((values - label_means[label_index]) ** 2).sum()
    return float(1 - residual / total)


def edge_alignment(tissue: TissueImage, labels: LabelImage, tissue_mask: BoolImage) -> float | None:
    """Brightness gradient on label boundaries relative to the tissue interior.

    Args:
        tissue: 8-bit grayscale section.
        labels: Label image.
        tissue_mask: Boolean mask of the tissue.

    Returns:
        Mean gradient magnitude on label boundaries divided by the mean over
        the tissue interior, or None when no boundary lies in the interior or
        the interior is flat.
    """
    require_images(tissue=tissue, labels=labels, tissue_mask=tissue_mask)
    smooth = _smoothed(tissue, sigma=2.0)
    gradient = np.hypot(
        cv2.Sobel(smooth, cv2.CV_32F, 1, 0),
        cv2.Sobel(smooth, cv2.CV_32F, 0, 1),
    )
    # The tissue outline is the strongest edge in the image; starting the interior
    # 15 px inside it keeps that edge out of both means.
    interior = cv2.erode(_as_mask(tissue_mask).astype(np.uint8), disc(15)).astype(bool)
    edges = _label_edges(labels) & interior & (labels > 0)
    if not edges.any():
        return None
    interior_gradient = gradient[interior].mean()
    if interior_gradient == 0:
        return None
    return float(gradient[edges].mean() / interior_gradient)


def section_measures(
    tissue: TissueImage,
    labels: LabelImage,
    tissue_mask: BoolImage,
    groups: StructureGroups,
) -> SectionMeasures:
    """Compute every label-free measure for one registered section.

    Args:
        tissue: 8-bit grayscale section, bright where cell bodies are dense.
        labels: Label image registered onto the section.
        tissue_mask: Boolean mask of the tissue; see ``tissue_reference_mask``.
        groups: Structure id groups of the atlas the labels come from.

    Returns:
        The measures, with None for any that the section cannot support.
    """
    require_images(tissue=tissue, labels=labels, tissue_mask=tissue_mask)
    offset = layer4_offset(tissue, labels, tissue_mask, groups)
    return SectionMeasures(
        outline=outline_dice(labels, tissue_mask),
        coverage=coverage(labels, tissue_mask),
        step=boundary_step(tissue, labels, tissue_mask, groups),
        l4_band=layer4_band(tissue, labels, tissue_mask, groups),
        l4_offset=None if offset is None else offset.best_percent,
        granule=granule_score(tissue, labels, tissue_mask, groups),
        l23_l1=pooled_layer_contrast(tissue, labels, tissue_mask, groups),
        variance_explained=variance_explained(tissue, labels, tissue_mask),
        edge_alignment=edge_alignment(tissue, labels, tissue_mask),
    )


def _as_mask(mask: NDArray) -> BoolImage:
    return np.asarray(mask, dtype=bool)


def _smoothed(tissue: TissueImage, sigma: float = SMOOTHING_SIGMA) -> FloatImage:
    """Blur the section while it is still 8-bit, then convert to float32.

    Blurring before the conversion rounds the result to whole grey levels;
    every measure is defined on that rounded image.
    """
    return cv2.GaussianBlur(tissue, (0, 0), sigma).astype(np.float32)


def _spread(smooth: FloatImage, tissue_mask: BoolImage) -> float:
    """Standard deviation of the tissue's brightness, floored away from zero."""
    return float(smooth[tissue_mask].std()) + _SPREAD_FLOOR


def _contrast(smooth: FloatImage, first: BoolImage, second: BoolImage, spread: float) -> float:
    """Mean brightness of ``first`` minus that of ``second``, in units of ``spread``."""
    return float(smooth[first].mean() - smooth[second].mean()) / spread


def _z_score(
    smooth: FloatImage,
    labels: LabelImage,
    ids: NDArray[np.int64],
    tissue_mask: BoolImage,
) -> float | None:
    """Mean brightness of the structures in ``ids`` against the whole tissue."""
    region = np.isin(labels, ids) & tissue_mask
    if region.sum() <= 50:
        return None
    return _contrast(smooth, region, tissue_mask, _spread(smooth, tissue_mask))


def _label_edges(labels: LabelImage) -> BoolImage:
    """Pixels whose neighbour below or to the right carries a different label."""
    ids = labels.astype(np.int64)
    edges = np.zeros(ids.shape, dtype=bool)
    edges[:-1] |= ids[:-1] != ids[1:]
    edges[:, :-1] |= ids[:, :-1] != ids[:, 1:]
    return edges
