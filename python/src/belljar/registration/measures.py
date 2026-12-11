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
a boolean image, all of the same shape.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
from typing import TYPE_CHECKING

import cv2
import numpy as np

from belljar.registration._geometry import (
    LabelMasks,
    cortical_borders,
    dilate,
    distance_to,
)
from belljar.registration._images import disc
from belljar.registration._plain import plain_fields
from belljar.registration.atlas_cut import tissue_fit

if TYPE_CHECKING:
    from numpy.typing import NDArray

    from belljar.atlas.structure_groups import StructureGroups

    BoolImage = NDArray[np.bool_]
    FloatImage = NDArray[np.float32]
    LabelImage = NDArray[np.integer]
    TissueImage = NDArray[np.uint8]

SMOOTHING_SIGMA = 1.5
BOUNDARY_STEP_RADIUS = 6
LAYER4_SHIFTS_PERCENT: tuple[float, ...] = tuple(float(percent) for percent in range(-14, 15))

_SPREAD_FLOOR = 1e-6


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
        """Return the measures as JSON-safe values keyed by field name."""
        return plain_fields(self)


def tissue_reference_mask(tissue: TissueImage) -> BoolImage:
    """Find the tissue of a section for scoring.

    Thresholds the blurred image at half its Otsu level, closes small holes,
    and keeps every connected piece holding at least 3% of the foreground, so
    a section torn in two keeps both halves while debris is dropped. The
    largest piece is kept whatever its share, so an image that has any
    foreground never yields an empty mask.

    Args:
        tissue: 8-bit grayscale section, bright tissue on a dark slide.

    Returns:
        Boolean mask of the tissue.
    """
    blurred = cv2.GaussianBlur(tissue, (0, 0), 3)
    otsu_level, _ = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    foreground = (blurred > 0.5 * otsu_level).astype(np.uint8)
    closed = cv2.morphologyEx(foreground, cv2.MORPH_CLOSE, disc(15))
    count, components, stats, _ = cv2.connectedComponentsWithStats(closed)
    if count <= 1:
        return closed.astype(bool)
    areas = stats[1:, cv2.CC_STAT_AREA]
    keep = areas >= 0.03 * areas.sum()
    keep[np.argmax(areas)] = True
    return np.isin(components, 1 + np.flatnonzero(keep))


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
    return _variance_explained(_Section(tissue, labels, tissue_mask))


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
    section = _Section(tissue, labels, tissue_mask)
    return SectionMeasures(
        outline=tissue_fit(section.labels, section.tissue_mask),
        coverage=_coverage(section.labelled, section.tissue_mask),
        step=_boundary_step(section, groups, BOUNDARY_STEP_RADIUS),
        l4_band=_layer4_band(section, groups),
        l4_offset=_layer4_offset(section, groups),
        granule=_granule_score(section, groups),
        l23_l1=_pooled_layer_contrast(section, groups),
        variance_explained=_variance_explained(section),
        edge_alignment=_edge_alignment(section),
    )


class _Section:
    """One section's images with the intermediates its measures share, each computed once.
    """

    def __init__(self, tissue: TissueImage, labels: LabelImage, tissue_mask: BoolImage) -> None:
        self.tissue = tissue
        self.labels = labels
        self.tissue_mask = _as_mask(tissue_mask)
        self.masks = LabelMasks(labels)

    @cached_property
    def labelled(self) -> BoolImage:
        """Pixels that carry any label."""
        return self.labels > 0

    @cached_property
    def smooth(self) -> FloatImage:
        """The section smoothed at ``SMOOTHING_SIGMA``."""
        return _smoothed(self.tissue, SMOOTHING_SIGMA)

    @cached_property
    def tissue_values(self) -> NDArray[np.float32]:
        """Smoothed brightness of the tissue pixels, in row order."""
        return self.smooth[self.tissue_mask]

    @cached_property
    def spread(self) -> float:
        """Standard deviation of the tissue's brightness, floored away from zero."""
        return float(self.tissue_values.std()) + _SPREAD_FLOOR

    def contrast(self, first: BoolImage, second: BoolImage) -> float:
        """Mean brightness of ``first`` minus that of ``second``, in tissue standard deviations."""
        return _contrast(self.smooth, first, second, self.spread)

    def z_score(self, ids: NDArray[np.int64]) -> float | None:
        """Mean brightness of the structures in ``ids`` against the whole tissue.

        None when they cover 50 pixels or fewer of the tissue.
        """
        region = self.masks.of(ids) & self.tissue_mask
        if region.sum() <= 50:
            return None
        return float(self.smooth[region].mean() - self.tissue_values.mean()) / self.spread


def _coverage(labelled: BoolImage, tissue_mask: BoolImage) -> float:
    return float((labelled & tissue_mask).sum() / max(tissue_mask.sum(), 1))


def _boundary_step(section: _Section, groups: StructureGroups, radius: int) -> float | None:
    layer_1 = section.masks.of(groups.layer_1)
    layer_2_3 = section.masks.of(groups.layer_2_3)
    boundary = (dilate(layer_1) & layer_2_3) | (dilate(layer_2_3) & layer_1)
    # A boundary on the tissue edge compares tissue with slide, not layer with layer.
    boundary &= cv2.erode(section.tissue_mask.astype(np.uint8), disc(2 * radius + 1)).astype(bool)
    if boundary.sum() < 100:
        return None
    reach = disc(2 * radius + 1)
    near = cv2.dilate(boundary.astype(np.uint8), reach).astype(bool) & section.tissue_mask
    above = near & layer_1
    below = near & layer_2_3
    if above.sum() < 200 or below.sum() < 200:
        return None
    return section.contrast(below, above)


def _layer4_band(section: _Section, groups: StructureGroups) -> float | None:
    sensory = section.masks.of(groups.sensory_cortex) & section.tissue_mask
    layer_4 = section.masks.of(groups.layer_4) & sensory
    layer_5 = section.masks.of(groups.layer_5) & sensory
    if layer_4.sum() <= 300 or layer_5.sum() <= 300:
        return None
    return section.contrast(layer_4, layer_5)


def _layer4_offset(section: _Section, groups: StructureGroups) -> float | None:
    """The shift of ``LAYER4_SHIFTS_PERCENT`` with the highest layer 4 minus layer 5 contrast."""
    borders = cortical_borders(section.masks, groups, min_cortex_px=3000)
    if borders is None:
        return None
    cortex, pia, white_matter = borders
    sensory = section.masks.of(groups.sensory_cortex) & section.tissue_mask
    if sensory.sum() < 1500:
        return None

    depth = cv2.GaussianBlur(distance_to(pia), (0, 0), 2)
    thickness = float(np.median((depth + distance_to(white_matter))[cortex]))
    down_y, down_x = np.gradient(depth)
    length = np.sqrt(down_x**2 + down_y**2) + 1e-6
    down_x, down_y = down_x / length, down_y / length

    # Only sensory cortex is read from each shifted image, so the shifting is
    # done inside its bounding box.
    window = _bounding_window(sensory)
    sensory = sensory[window]
    smooth = section.smooth[window]
    down_x, down_y = down_x[window], down_y[window]
    rows, cols = np.mgrid[window].astype(np.float32)

    # cv2.remap takes no 32-bit integer image, and a float32 copy cannot hold
    # structure ids above 2**24 exactly, so the two layers travel as small codes.
    codes = np.zeros(section.labels.shape, np.uint8)
    codes[section.masks.of(groups.layer_4)] = 1
    codes[section.masks.of(groups.layer_5)] = 2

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
            contrasts[index] = _contrast(smooth, layer_4, layer_5, section.spread)
    if np.isnan(contrasts).all():
        return None
    return LAYER4_SHIFTS_PERCENT[int(np.nanargmax(contrasts))]


def _granule_score(section: _Section, groups: StructureGroups) -> float | None:
    return section.z_score(groups.dentate_granule)


def _pooled_layer_contrast(section: _Section, groups: StructureGroups) -> float | None:
    layer_2_3 = section.z_score(groups.any_region_layer_2_3)
    layer_1 = section.z_score(groups.any_region_layer_1)
    if layer_2_3 is None or layer_1 is None:
        return None
    return layer_2_3 - layer_1


def _variance_explained(section: _Section) -> float | None:
    values = section.tissue_values.astype(np.float64)
    if values.size == 0:
        return None
    total = ((values - values.mean()) ** 2).sum()
    if total == 0:
        return None
    _, id_position = section.masks.index
    label_index = id_position[section.tissue_mask]
    counts = np.bincount(label_index)
    sums = np.bincount(label_index, weights=values)
    # Ids of the image that lie wholly outside the tissue have no pixel here.
    label_means = np.divide(sums, counts, out=np.zeros_like(sums), where=counts > 0)
    residual = ((values - label_means[label_index]) ** 2).sum()
    return float(1 - residual / total)


def _edge_alignment(section: _Section) -> float | None:
    smooth = _smoothed(section.tissue, sigma=2.0)
    gradient = np.hypot(
        cv2.Sobel(smooth, cv2.CV_32F, 1, 0),
        cv2.Sobel(smooth, cv2.CV_32F, 0, 1),
    )
    # The tissue outline is the strongest edge in the image; starting the interior
    # 15 px inside it keeps that edge out of both means.
    interior = cv2.erode(section.tissue_mask.astype(np.uint8), disc(31)).astype(bool)
    edges = _label_edges(section.labels) & interior & section.labelled
    if not edges.any():
        return None
    interior_gradient = gradient[interior].mean()
    if interior_gradient == 0:
        return None
    return float(gradient[edges].mean() / interior_gradient)


def _contrast(smooth: FloatImage, first: BoolImage, second: BoolImage, spread: float) -> float:
    return float(smooth[first].mean() - smooth[second].mean()) / spread


def _bounding_window(mask: BoolImage) -> tuple[slice, slice]:
    """Row and column slices of the smallest box holding every pixel of a non-empty mask."""
    rows = np.flatnonzero(mask.any(axis=1))
    cols = np.flatnonzero(mask.any(axis=0))
    return slice(int(rows[0]), int(rows[-1]) + 1), slice(int(cols[0]), int(cols[-1]) + 1)


def _as_mask(mask: NDArray) -> BoolImage:
    return np.asarray(mask, dtype=bool)


def _smoothed(tissue: TissueImage, sigma: float) -> FloatImage:
    """Blur the section while it is still 8-bit, then convert to float32.

    Blurring before the conversion rounds the result to whole grey levels;
    every measure is defined on that rounded image.
    """
    return cv2.GaussianBlur(tissue, (0, 0), sigma).astype(np.float32)


def _label_edges(labels: LabelImage) -> BoolImage:
    """Pixels whose neighbour below or to the right carries a different label."""
    ids = labels.astype(np.int64)
    edges = np.zeros(ids.shape, dtype=bool)
    edges[:-1] |= ids[:-1] != ids[1:]
    edges[:, :-1] |= ids[:, :-1] != ids[:, 1:]
    return edges
