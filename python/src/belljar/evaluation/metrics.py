"""Measures of registered labels against hand-drawn labels, and paired comparison of runs.

    Dice per structure     Overlap of ten large structures, the five cortical
                           layers and the brain outline.
    Hausdorff distance     How far the outline of each of those structures
                           lies from the hand-drawn one at the 95th
                           percentile, measured both ways.
    Layer accuracy         Share of the hand-drawn cortical layer pixels that
                           the registration puts in the same layer.
    Boundary distance      How far each registered layer interface lies from
                           the hand-drawn one, measured both ways.
    Jaggedness             Fine staircase amplitude of the layer boundaries, in
                           pixels. Needs no hand-drawn labels.
    Waviness               Spread of each layer interface's cortical depth over
                           a short stretch, in pixels. Needs no hand-drawn
                           labels.

Label images hold one atlas structure id per pixel, 0 for unlabelled. Every
function raises ``ValueError`` before computing anything when an image is not
two-dimensional or when two images differ in shape.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

import cv2
import numpy as np
from scipy import ndimage, stats

from belljar.evaluation._geometry import (
    LabelMasks,
    cortical_borders,
    dilate,
    distance_to,
    require_images,
)
from belljar.evaluation._plain import plain_fields, plain_number
from belljar.evaluation.structures import LAYER_NAMES

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from numpy.typing import NDArray

    from belljar.evaluation.structures import StructureGroups

    BoolImage = NDArray[np.bool_]
    LabelImage = NDArray[np.integer]

BRAIN_OUTLINE = "Brain outline"

LAYER_INTERFACES: tuple[str, ...] = (
    "L1 | L2/3",
    "L2/3 | L4",
    "L4 | L5",
    "L5 | L6",
    "L6 | white matter",
)

# Layer code of labelled tissue outside the five cortical layers; see ``layer_code_map``.
_BELOW_CORTEX = 6

BOOTSTRAP_RESAMPLES = 10_000
BOOTSTRAP_CONFIDENCE = 0.95
BOOTSTRAP_SEED = 0
MIN_PAIRS_FOR_STATISTICS = 6


@dataclass(frozen=True)
class DistanceSummary:
    """Distribution of the distances between two versions of a layer interface.

    Attributes:
        median: Median distance, in the unit of the enclosing result.
        mean: Mean distance.
        p95: 95th percentile of the distance.
        within_50um: Share of distances of at most 50 micrometres, or None
            when the pixel size is unknown.
    """

    median: float
    mean: float
    p95: float
    within_50um: float | None

    def to_dict(self) -> dict[str, float | None]:
        """Return the fields as JSON-safe values keyed by field name."""
        return plain_fields(self)


@dataclass(frozen=True)
class LayerBoundaryDistances:
    """Distances between registered and hand-drawn layer interfaces.

    Attributes:
        unit: "um" when a pixel size was given, otherwise "px".
        interfaces: Summary per interface, keyed by the names in
            ``LAYER_INTERFACES``. An interface shorter than 50 pixels in either
            image is left out.
        pooled: Summary over the distances of all measured interfaces
            together, or None when none could be measured.
    """

    unit: Literal["px", "um"]
    interfaces: dict[str, DistanceSummary]
    pooled: DistanceSummary | None

    @property
    def mean_of_medians(self) -> float | None:
        """Mean of the per-interface medians, or None when none could be measured."""
        if not self.interfaces:
            return None
        return float(np.mean([summary.median for summary in self.interfaces.values()]))

    def to_dict(self) -> dict[str, Any]:
        """Return the unit, the summaries and ``mean_of_medians`` as JSON-safe values."""
        return {
            "unit": self.unit,
            "interfaces": {name: summary.to_dict() for name, summary in self.interfaces.items()},
            "pooled": None if self.pooled is None else self.pooled.to_dict(),
            "mean_of_medians": plain_number(self.mean_of_medians),
        }


@dataclass(frozen=True)
class PairedComparison:
    """Outcome of comparing two runs section by section.

    Attributes:
        n: Number of pairs with a value on both sides.
        mean_a: Mean of the first run over those pairs; None when there are none.
        mean_b: Mean of the second run over those pairs; None when there are none.
        a_wins: Number of pairs in which the first run is strictly better.
        p_value: Two-sided Wilcoxon signed-rank p-value; None with fewer than
            six pairs or when no pair differs.
        difference_low: Lower end of the bootstrap confidence interval of the
            mean paired difference, first run minus second, whichever way
            the measure is better; None with fewer than six pairs.
        difference_high: Upper end of the same interval.
    """

    n: int
    mean_a: float | None
    mean_b: float | None
    a_wins: int
    p_value: float | None
    difference_low: float | None = None
    difference_high: float | None = None

    def to_dict(self) -> dict[str, float | int | None]:
        """Return the counts, the means and the p-value as JSON-safe values.

        The interval of the difference is not among them; ``interval_to_dict``
        returns it.
        """
        return {
            "n": int(self.n),
            "mean_a": plain_number(self.mean_a),
            "mean_b": plain_number(self.mean_b),
            "a_wins": int(self.a_wins),
            "p_value": plain_number(self.p_value),
        }

    def interval_to_dict(self) -> dict[str, float | None]:
        """Return ``difference_low`` and ``difference_high`` as JSON-safe values."""
        return {
            "difference_low": plain_number(self.difference_low),
            "difference_high": plain_number(self.difference_high),
        }


def dice_per_structure(
    predicted: LabelImage,
    reference: LabelImage,
    groups: StructureGroups,
    min_px: int = 300,
) -> dict[str, float | None]:
    """Dice overlap of each scored structure between two label images.

    Args:
        predicted: Registered label image.
        reference: Hand-drawn label image of the same shape.
        groups: Structure id groups of the atlas the labels come from.
        min_px: A structure covering fewer reference pixels than this is too
            small to score.

    Returns:
        Sixteen entries in a fixed order: the ten named groups, the five
        cortical layers, then ``BRAIN_OUTLINE`` (any label against any label).
        None marks a structure too small in the reference, and an outline with
        no labelled pixel on either side.
    """
    require_images(predicted=predicted, reference=reference)
    predicted_masks = LabelMasks(predicted)
    reference_masks = LabelMasks(reference)
    table: dict[str, float | None] = {}
    for name, ids in groups.dice_structures.items():
        in_predicted = predicted_masks.of(ids)
        in_reference = reference_masks.of(ids)
        if in_reference.sum() < min_px:
            table[name] = None
        else:
            table[name] = _dice(in_predicted, in_reference)
    table[BRAIN_OUTLINE] = _dice(predicted > 0, reference > 0)
    return table


def hausdorff95_per_structure(
    predicted: LabelImage,
    reference: LabelImage,
    groups: StructureGroups,
    min_px: int = 300,
) -> dict[str, float | None]:
    """95th-percentile Hausdorff distance of each scored structure between two label images.

    The boundary of a structure is every pixel of it that touches a pixel
    outside it, so the edge of the image is no boundary. The distance from
    each boundary pixel of one image to the nearest boundary pixel of the
    other is taken both ways; the 95th percentile of each direction is
    found, and the larger of the two is the distance of the structure.

    Args:
        predicted: Registered label image.
        reference: Hand-drawn label image of the same shape.
        groups: Structure id groups of the atlas the labels come from.
        min_px: A structure covering fewer pixels than this in either image
            is too small to score.

    Returns:
        Distances in pixels, with the entries of ``dice_per_structure`` in
        the same order. None marks a structure too small in either image,
        and one that fills an image and so has no boundary in it.
    """
    require_images(predicted=predicted, reference=reference)
    predicted_masks = LabelMasks(predicted)
    reference_masks = LabelMasks(reference)
    table: dict[str, float | None] = {}
    for name, ids in groups.dice_structures.items():
        table[name] = _hausdorff95(predicted_masks.of(ids), reference_masks.of(ids), min_px)
    table[BRAIN_OUTLINE] = _hausdorff95(predicted > 0, reference > 0, min_px)
    return table


def mean_dice(table: Mapping[str, float | None]) -> float | None:
    """Mean of the scored entries of a Dice table, or None when there are none."""
    return _mean_of_present(list(table.values()))


def mean_layer_dice(table: Mapping[str, float | None]) -> float | None:
    """Mean Dice of the scored cortical layers, or None when there are none."""
    return _mean_of_present([table[name] for name in LAYER_NAMES])


def layer_code_map(labels: LabelImage, groups: StructureGroups) -> NDArray[np.uint8]:
    """Reduce a label image to cortical layer codes.

    Args:
        labels: Label image.
        groups: Structure id groups of the atlas the labels come from.

    Returns:
        Image of codes: 1 to 5 for cortical layers 1, 2/3, 4, 5 and 6, 6 for
        any other labelled tissue, 0 for unlabelled pixels.
    """
    require_images(labels=labels)
    masks = LabelMasks(labels)
    codes = np.zeros(labels.shape, np.uint8)
    for code, ids in enumerate(groups.layers, start=1):
        codes[masks.of(ids)] = code
    codes[(labels > 0) & (codes == 0)] = _BELOW_CORTEX
    return codes


def layer_accuracy(
    predicted: LabelImage, reference: LabelImage, groups: StructureGroups
) -> float | None:
    """Share of the reference's cortical layer pixels given the same layer.

    Args:
        predicted: Registered label image.
        reference: Hand-drawn label image of the same shape.
        groups: Structure id groups of the atlas the labels come from.

    Returns:
        Fraction in [0, 1], or None when the reference has no cortical layer.
    """
    require_images(predicted=predicted, reference=reference)
    predicted_codes = layer_code_map(predicted, groups)
    reference_codes = layer_code_map(reference, groups)
    cortex = (reference_codes >= 1) & (reference_codes < _BELOW_CORTEX)
    if not cortex.any():
        return None
    return float((predicted_codes[cortex] == reference_codes[cortex]).mean())


def layer_boundary_distances(
    predicted: LabelImage,
    reference: LabelImage,
    groups: StructureGroups,
    um_per_px: float | None = None,
) -> LayerBoundaryDistances:
    """Measure how far each registered layer interface lies from the hand-drawn one.

    An interface is the set of pixels of two adjacent layers that touch each
    other, so it is two pixels thick. Distances run both ways: from every
    registered interface pixel to the nearest hand-drawn one and back, pooled.

    Args:
        predicted: Registered label image.
        reference: Hand-drawn label image of the same shape.
        groups: Structure id groups of the atlas the labels come from.
        um_per_px: Pixel size in micrometres. When given, distances are
            reported in micrometres and the share within 50 um is filled in.

    Returns:
        Distance summaries per interface and pooled over all of them.
    """
    require_images(predicted=predicted, reference=reference)
    predicted_codes = layer_code_map(predicted, groups)
    reference_codes = layer_code_map(reference, groups)
    scale = 1.0 if um_per_px is None else um_per_px
    in_micrometres = um_per_px is not None

    interfaces: dict[str, DistanceSummary] = {}
    measured: list[NDArray[np.float64]] = []
    for upper, name in enumerate(LAYER_INTERFACES, start=1):
        on_predicted = _interface(predicted_codes, upper, upper + 1)
        on_reference = _interface(reference_codes, upper, upper + 1)
        if on_predicted.sum() < 50 or on_reference.sum() < 50:
            continue
        distances = np.concatenate(
            [
                _exact_distance_to(on_reference)[on_predicted] * scale,
                _exact_distance_to(on_predicted)[on_reference] * scale,
            ]
        )
        interfaces[name] = _summarise(distances, in_micrometres)
        measured.append(distances)

    pooled = _summarise(np.concatenate(measured), in_micrometres) if measured else None
    return LayerBoundaryDistances(
        unit="um" if in_micrometres else "px",
        interfaces=interfaces,
        pooled=pooled,
    )


def boundary_amplitude(mask: BoolImage, sigma: float) -> float | None:
    """Mean distance between a region's outline and a smoothed copy of it.

    Smooths the region with a Gaussian, counts the pixels the smoothing flips
    and divides by the length of the smoothed outline. Staircase edges and
    ripples finer than ``sigma`` raise it; the overall shape does not.

    Args:
        mask: Boolean image of the region.
        sigma: Smoothing scale in pixels.

    Returns:
        Amplitude in pixels, or None when the region has fewer than 400 pixels
        or vanishes when smoothed.
    """
    require_images(mask=mask)
    return _boundary_amplitude(mask, sigma)


def jaggedness(labels: LabelImage, groups: StructureGroups, sigma: float = 3.0) -> float | None:
    """Fine staircase amplitude of the cortical layer boundaries.

    Averages ``boundary_amplitude`` over the five regions that run from the
    pia down to the bottom of each cortical layer in turn, so every layer
    interface is measured once as the lower edge of one region.

    Args:
        labels: Label image.
        groups: Structure id groups of the atlas the labels come from.
        sigma: Smoothing scale in pixels.

    Returns:
        Amplitude in pixels, or None when no region is large enough.
    """
    require_images(labels=labels)
    masks = LabelMasks(labels)
    amplitudes = [
        _boundary_amplitude(region, sigma) for region in _cortex_down_to_each_layer(masks, groups)
    ]
    return _mean_of_present(amplitudes)


def waviness(labels: LabelImage, groups: StructureGroups, window: int = 61) -> float | None:
    """Spread of each layer interface's cortical depth over a short stretch.

    For the four interfaces between cortical layers, takes the relative depth
    (0 at the pia, 1 at the white matter) of the interface pixels inside a
    ``window`` px box, and averages its standard deviation along the
    interface. A boundary that keeps to one depth scores 0.

    Args:
        labels: Label image.
        groups: Structure id groups of the atlas the labels come from.
        window: Side of the box in pixels.

    Returns:
        Mean spread across the measurable interfaces, scaled to pixels by the
        median cortical thickness. An interface is left out when it has fewer
        than 100 pixels or when no box holds more than half a window's length
        of it. None when the section has too little cortex, no labelled pia
        or white matter border, or no measurable interface.
    """
    require_images(labels=labels)
    masks = LabelMasks(labels)
    borders = cortical_borders(masks, groups, min_cortex_px=2000)
    if borders is None:
        return None
    cortex, pia, white_matter = borders
    from_pia = distance_to(pia)
    from_white_matter = distance_to(white_matter)
    depth = from_pia / (from_pia + from_white_matter + 1e-6)
    thickness = float(np.median((from_pia + from_white_matter)[cortex]))

    def box_sum(image: NDArray[np.float32]) -> NDArray[np.float32]:
        summed = cv2.boxFilter(image, -1, (window, window), normalize=False)
        return np.asarray(summed, dtype=np.float32)

    spreads: list[float] = []
    for above in _cortex_down_to_each_layer(masks, groups)[:-1]:
        interface = (above & dilate(cortex & ~above)).astype(np.float32)
        if interface.sum() < 100:
            continue
        count = box_sum(interface)
        depth_sum = box_sum(interface * depth)
        depth_square_sum = box_sum(interface * depth * depth)
        # A box holding less than half a window's length of interface gives a spread
        # of a fragment, not of the boundary.
        dense = (interface > 0) & (count > window * 0.5)
        if not dense.any():
            continue
        mean_depth = depth_sum[dense] / count[dense]
        variance = np.clip(depth_square_sum[dense] / count[dense] - mean_depth**2, 0, None)
        spreads.append(float(np.sqrt(variance).mean()) * thickness)
    if not spreads:
        return None
    return float(np.mean(spreads))


def compare_paired(
    a: Sequence[float | None] | NDArray[np.floating],
    b: Sequence[float | None] | NDArray[np.floating],
    higher_is_better: bool = True,
) -> PairedComparison:
    """Compare two runs of the same sections on one measure.

    Beside the signed-rank test, the mean paired difference gets a percentile
    bootstrap interval: the pairs are drawn again with replacement
    ``BOOTSTRAP_RESAMPLES`` times, and the interval holds the middle
    ``BOOTSTRAP_CONFIDENCE`` of the means of the differences drawn. The draws
    start from ``BOOTSTRAP_SEED``, so the same pairs always give the same
    interval.

    Args:
        a: The measure for each section in the first run. None and NaN mark a
            section the measure could not be computed for.
        b: The same sections, in the same order, in the second run.
        higher_is_better: Whether a larger value of the measure is the better
            one.

    Returns:
        The comparison over the pairs that have a value on both sides. With
        fewer than ``MIN_PAIRS_FOR_STATISTICS`` of them it has neither a
        p-value nor an interval.

    Raises:
        ValueError: If the two sequences differ in length.
    """
    if len(a) != len(b):
        raise ValueError(f"paired sequences differ in length: {len(a)} and {len(b)}")
    first = _as_floats(a)
    second = _as_floats(b)
    paired = ~(np.isnan(first) | np.isnan(second))
    first, second = first[paired], second[paired]
    n = int(paired.sum())
    if n == 0:
        return PairedComparison(n=0, mean_a=None, mean_b=None, a_wins=0, p_value=None)

    difference = first - second if higher_is_better else second - first
    p_value: float | None = None
    interval: tuple[float | None, float | None] = (None, None)
    if n >= MIN_PAIRS_FOR_STATISTICS:
        interval = _bootstrap_interval_of_the_mean(first - second)
        if np.any(first != second):
            statistic_and_p = np.asarray(stats.wilcoxon(first, second), dtype=np.float64)
            p_value = plain_number(statistic_and_p[1])
    return PairedComparison(
        n=n,
        mean_a=float(first.mean()),
        mean_b=float(second.mean()),
        a_wins=int((difference > 0).sum()),
        p_value=p_value,
        difference_low=interval[0],
        difference_high=interval[1],
    )


def _bootstrap_interval_of_the_mean(values: NDArray[np.float64]) -> tuple[float, float]:
    """Percentile bootstrap interval of the mean of a sample, repeatable from a fixed seed."""
    draws = np.random.default_rng(BOOTSTRAP_SEED).integers(
        0, values.size, size=(BOOTSTRAP_RESAMPLES, values.size)
    )
    means = values[draws].mean(axis=1)
    tail = 50 * (1 - BOOTSTRAP_CONFIDENCE)
    low, high = np.percentile(means, [tail, 100 - tail])
    return float(low), float(high)


def _boundary_amplitude(mask: BoolImage, sigma: float) -> float | None:
    if mask.sum() < 400:
        return None
    smoothed = cv2.GaussianBlur(mask.astype(np.float32), (0, 0), sigma) > 0.5
    contours, _ = cv2.findContours(smoothed.astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    outline_length = sum(len(contour) for contour in contours)
    if outline_length == 0:
        return None
    return float((smoothed ^ mask).sum() / outline_length)


def _dice(first: BoolImage, second: BoolImage) -> float | None:
    total = first.sum() + second.sum()
    if total == 0:
        return None
    return float(2 * (first & second).sum() / total)


def _hausdorff95(first: BoolImage, second: BoolImage, min_px: int) -> float | None:
    if first.sum() < min_px or second.sum() < min_px:
        return None
    on_first = first & dilate(~first)
    on_second = second & dilate(~second)
    if not on_first.any() or not on_second.any():
        return None
    return float(
        max(
            np.percentile(_exact_distance_to(on_second)[on_first], 95),
            np.percentile(_exact_distance_to(on_first)[on_second], 95),
        )
    )


def _mean_of_present(values: Sequence[float | None]) -> float | None:
    numbers = _as_floats(values)
    if np.isnan(numbers).all():
        return None
    return float(np.nanmean(numbers))


def _as_floats(values: Sequence[float | None] | NDArray[np.floating]) -> NDArray[np.float64]:
    return np.array([np.nan if value is None else value for value in values], dtype=np.float64)


def _interface(codes: NDArray[np.uint8], upper: int, lower: int) -> BoolImage:
    """Pixels of two layers that touch the other layer."""
    in_upper = codes == upper
    in_lower = codes == lower
    return (dilate(in_upper) & in_lower) | (dilate(in_lower) & in_upper)


def _exact_distance_to(mask: BoolImage) -> NDArray[np.float64]:
    """Exact Euclidean distance from every pixel to the nearest pixel of the mask."""
    return np.asarray(ndimage.distance_transform_edt(~mask), dtype=np.float64)


def _summarise(distances: NDArray[np.float64], in_micrometres: bool) -> DistanceSummary:
    return DistanceSummary(
        median=float(np.median(distances)),
        mean=float(distances.mean()),
        p95=float(np.percentile(distances, 95)),
        within_50um=float((distances <= 50).mean()) if in_micrometres else None,
    )


def _cortex_down_to_each_layer(masks: LabelMasks, groups: StructureGroups) -> list[BoolImage]:
    """Masks of the cortex from the pia down to the bottom of each layer in turn."""
    regions: list[BoolImage] = []
    for depth in range(1, len(groups.layers) + 1):
        regions.append(masks.of_any(groups.layers[:depth]))
    return regions
