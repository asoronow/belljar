"""Scoring of registered sections: label-free measures and measures against hand-drawn labels.

The names below score one section from its arrays. The scores of a whole align
run are in :mod:`belljar.evaluation.align_run` and the counts against hand
counts in :mod:`belljar.evaluation.counts`. The first reads the files of the
pipeline, and the pipeline imports this package, so neither is imported here.
"""

from belljar.evaluation.measures import (
    Layer4Offset,
    SectionMeasures,
    boundary_step,
    coverage,
    edge_alignment,
    granule_score,
    layer4_band,
    layer4_offset,
    outline_dice,
    pooled_layer_contrast,
    section_measures,
    tissue_reference_mask,
    variance_explained,
)
from belljar.evaluation.metrics import (
    BRAIN_OUTLINE,
    LAYER_INTERFACES,
    DistanceSummary,
    LayerBoundaryDistances,
    PairedComparison,
    boundary_amplitude,
    compare_paired,
    dice_per_structure,
    hausdorff95_per_structure,
    jaggedness,
    layer_accuracy,
    layer_boundary_distances,
    layer_code_map,
    mean_dice,
    mean_layer_dice,
    waviness,
)
from belljar.evaluation.structures import LAYER_NAMES, StructureGroups

__all__ = [
    "BRAIN_OUTLINE",
    "LAYER_INTERFACES",
    "LAYER_NAMES",
    "DistanceSummary",
    "Layer4Offset",
    "LayerBoundaryDistances",
    "PairedComparison",
    "SectionMeasures",
    "StructureGroups",
    "boundary_amplitude",
    "boundary_step",
    "compare_paired",
    "coverage",
    "dice_per_structure",
    "edge_alignment",
    "granule_score",
    "hausdorff95_per_structure",
    "jaggedness",
    "layer4_band",
    "layer4_offset",
    "layer_accuracy",
    "layer_boundary_distances",
    "layer_code_map",
    "mean_dice",
    "mean_layer_dice",
    "outline_dice",
    "pooled_layer_contrast",
    "section_measures",
    "tissue_reference_mask",
    "variance_explained",
    "waviness",
]
