"""Every public measure and metric rejects malformed images before doing any work."""

from __future__ import annotations

from collections.abc import Callable

import cv2
import numpy as np
import pytest

from belljar.evaluation import measures, metrics
from belljar.evaluation.structures import StructureGroups
from tests import evaluation_synthetic as syn

SHAPE = (40, 30)


@pytest.fixture(scope="module")
def groups() -> StructureGroups:
    return StructureGroups.from_structure_map(syn.synthetic_structure_map())


def _tissue(shape: tuple[int, ...] = SHAPE) -> np.ndarray:
    return np.zeros(shape, dtype=np.uint8)


def _labels(shape: tuple[int, ...] = SHAPE) -> np.ndarray:
    return np.zeros(shape, dtype=np.uint32)


def _mask(shape: tuple[int, ...] = SHAPE) -> np.ndarray:
    return np.zeros(shape, dtype=bool)


Call = Callable[..., object]

# name -> (function taking the images in order, names of its image arguments)
WITH_TISSUE: dict[str, tuple[Call, tuple[str, ...]]] = {
    "boundary_step": (measures.boundary_step, ("tissue", "labels", "tissue_mask")),
    "layer4_band": (measures.layer4_band, ("tissue", "labels", "tissue_mask")),
    "layer4_offset": (measures.layer4_offset, ("tissue", "labels", "tissue_mask")),
    "granule_score": (measures.granule_score, ("tissue", "labels", "tissue_mask")),
    "pooled_layer_contrast": (
        measures.pooled_layer_contrast,
        ("tissue", "labels", "tissue_mask"),
    ),
    "section_measures": (measures.section_measures, ("tissue", "labels", "tissue_mask")),
}
WITHOUT_GROUPS: dict[str, tuple[Call, tuple[str, ...]]] = {
    "outline_dice": (measures.outline_dice, ("labels", "tissue_mask")),
    "coverage": (measures.coverage, ("labels", "tissue_mask")),
    "variance_explained": (measures.variance_explained, ("tissue", "labels", "tissue_mask")),
    "edge_alignment": (measures.edge_alignment, ("tissue", "labels", "tissue_mask")),
}
LABEL_PAIRS: dict[str, Call] = {
    "dice_per_structure": metrics.dice_per_structure,
    "hausdorff95_per_structure": metrics.hausdorff95_per_structure,
    "layer_accuracy": metrics.layer_accuracy,
    "layer_boundary_distances": metrics.layer_boundary_distances,
}
SINGLE_LABELS: dict[str, Call] = {
    "layer_code_map": metrics.layer_code_map,
    "jaggedness": metrics.jaggedness,
    "waviness": metrics.waviness,
}


def _images(names: tuple[str, ...], **override: np.ndarray) -> list[np.ndarray]:
    makers = {"tissue": _tissue, "labels": _labels, "tissue_mask": _mask}
    return [override.get(name, makers[name]()) for name in names]


class TestShapes:
    @pytest.mark.parametrize("name", [*WITH_TISSUE, *WITHOUT_GROUPS])
    def test_measures_reject_a_mask_of_another_shape(
        self, name: str, groups: StructureGroups
    ) -> None:
        function, image_names = {**WITH_TISSUE, **WITHOUT_GROUPS}[name]
        images = _images(image_names, tissue_mask=_mask((40, 31)))
        extra = (groups,) if name in WITH_TISSUE else ()
        with pytest.raises(ValueError, match=r"tissue_mask has shape \(40, 31\) but .* \(40, 30\)"):
            function(*images, *extra)

    @pytest.mark.parametrize("name", [*WITH_TISSUE, *WITHOUT_GROUPS])
    def test_measures_reject_labels_that_are_not_2d(
        self, name: str, groups: StructureGroups
    ) -> None:
        function, image_names = {**WITH_TISSUE, **WITHOUT_GROUPS}[name]
        images = _images(image_names, labels=_labels((40, 30, 3)))
        extra = (groups,) if name in WITH_TISSUE else ()
        with pytest.raises(
            ValueError, match=r"labels must be a 2-D image, got shape \(40, 30, 3\)"
        ):
            function(*images, *extra)

    @pytest.mark.parametrize("name", list(LABEL_PAIRS))
    def test_metrics_reject_label_images_of_different_shapes(
        self, name: str, groups: StructureGroups
    ) -> None:
        with pytest.raises(ValueError, match="reference has shape .* but predicted has shape"):
            LABEL_PAIRS[name](_labels(), _labels((41, 30)), groups)

    @pytest.mark.parametrize("name", list(LABEL_PAIRS))
    def test_metrics_reject_a_predicted_image_that_is_not_2d(
        self, name: str, groups: StructureGroups
    ) -> None:
        with pytest.raises(ValueError, match="predicted must be a 2-D image"):
            LABEL_PAIRS[name](_labels((40,)), _labels(), groups)

    @pytest.mark.parametrize("name", list(SINGLE_LABELS))
    def test_single_image_metrics_reject_volumes(self, name: str, groups: StructureGroups) -> None:
        with pytest.raises(ValueError, match="labels must be a 2-D image"):
            SINGLE_LABELS[name](_labels((4, 40, 30)), groups)

    def test_boundary_amplitude_rejects_volumes(self) -> None:
        with pytest.raises(ValueError, match="mask must be a 2-D image"):
            metrics.boundary_amplitude(_mask((4, 40, 30)), sigma=3.0)

    def test_tissue_reference_mask_rejects_colour_images(self) -> None:
        with pytest.raises(ValueError, match="tissue must be a 2-D image"):
            measures.tissue_reference_mask(_tissue((40, 30, 3)))

    def test_layer4_offset_rejects_a_region_of_another_shape(self, groups: StructureGroups) -> None:
        with pytest.raises(ValueError, match="region has shape"):
            measures.layer4_offset(_tissue(), _labels(), _mask(), groups, region=_mask((5, 5)))

    def test_lists_are_rejected(self, groups: StructureGroups) -> None:
        with pytest.raises(ValueError, match="labels must be a numpy array, got list"):
            measures.outline_dice([[0, 1], [1, 0]], _mask((2, 2)))


class TestTissueDtype:
    @pytest.mark.parametrize("name", [*WITH_TISSUE, "variance_explained", "edge_alignment"])
    @pytest.mark.parametrize("dtype", [np.float32, np.uint16])
    def test_measures_reject_tissue_that_is_not_uint8(
        self, name: str, dtype: type, groups: StructureGroups
    ) -> None:
        function, image_names = {**WITH_TISSUE, **WITHOUT_GROUPS}[name]
        images = _images(image_names, tissue=np.zeros(SHAPE, dtype=dtype))
        extra = (groups,) if name in WITH_TISSUE else ()
        with pytest.raises(ValueError, match="tissue must be a uint8 image"):
            function(*images, *extra)


class TestSectionMeasuresFailsFirst:
    @pytest.fixture(autouse=True)
    def _no_heavy_work(self, monkeypatch: pytest.MonkeyPatch) -> None:
        def heavy(*_args: object, **_kwargs: object) -> None:
            raise AssertionError("heavy work started before the inputs were checked")

        for module, attribute in (
            (np, "isin"),
            (np, "unique"),
            (cv2, "GaussianBlur"),
            (cv2, "remap"),
            (cv2, "distanceTransform"),
        ):
            monkeypatch.setattr(module, attribute, heavy)

    def test_shape_mismatch(self, groups: StructureGroups) -> None:
        labels = syn.cortex_labels()
        tissue = syn.cortex_tissue()
        mask = syn.cortex_tissue_mask()[:-1]
        with pytest.raises(ValueError, match="tissue_mask has shape"):
            measures.section_measures(tissue, labels, mask, groups)

    def test_wrong_tissue_dtype(self, groups: StructureGroups) -> None:
        tissue = syn.cortex_tissue().astype(np.float32)
        with pytest.raises(ValueError, match="uint8"):
            measures.section_measures(tissue, syn.cortex_labels(), syn.cortex_tissue_mask(), groups)
