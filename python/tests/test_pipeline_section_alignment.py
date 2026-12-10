"""One section through the align step, on the synthetic slide and without a run around it."""

from __future__ import annotations

import io
import json
import os
from dataclasses import replace
from typing import TYPE_CHECKING, Any

import cv2
import numpy as np
import pytest
import tifffile
import torch

import belljar
from belljar.atlas.section_slice import slice_for_alignment
from belljar.atlas.structures import colorize_annotation
from belljar.evaluation.measures import (
    LAYER4_SHIFTS_PERCENT,
    SectionMeasures,
    section_measures,
    tissue_reference_mask,
)
from belljar.evaluation.structures import StructureGroups
from belljar.imaging.polarity import Polarity, decide, to_bright_tissue
from belljar.io.label_files import (
    LABEL_SCHEMA_WITH_SIDES,
    LEFT_SIDE,
    RIGHT_SIDE,
    LabelDescription,
    read_label_description,
    read_labels,
    read_sides,
)
from belljar.pipeline import section_alignment
from belljar.pipeline.section_alignment import (
    MIN_OUTLINE_DICE,
    REPORT_SCHEMA,
    AlignedSection,
    ClassicalRegistrar,
    ConvertedPosition,
    DenseRegistrar,
    Method,
    PreparedTissue,
    Registered,
    SectionAligner,
    SectionFiles,
    check_warning,
    checked_section_name,
    position_wants_checking,
    prepare_tissue,
    section_summary,
)
from belljar.registration.atlas_cut import Candidate
from belljar.registration.classical import register_to_atlas
from belljar.registration.refine import label_refiner, sample_image
from belljar.registration.section import align_section
from belljar.registration.section_mask import SectionNotFoundError
from belljar.types import PositionAtlas, RegistrationMetrics, SliceAlignment
from tests import alignment_synthetic as world
from tests import registration_synthetic as synthetic

if TYPE_CHECKING:
    from pathlib import Path

    from numpy.typing import NDArray

    from belljar.atlas.section_slice import AtlasSlice
    from belljar.config import BelljarConfig
    from tests.atlas_source import ArrayAtlas

REPORT_KEYS = [
    "schema",
    "section",
    "belljar_version",
    "seconds",
    "method",
    "slice",
    "polarity",
    "alignment",
    "classical",
    "measures",
    "measures_mask",
    "check_folding",
    "check_position",
    "atlas",
    "weights",
    "torch_threads",
]
OFFSET_LIMITS = (min(LAYER4_SHIFTS_PERCENT), max(LAYER4_SHIFTS_PERCENT))


def _alignment(name: str = "s0", **changes: Any) -> SliceAlignment:
    return SliceAlignment(**{"section_name": name, **world.SLICE, **changes})


def _measures(**changes: Any) -> SectionMeasures:
    values: dict[str, Any] = {
        "outline": 0.97,
        "coverage": 0.98,
        "step": 1.0,
        "l4_band": 0.4,
        "l4_offset": -3.0,
        "granule": 3.5,
        "l23_l1": 1.0,
        "variance_explained": 0.4,
        "edge_alignment": 1.2,
        **changes,
    }
    return SectionMeasures(**values)


def _assert_strict_json(report: dict[str, Any]) -> None:
    """Every value is one strict JSON holds as it is, so the file reads back as the report."""

    def plain(value: Any) -> None:
        if isinstance(value, dict):
            for key, item in value.items():
                assert type(key) is str
                plain(item)
        elif isinstance(value, list):
            for item in value:
                plain(item)
        else:
            assert value is None or type(value) in (str, bool, int, float), type(value)

    plain(report)
    assert json.loads(json.dumps(report, allow_nan=False)) == report


class RecordingRegistrar:
    """Labels every section with the labels it is scripted to, and notes the slices it is handed."""

    method = Method.DENSE
    fallback_reason = None
    weights = ()

    def __init__(self, labels: NDArray[np.uint32]) -> None:
        self.labels = labels
        self.slices: list[AtlasSlice] = []

    def register(self, tissue: NDArray[np.uint8], atlas_slice: AtlasSlice) -> Registered:
        self.slices.append(atlas_slice)
        return Registered(
            labels=self.labels,
            atlas_on_section=np.zeros(tissue.shape, np.uint8),
            sides=np.full(tissue.shape, LEFT_SIDE, np.uint8),
        )


@pytest.fixture(scope="module")
def atlas() -> ArrayAtlas:
    return world.atlas()


@pytest.fixture(scope="module")
def groups(atlas: ArrayAtlas) -> StructureGroups:
    return StructureGroups.from_structure_map(atlas.structure_map)


@pytest.fixture(scope="module")
def config(tmp_path_factory: pytest.TempPathFactory) -> BelljarConfig:
    return world.config(tmp_path_factory.mktemp("home"))


@pytest.fixture(scope="module")
def slides(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    """The synthetic slide as image files: intact, torn, and intact as a brightfield image."""
    folder = tmp_path_factory.mktemp("slides")
    intact = synthetic.synthetic_slide(torn=False).tissue
    images = {
        "intact": intact,
        "torn": synthetic.synthetic_slide(torn=True).tissue,
        "brightfield": 255 - intact,
    }
    for name, image in images.items():
        assert cv2.imwrite(str(folder / f"{name}.png"), image)
    return {name: folder / f"{name}.png" for name in images}


@pytest.fixture(scope="module")
def registrar(groups: StructureGroups, config: BelljarConfig) -> DenseRegistrar:
    slide = synthetic.synthetic_slide(torn=False)
    return DenseRegistrar(
        synthetic.ScriptedPredictor([slide.section]),
        synthetic.derivative_features,
        groups,
        config,
    )


@pytest.fixture(scope="module")
def aligner(
    atlas: ArrayAtlas, groups: StructureGroups, registrar: DenseRegistrar, config: BelljarConfig
) -> SectionAligner:
    return SectionAligner(atlas, groups, registrar, config)


@pytest.fixture(scope="module")
def intact(aligner: SectionAligner, slides: dict[str, Path]) -> AlignedSection:
    return aligner.align(prepare_tissue(slides["intact"]), _alignment("intact"))


@pytest.fixture(scope="module")
def torn(aligner: SectionAligner, slides: dict[str, Path]) -> AlignedSection:
    return aligner.align(prepare_tissue(slides["torn"]), _alignment("torn"))


@pytest.fixture(scope="module")
def classical_registrar(atlas: ArrayAtlas, config: BelljarConfig) -> ClassicalRegistrar:
    return ClassicalRegistrar(atlas.structure_map, config.registration, "no weights at hand")


@pytest.fixture(scope="module")
def classical(
    atlas: ArrayAtlas,
    groups: StructureGroups,
    classical_registrar: ClassicalRegistrar,
    config: BelljarConfig,
    slides: dict[str, Path],
) -> AlignedSection:
    aligner = SectionAligner(atlas, groups, classical_registrar, config)
    return aligner.align(prepare_tissue(slides["intact"]), _alignment("intact"))


class TestPrepareTissue:
    def test_fluorescence_image_is_taken_as_it_is(self, slides: dict[str, Path]) -> None:
        prepared = prepare_tissue(slides["intact"])

        np.testing.assert_array_equal(prepared.image, synthetic.synthetic_slide(torn=False).tissue)
        assert prepared.image.dtype == np.uint8
        assert prepared.as_stored is prepared.image
        assert prepared.polarity.polarity is Polarity.FLUORESCENCE
        assert prepared.polarity.source == "pixels"

    def test_brightfield_image_is_inverted_so_that_its_tissue_is_bright(
        self, slides: dict[str, Path]
    ) -> None:
        prepared = prepare_tissue(slides["brightfield"])

        assert prepared.polarity.polarity is Polarity.BRIGHTFIELD
        assert prepared.polarity.source == "pixels"
        # The slide of the synthetic image is black, so inverting its inverse gives it back.
        tissue = synthetic.synthetic_slide(torn=False).tissue
        np.testing.assert_array_equal(prepared.image, tissue)
        np.testing.assert_array_equal(prepared.as_stored, 255 - tissue)

    def test_polarity_set_by_the_user_overrides_what_the_image_shows(
        self, slides: dict[str, Path]
    ) -> None:
        stored = cv2.imread(str(slides["intact"]), cv2.IMREAD_UNCHANGED)

        prepared = prepare_tissue(slides["intact"], "brightfield")

        assert prepared.polarity.polarity is Polarity.BRIGHTFIELD
        assert prepared.polarity.source == "user"
        assert prepared.polarity.pixels is Polarity.FLUORESCENCE
        np.testing.assert_array_equal(prepared.image, to_bright_tissue(stored, "brightfield"))
        np.testing.assert_array_equal(prepared.as_stored, stored)
        assert prepared.polarity == decide(slides["intact"], stored, user="brightfield")

    def test_deeper_image_is_reduced_to_8_bits(self, tmp_path: Path) -> None:
        tissue = synthetic.synthetic_slide(torn=False).tissue
        tifffile.imwrite(tmp_path / "deep.tif", tissue.astype(np.uint16) * 200)

        prepared = prepare_tissue(tmp_path / "deep.tif")

        assert prepared.image.dtype == np.uint8 and prepared.image.shape == tissue.shape
        assert prepared.as_stored.dtype == np.uint8
        assert prepared.image.max() == 255 and prepared.image.min() == 0
        assert np.corrcoef(prepared.image.ravel(), tissue.ravel())[0, 1] > 0.99

    def test_colour_image_is_reduced_to_grey(self, tmp_path: Path) -> None:
        tissue = synthetic.synthetic_slide(torn=False).tissue
        assert cv2.imwrite(str(tmp_path / "colour.png"), cv2.cvtColor(tissue, cv2.COLOR_GRAY2BGR))

        np.testing.assert_array_equal(prepare_tissue(tmp_path / "colour.png").image, tissue)

    def test_unknown_polarity_is_refused(self, slides: dict[str, Path]) -> None:
        with pytest.raises(ValueError, match="unknown polarity 'darkfield'"):
            prepare_tissue(slides["intact"], "darkfield")

    def test_missing_image_is_named(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError, match="absent.png"):
            prepare_tissue(tmp_path / "absent.png")


class TestDenseRegistrar:
    def test_labels_are_those_of_the_alignment_with_the_refinement_of_the_settings(
        self,
        atlas: ArrayAtlas,
        groups: StructureGroups,
        config: BelljarConfig,
        intact: AlignedSection,
    ) -> None:
        slide = synthetic.synthetic_slide(torn=False)
        atlas_slice = slice_for_alignment(atlas, _alignment())

        expected = align_section(
            slide.tissue,
            atlas_slice.reference,
            atlas_slice.labels,
            atlas_pixel_um=atlas_slice.pixel_um,
            predictor=synthetic.ScriptedPredictor([slide.section]),
            extractor=synthetic.derivative_features,
            ventricle_ids=groups.ventricles,
            settings=config.dense_registration,
            cut_settings=config.atlas_cut,
            refine=label_refiner(synthetic.derivative_features, groups, config.refinement),
        )

        registered = intact.registered
        assert registered.dense is not None and registered.classical is None
        np.testing.assert_array_equal(registered.labels, expected.labels)
        np.testing.assert_array_equal(registered.dense.positions, expected.positions)
        assert registered.dense.report == expected.report
        assert registered.dense.report.refined is True
        assert registered.labels.dtype == np.uint32
        assert (registered.labels == synthetic.STRIATUM).sum() > 1000

    def test_alignment_is_told_the_size_of_a_pixel_of_the_atlas_slice(
        self,
        atlas: ArrayAtlas,
        registrar: DenseRegistrar,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        told: list[float] = []

        def recording(*arguments: Any, atlas_pixel_um: float, **keywords: Any) -> Any:
            told.append(atlas_pixel_um)
            return align_section(*arguments, atlas_pixel_um=atlas_pixel_um, **keywords)

        monkeypatch.setattr(section_alignment, "align_section", recording)
        slide = synthetic.synthetic_slide(torn=False)
        atlas_slice = replace(slice_for_alignment(atlas, _alignment()), pixel_um=20.0)

        registrar.register(slide.tissue, atlas_slice)

        assert told == [20.0]

    def test_atlas_is_laid_on_the_section_through_the_final_map(
        self, atlas: ArrayAtlas, intact: AlignedSection
    ) -> None:
        dense = intact.registered.dense
        assert dense is not None
        atlas_slice = slice_for_alignment(atlas, _alignment())

        on_section = intact.registered.atlas_on_section

        np.testing.assert_array_equal(
            on_section, sample_image(atlas_slice.reference, dense.positions)
        )
        assert on_section.dtype == np.uint8 and on_section.shape == intact.tissue.image.shape
        # It shows the section: the tissue correlates with it far better than with the slice
        # laid on the image without the map.
        tissue, inside = intact.tissue.image, dense.masks.tissue
        unmapped = np.zeros_like(tissue)
        height, width = atlas_slice.reference.shape
        unmapped[:height, :width] = atlas_slice.reference
        assert np.corrcoef(tissue[inside], on_section[inside])[0, 1] > 0.9
        assert np.corrcoef(tissue[inside], unmapped[inside])[0, 1] < 0.5

    def test_atlas_of_a_cut_section_is_the_cut_one_the_labels_were_looked_up_in(
        self, torn: AlignedSection
    ) -> None:
        dense = torn.registered.dense
        assert dense is not None and dense.cut is not None
        assert dense.report.candidate is not Candidate.FIRST

        np.testing.assert_array_equal(
            torn.registered.atlas_on_section,
            sample_image(dense.registration.atlas, dense.positions),
        )
        assert not dense.registration.atlas[dense.cut].any()

    def test_measures_are_taken_inside_the_tissue_thresholded_from_the_image(
        self, groups: StructureGroups, intact: AlignedSection, torn: AlignedSection
    ) -> None:
        for aligned in (intact, torn):
            dense = aligned.registered.dense
            assert dense is not None
            image, labels = aligned.tissue.image, aligned.registered.labels

            thresholded = tissue_reference_mask(image)
            assert aligned.measures == section_measures(image, labels, thresholded, groups)
            # The tissue the registration found is another mask, and gives other measures.
            assert (thresholded != dense.masks.tissue).any()
            assert aligned.measures != section_measures(image, labels, dense.masks.tissue, groups)

    def test_refinement_switched_off_leaves_the_registration_unrefined(
        self, groups: StructureGroups, config: BelljarConfig, atlas: ArrayAtlas
    ) -> None:
        slide = synthetic.synthetic_slide(torn=False)
        unrefined = config.model_copy(
            update={"refinement": config.refinement.model_copy(update={"enabled": False})}
        )
        registrar = DenseRegistrar(
            synthetic.ScriptedPredictor([slide.section]),
            synthetic.derivative_features,
            groups,
            unrefined,
        )

        registered = registrar.register(slide.tissue, slice_for_alignment(atlas, _alignment()))

        assert registered.dense is not None
        assert registered.dense.report.refined is False

    def test_registrar_says_what_it_runs_on(
        self, groups: StructureGroups, config: BelljarConfig
    ) -> None:
        files = world.stand_in_weights()

        registrar = DenseRegistrar(
            synthetic.ScriptedPredictor([np.ones((4, 4), bool)]),
            synthetic.derivative_features,
            groups,
            config,
            files,
        )

        assert registrar.method is Method.DENSE
        assert registrar.fallback_reason is None
        assert registrar.weights == files


class TestClassicalRegistrar:
    def test_labels_and_atlas_are_those_of_the_classical_registration(
        self,
        atlas: ArrayAtlas,
        config: BelljarConfig,
        classical_registrar: ClassicalRegistrar,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        tissue = synthetic.synthetic_slide(torn=False).tissue
        atlas_slice = slice_for_alignment(atlas, _alignment())
        calls: list[tuple[tuple[Any, ...], tuple[Any, ...]]] = []

        def recording(*arguments: Any) -> tuple[Any, ...]:
            calls.append((arguments, register_to_atlas(*arguments)))
            return calls[-1][1]

        monkeypatch.setattr(section_alignment, "register_to_atlas", recording)

        registered = classical_registrar.register(tissue, atlas_slice)

        ((arguments, (labels, on_section, _, metrics, sides)),) = calls
        assert arguments[0] is tissue
        assert arguments[5] is atlas_slice.sides
        np.testing.assert_array_equal(registered.sides, sides)
        assert registered.sides.shape == tissue.shape and set(np.unique(sides)) <= {0, 1, 2}
        assert arguments[1] is atlas_slice.reference and arguments[2] is atlas_slice.labels
        assert arguments[3] is atlas.structure_map and arguments[4] is config.registration
        np.testing.assert_array_equal(registered.labels, labels)
        np.testing.assert_array_equal(registered.atlas_on_section, on_section)
        assert registered.labels.dtype == np.uint32
        assert registered.labels.shape == tissue.shape
        assert registered.atlas_on_section.dtype == np.uint8
        assert registered.classical is metrics
        assert registered.dense is None

    def test_measures_are_taken_inside_the_tissue_thresholded_from_the_image(
        self, groups: StructureGroups, classical: AlignedSection
    ) -> None:
        tissue = synthetic.synthetic_slide(torn=False).tissue

        assert classical.measures == section_measures(
            tissue, classical.registered.labels, tissue_reference_mask(tissue), groups
        )

    def test_registrar_says_why_it_runs(self, classical_registrar: ClassicalRegistrar) -> None:
        assert classical_registrar.method is Method.CLASSICAL
        assert classical_registrar.fallback_reason == "no weights at hand"
        assert classical_registrar.weights == ()

    def test_folding_is_not_judged(self, classical: AlignedSection) -> None:
        assert classical.check_folding is None


class TestAlign:
    @pytest.fixture
    def scripted(
        self, atlas: ArrayAtlas, groups: StructureGroups, config: BelljarConfig
    ) -> tuple[SectionAligner, RecordingRegistrar, PreparedTissue]:
        slide = synthetic.synthetic_slide(torn=False)
        labels = np.where(slide.section, synthetic.CORTEX, 0).astype(np.uint32)
        registrar = RecordingRegistrar(labels)
        cerebrum = config.model_copy(
            update={
                "atlas": config.atlas.model_copy(
                    update={"cerebrum_parent_ids": [str(synthetic.CORTEX)]}
                )
            }
        )
        tissue = PreparedTissue(slide.tissue, slide.tissue, decide("slide.png", slide.tissue))
        return SectionAligner(atlas, groups, registrar, cerebrum), registrar, tissue

    @staticmethod
    def _stated_in(
        positions_atlas: PositionAtlas,
        atlas: ArrayAtlas,
        groups: StructureGroups,
        config: BelljarConfig,
    ) -> tuple[SectionAligner, RecordingRegistrar]:
        slide = synthetic.synthetic_slide(torn=False)
        labels = np.where(slide.section, synthetic.CORTEX, 0).astype(np.uint32)
        registrar = RecordingRegistrar(labels)
        cerebrum = config.model_copy(
            update={
                "atlas": config.atlas.model_copy(
                    update={"cerebrum_parent_ids": [str(synthetic.CORTEX)]}
                )
            }
        )
        return SectionAligner(atlas, groups, registrar, cerebrum, positions_atlas), registrar

    @pytest.mark.parametrize(
        ("stated", "shape", "ids"),
        [
            ({}, (160, 140), None),
            ({"hemisphere": "W"}, (160, 280), None),
            ({"region": "C"}, (160, 140), {0, synthetic.CORTEX}),
            ({"region": "NC"}, (160, 140), None),
            ({"tilt_model": "linear"}, (160, 140), None),
            ({"tilt_model": "linear", "x_angle": 1.0, "y_angle": -0.5}, (160, 140), None),
            ({"x_angle": 1.0, "y_angle": -0.5, "z_angle": 2.0}, (160, 140), None),
        ],
        ids=[
            "left hemisphere",
            "whole brain",
            "cerebrum",
            "all but the cerebrum",
            "linear model",
            "linear model, tilted",
            "rotation model, tilted",
        ],
    )
    def test_section_is_registered_to_the_slice_its_alignment_states(
        self,
        atlas: ArrayAtlas,
        scripted: tuple[SectionAligner, RecordingRegistrar, PreparedTissue],
        stated: dict[str, Any],
        shape: tuple[int, int],
        ids: set[int] | None,
    ) -> None:
        aligner, registrar, tissue = scripted
        alignment = _alignment(**stated)

        aligned = aligner.align(tissue, alignment)

        (handed,) = registrar.slices
        expected = slice_for_alignment(atlas, alignment, [str(synthetic.CORTEX)])
        np.testing.assert_array_equal(handed.reference, expected.reference)
        np.testing.assert_array_equal(handed.labels, expected.labels)
        assert handed.labels.shape == shape
        if ids is not None:
            assert set(np.unique(handed.labels)) == ids
        assert aligned.alignment is alignment

    def test_position_of_another_atlas_is_converted_to_the_atlas_of_the_run(
        self,
        atlas: ArrayAtlas,
        groups: StructureGroups,
        config: BelljarConfig,
        scripted: tuple[SectionAligner, RecordingRegistrar, PreparedTissue],
    ) -> None:
        tissue = scripted[2]
        assert atlas.positions == PositionAtlas("array_atlas", 8, 0, 7)
        aligner, registrar = self._stated_in(
            PositionAtlas("another_atlas", 600, 100, 500), atlas, groups, config
        )
        stated = _alignment(ap_position=300.0, x_angle=1.0, y_angle=-0.5)

        aligned = aligner.align(tissue, stated)

        assert aligned.alignment == replace(stated, ap_position=3.5)
        assert aligned.converted_from == ConvertedPosition("another_atlas", 600, 100, 500, 300.0)
        (handed,) = registrar.slices
        expected = slice_for_alignment(atlas, aligned.alignment, [str(synthetic.CORTEX)])
        np.testing.assert_array_equal(handed.labels, expected.labels)

    def test_converted_position_asks_to_be_checked_whatever_the_measures_say(
        self,
        atlas: ArrayAtlas,
        groups: StructureGroups,
        config: BelljarConfig,
        scripted: tuple[SectionAligner, RecordingRegistrar, PreparedTissue],
    ) -> None:
        tissue = scripted[2]
        aligner, _ = self._stated_in(PositionAtlas("another_atlas", 9, 0, 7), atlas, groups, config)

        aligned = aligner.align(tissue, _alignment())

        assert not position_wants_checking(aligned.measures)
        assert aligned.converted_from is not None
        assert aligned.check_position is True

    @pytest.mark.parametrize(
        "stated",
        [
            PositionAtlas("array_atlas", world.PLANES, 0, world.PLANES - 1),
            PositionAtlas("another_atlas", world.PLANES, 0, world.PLANES - 1),
        ],
        ids=["the atlas of the run", "another name, same planes"],
    )
    def test_position_that_lies_alike_in_the_atlas_of_the_run_is_used_as_it_is(
        self,
        atlas: ArrayAtlas,
        groups: StructureGroups,
        config: BelljarConfig,
        scripted: tuple[SectionAligner, RecordingRegistrar, PreparedTissue],
        stated: PositionAtlas,
    ) -> None:
        tissue = scripted[2]
        aligner, _ = self._stated_in(stated, atlas, groups, config)
        alignment = _alignment()

        aligned = aligner.align(tissue, alignment)

        assert aligned.alignment is alignment
        assert aligned.converted_from is None and aligned.check_position is False

    def test_positions_of_the_run_atlas_by_name_with_other_planes_are_refused(
        self, atlas: ArrayAtlas, groups: StructureGroups, config: BelljarConfig
    ) -> None:
        with pytest.raises(ValueError, match="both called array_atlas"):
            self._stated_in(PositionAtlas("array_atlas", 1320, 1, 1319), atlas, groups, config)

    def test_position_that_names_no_atlas_counts_the_planes_of_the_run(
        self, scripted: tuple[SectionAligner, RecordingRegistrar, PreparedTissue]
    ) -> None:
        aligner, _, tissue = scripted

        aligned = aligner.align(tissue, _alignment())

        assert aligned.converted_from is None

    def test_measures_are_those_of_the_labels_on_the_prepared_tissue(
        self,
        groups: StructureGroups,
        scripted: tuple[SectionAligner, RecordingRegistrar, PreparedTissue],
    ) -> None:
        aligner, registrar, tissue = scripted

        aligned = aligner.align(tissue, _alignment())

        assert aligned.measures == section_measures(
            tissue.image, registrar.labels, tissue_reference_mask(tissue.image), groups
        )
        # The labels are the outline the slide was made with, and the thresholded tissue is
        # that outline with a few pixels of blur around it.
        assert aligned.measures.outline > 0.96
        assert aligned.check_position is False
        assert aligned.check_folding is None

    def test_labels_that_miss_the_tissue_ask_for_the_position_to_be_checked(
        self, scripted: tuple[SectionAligner, RecordingRegistrar, PreparedTissue]
    ) -> None:
        aligner, registrar, tissue = scripted
        registrar.labels = registrar.labels.copy()
        registrar.labels[:, : registrar.labels.shape[1] // 2] = 0

        aligned = aligner.align(tissue, _alignment())

        assert aligned.measures.outline < MIN_OUTLINE_DICE
        assert aligned.check_position is True

    def test_folding_flag_is_the_one_of_the_dense_registration(
        self,
        scripted: tuple[SectionAligner, RecordingRegistrar, PreparedTissue],
        intact: AlignedSection,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        aligner, registrar, tissue = scripted
        dense = intact.registered.dense
        assert dense is not None and dense.report.check_folding is False
        folded = replace(dense, report=replace(dense.report, check_folding=True))

        def register(tissue: NDArray[np.uint8], atlas_slice: AtlasSlice) -> Registered:
            return replace(intact.registered, dense=folded)

        monkeypatch.setattr(registrar, "register", register)

        assert aligner.align(tissue, _alignment()).check_folding is True
        assert intact.check_folding is False

    def test_slice_that_cannot_be_cut_is_refused_before_anything_is_registered(
        self, scripted: tuple[SectionAligner, RecordingRegistrar, PreparedTissue]
    ) -> None:
        aligner, registrar, tissue = scripted

        with pytest.raises(ValueError, match="names the hemisphere 'R'"):
            aligner.align(tissue, _alignment(hemisphere="R"))
        assert registrar.slices == []

    def test_image_without_a_section_is_not_aligned(
        self, aligner: SectionAligner, tmp_path: Path
    ) -> None:
        shape = synthetic.synthetic_slide(torn=False).tissue.shape
        assert cv2.imwrite(str(tmp_path / "blank.png"), np.zeros(shape, np.uint8))

        with pytest.raises(SectionNotFoundError):
            aligner.align(prepare_tissue(tmp_path / "blank.png"), _alignment("blank"))


NOT_PLAIN_NAMES = [
    "",
    "   ",
    ".",
    "..",
    "../escaped",
    "sub/section",
    "/absolute",
    "trailing/",
    "sub\\section",
    "C:section",
    "nul\0inside",
]


class TestSectionName:
    @pytest.mark.parametrize(
        "name", ["s0", "R219_s010", "section 4", "a.b", "a..b", "281", "étage"]
    )
    def test_plain_file_name_is_taken(self, name: str) -> None:
        assert checked_section_name(name) == name

    @pytest.mark.parametrize("name", NOT_PLAIN_NAMES, ids=repr)
    def test_name_that_is_not_a_plain_file_name_is_refused(self, name: str) -> None:
        with pytest.raises(ValueError, match="cannot name the files of a section"):
            checked_section_name(name)

    @pytest.mark.parametrize("name", ["../escaped", "sub/section", ".."], ids=repr)
    def test_section_with_such_a_name_is_not_aligned_and_nothing_is_written_anywhere(
        self, aligner: SectionAligner, slides: dict[str, Path], tmp_path: Path, name: str
    ) -> None:
        output_dir = tmp_path / "run" / "aligned"
        (output_dir / "sub").mkdir(parents=True)
        before = sorted(tmp_path.rglob("*"))

        with pytest.raises(ValueError, match="cannot name the files of a section"):
            aligner.align_file(slides["intact"], _alignment(name), output_dir)

        assert sorted(tmp_path.rglob("*")) == before


class TestMissedTissue:
    """A section in two pieces of which the registration found, and labelled, only one."""

    @pytest.fixture(scope="class")
    def halves(self) -> tuple[NDArray[np.uint8], NDArray[np.bool_], NDArray[np.bool_]]:
        """The synthetic slide cut in two down its middle, and the outline of each half."""
        slide = synthetic.synthetic_slide(torn=False)
        columns = np.flatnonzero(slide.section.any(axis=0))
        middle = int(columns[len(columns) // 2])
        tissue = slide.tissue.copy()
        tissue[:, middle - 7 : middle + 7] = 0
        left, right = slide.section.copy(), slide.section.copy()
        left[:, middle - 7 :] = False
        right[:, : middle + 7] = False
        return tissue, left, right

    @pytest.fixture(scope="class")
    def aligned(
        self,
        atlas: ArrayAtlas,
        groups: StructureGroups,
        config: BelljarConfig,
        halves: tuple[NDArray[np.uint8], NDArray[np.bool_], NDArray[np.bool_]],
    ) -> AlignedSection:
        tissue, _, right = halves
        # The segmentation model outlines the right half and nothing of the left.
        registrar = DenseRegistrar(
            synthetic.ScriptedPredictor([right]), synthetic.derivative_features, groups, config
        )
        prepared = PreparedTissue(tissue, tissue, decide("halves.png", tissue))
        return SectionAligner(atlas, groups, registrar, config).align(prepared, _alignment())

    def test_registration_found_and_labelled_one_piece_of_two(
        self,
        aligned: AlignedSection,
        halves: tuple[NDArray[np.uint8], NDArray[np.bool_], NDArray[np.bool_]],
    ) -> None:
        _, left, right = halves
        dense, labelled = aligned.registered.dense, aligned.registered.labels > 0
        assert dense is not None

        assert left.sum() > 0.3 * (left.sum() + right.sum())
        assert not (dense.masks.tissue & left).any()
        assert labelled[right].mean() > 0.9
        assert labelled[left].mean() < 0.05

    def test_scored_inside_the_tissue_the_registration_found_the_section_would_look_fine(
        self, aligned: AlignedSection, groups: StructureGroups
    ) -> None:
        dense = aligned.registered.dense
        assert dense is not None

        own = section_measures(
            aligned.tissue.image, aligned.registered.labels, dense.masks.tissue, groups
        )

        assert own.outline > 0.95 and own.coverage > 0.95
        assert position_wants_checking(own) is False
        assert dense.report.tissue_coverage > 0.95

    def test_scored_inside_the_tissue_on_the_image_the_missing_piece_shows(
        self,
        aligned: AlignedSection,
        atlas: ArrayAtlas,
        groups: StructureGroups,
        config: BelljarConfig,
        registrar: DenseRegistrar,
    ) -> None:
        assert aligned.measures.coverage < 0.7
        assert aligned.measures.outline < 0.8 < MIN_OUTLINE_DICE
        assert aligned.check_position is True

        report = SectionAligner(atlas, groups, registrar, config).report(aligned, 1.0)

        assert report["measures"]["coverage"] == aligned.measures.coverage < 0.7
        assert report["measures"]["outline"] == aligned.measures.outline < 0.8
        assert report["alignment"]["tissue_coverage"] > 0.95
        assert report["check_position"] is True
        assert section_summary(report)["outline_dice"] == aligned.measures.outline
        assert section_summary(report)["check_position"] is True
        warning = check_warning(report)
        assert warning is not None
        assert "its labels and its tissue overlap with a Dice of 0." in warning


class TestPositionCheck:
    @pytest.mark.parametrize("offset", OFFSET_LIMITS)
    def test_layer_4_offset_at_either_end_of_its_search_range_asks_for_a_check(
        self, offset: float
    ) -> None:
        assert position_wants_checking(_measures(l4_offset=offset)) is True

    @pytest.mark.parametrize("offset", [OFFSET_LIMITS[0] + 1, 0.0, OFFSET_LIMITS[1] - 1, None])
    def test_layer_4_offset_inside_its_search_range_or_unknown_asks_for_none(
        self, offset: float | None
    ) -> None:
        assert position_wants_checking(_measures(l4_offset=offset)) is False

    def test_search_range_is_the_one_the_offset_is_measured_over(self) -> None:
        assert (LAYER4_SHIFTS_PERCENT[0], LAYER4_SHIFTS_PERCENT[-1]) == OFFSET_LIMITS
        assert OFFSET_LIMITS[0] < 0 < OFFSET_LIMITS[1]

    def test_outline_dice_under_the_limit_asks_for_a_check(self) -> None:
        assert MIN_OUTLINE_DICE == 0.9
        assert position_wants_checking(_measures(outline=0.8999)) is True
        assert position_wants_checking(_measures(outline=0.9)) is False


class TestReport:
    @pytest.fixture(scope="class")
    def report(self, aligner: SectionAligner, intact: AlignedSection) -> dict[str, Any]:
        return aligner.report(intact, 12.3456789)

    def test_report_has_the_documented_keys_in_their_order(self, report: dict[str, Any]) -> None:
        assert list(report) == REPORT_KEYS
        assert report["schema"] == REPORT_SCHEMA == 2
        for key in REPORT_KEYS:
            assert f"``{key}``" in (section_alignment.__doc__ or "")

    def test_report_is_strict_json(
        self, report: dict[str, Any], aligner: SectionAligner, torn: AlignedSection
    ) -> None:
        _assert_strict_json(report)
        _assert_strict_json(aligner.report(torn, 1.0))

    def test_report_names_the_section_the_version_and_the_time(
        self, report: dict[str, Any]
    ) -> None:
        assert report["section"] == "intact"
        assert report["belljar_version"] == belljar.__version__
        assert report["seconds"] == 12.346

    def test_report_states_the_method(self, report: dict[str, Any]) -> None:
        assert report["method"] == {"name": "dense", "fallback_reason": None}
        assert report["classical"] is None

    def test_report_states_the_slice(
        self, aligner: SectionAligner, intact: AlignedSection
    ) -> None:
        stated = _alignment(
            "tilted",
            ap_position=3.5,
            x_angle=1.25,
            y_angle=-0.5,
            z_angle=0.75,
            region="NC",
            hemisphere="W",
            tilt_model="linear",
        )

        report = aligner.report(replace(intact, alignment=stated), 1.0)

        assert report["section"] == "tilted"
        assert report["slice"] == {
            "ap_position": 3.5,
            "x_angle": 1.25,
            "y_angle": -0.5,
            "z_angle": 0.75,
            "tilt_model": "linear",
            "hemisphere": "W",
            "region": "NC",
            "positions_atlas": {
                "name": "array_atlas",
                "planes": world.PLANES,
                "first_plane": 0,
                "last_plane": world.PLANES - 1,
            },
            "converted_from": None,
        }

    def test_report_states_the_polarity_and_what_decided_it(
        self, report: dict[str, Any], intact: AlignedSection
    ) -> None:
        assert report["polarity"] == intact.tissue.polarity.to_dict()
        assert report["polarity"]["polarity"] == "fluorescence"
        assert report["polarity"]["source"] == "pixels"

    def test_report_holds_what_the_alignment_measured_and_decided(
        self, report: dict[str, Any], intact: AlignedSection
    ) -> None:
        dense = intact.registered.dense
        assert dense is not None

        assert report["alignment"] == dense.report.to_dict()
        assert report["alignment"]["candidate"] == "first"
        assert report["alignment"]["refined"] is True

    def test_report_holds_the_measures_and_the_flags(
        self, report: dict[str, Any], intact: AlignedSection
    ) -> None:
        assert report["measures"] == intact.measures.to_dict()
        assert report["measures_mask"] == "tissue_reference_mask"
        assert report["measures"]["outline"] > 0.95
        # The synthetic atlas has no cortical layers, so nothing can be said of them.
        assert report["measures"]["l4_offset"] is None
        assert report["check_folding"] is False
        assert report["check_position"] is False

    def test_flags_of_the_report_are_those_of_the_section(
        self, aligner: SectionAligner, intact: AlignedSection
    ) -> None:
        flagged = replace(intact, check_folding=True, check_position=True)

        report = aligner.report(flagged, 1.0)

        assert report["check_folding"] is True and report["check_position"] is True

    def test_report_names_the_atlas_and_the_groups_it_lacks(
        self, report: dict[str, Any], groups: StructureGroups
    ) -> None:
        assert report["atlas"] == {
            "name": "array_atlas",
            "version": None,
            "reference": "array_reference",
            "age_range": "adult",
            "files": [],
            "missing_structure_groups": groups.missing(),
        }
        assert "layer_4" in report["atlas"]["missing_structure_groups"]

    def test_report_records_the_age_range_of_the_settings(
        self,
        atlas: ArrayAtlas,
        groups: StructureGroups,
        registrar: DenseRegistrar,
        config: BelljarConfig,
        intact: AlignedSection,
    ) -> None:
        young = config.with_age_range("p4_6")

        report = SectionAligner(atlas, groups, registrar, young).report(intact, 1.0)

        assert report["atlas"]["age_range"] == "p4_6"
        assert (report["atlas"]["name"], report["atlas"]["reference"]) == (
            atlas.atlas_name,
            atlas.reference_name,
        )

    def test_report_names_the_files_of_an_atlas_kept_as_files(
        self,
        atlas: ArrayAtlas,
        groups: StructureGroups,
        registrar: DenseRegistrar,
        config: BelljarConfig,
        intact: AlignedSection,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        annotation, reference = world.stand_in_weights()
        monkeypatch.setattr(type(atlas), "files", (annotation, reference))

        report = SectionAligner(atlas, groups, registrar, config).report(intact, 1.0)

        assert report["atlas"]["files"] == [
            {"name": file.name, "file_name": file.file_name, "sha256": file.sha256}
            for file in (annotation, reference)
        ]

    def test_report_names_the_weights_the_registration_ran_on(
        self,
        atlas: ArrayAtlas,
        groups: StructureGroups,
        config: BelljarConfig,
        intact: AlignedSection,
        report: dict[str, Any],
    ) -> None:
        sam, dinov2 = world.stand_in_weights()
        registrar = DenseRegistrar(
            synthetic.ScriptedPredictor([np.ones((4, 4), bool)]),
            synthetic.derivative_features,
            groups,
            config,
            (sam, dinov2),
        )

        with_weights = SectionAligner(atlas, groups, registrar, config).report(intact, 1.0)

        assert with_weights["weights"] == [
            {"name": "sam_stand_in", "file_name": world.SAM_FILE, "sha256": sam.sha256},
            {"name": "dinov2_stand_in", "file_name": world.DINOV2_FILE, "sha256": dinov2.sha256},
        ]
        assert report["weights"] == []

    def test_report_records_the_threads_torch_computed_on(
        self, aligner: SectionAligner, intact: AlignedSection
    ) -> None:
        threads_of_the_session = torch.get_num_threads()
        torch.set_num_threads(3)
        try:
            report = aligner.report(intact, 1.0)
        finally:
            torch.set_num_threads(threads_of_the_session)

        assert report["torch_threads"] == 3
        assert type(report["torch_threads"]) is int

    def test_report_of_the_classical_registration_says_why_it_ran(
        self,
        atlas: ArrayAtlas,
        groups: StructureGroups,
        classical_registrar: ClassicalRegistrar,
        config: BelljarConfig,
        classical: AlignedSection,
    ) -> None:
        aligner = SectionAligner(atlas, groups, classical_registrar, config)

        report = aligner.report(classical, 2.0)

        _assert_strict_json(report)
        assert list(report) == REPORT_KEYS
        assert report["method"] == {"name": "classical", "fallback_reason": "no weights at hand"}
        assert report["alignment"] is None
        assert set(report["classical"]) == {"mutual_information", "normalized_cross_correlation"}
        assert report["measures"] == classical.measures.to_dict()
        assert report["measures_mask"] == "tissue_reference_mask"
        assert report["check_folding"] is None
        assert report["check_position"] is classical.check_position
        assert report["weights"] == []

    def test_number_json_cannot_hold_becomes_null(
        self,
        atlas: ArrayAtlas,
        groups: StructureGroups,
        classical_registrar: ClassicalRegistrar,
        config: BelljarConfig,
        classical: AlignedSection,
    ) -> None:
        not_a_number = replace(
            classical,
            registered=replace(
                classical.registered,
                classical=RegistrationMetrics(float("nan"), np.float32(0.5)),  # type: ignore[arg-type]
            ),
        )

        aligner = SectionAligner(atlas, groups, classical_registrar, config)

        report = aligner.report(not_a_number, 1.0)

        _assert_strict_json(report)
        assert report["classical"] == {
            "mutual_information": None,
            "normalized_cross_correlation": 0.5,
        }


class TestFiles:
    @pytest.fixture(scope="class")
    def written(
        self,
        aligner: SectionAligner,
        slides: dict[str, Path],
        tmp_path_factory: pytest.TempPathFactory,
    ) -> tuple[Path, dict[str, Any]]:
        folder = tmp_path_factory.mktemp("aligned")
        report = aligner.align_file(slides["torn"], _alignment("torn"), folder)
        return folder, report

    def test_every_file_of_the_section_is_written(
        self, written: tuple[Path, dict[str, Any]]
    ) -> None:
        folder, _ = written

        assert sorted(path.name for path in folder.iterdir()) == [
            "Annotation_torn.tif",
            "Atlas_torn.png",
            "Composite_torn.png",
            "Label_torn.png",
            "Masks_torn.npz",
            "Report_torn.json",
        ]

    def test_label_file_names_the_atlas_the_image_and_the_hemisphere(
        self, written: tuple[Path, dict[str, Any]], torn: AlignedSection
    ) -> None:
        folder, _ = written
        height, width = torn.tissue.as_stored.shape[:2]

        assert read_label_description(folder / "Annotation_torn.tif") == LabelDescription(
            atlas_name="array_atlas",
            atlas_version=None,
            source_width=width,
            source_height=height,
            hemisphere=torn.alignment.hemisphere,
            pixel_size_um=None,
            schema=LABEL_SCHEMA_WITH_SIDES,
        )

    def test_label_file_holds_the_side_of_the_atlas_each_pixel_maps_to(
        self, written: tuple[Path, dict[str, Any]], torn: AlignedSection
    ) -> None:
        folder, _ = written

        sides = read_sides(folder / "Annotation_torn.tif")

        assert sides is not None
        np.testing.assert_array_equal(sides, torn.registered.sides)
        assert sides.shape == torn.registered.labels.shape
        whole = torn.alignment.hemisphere == "W"
        assert set(np.unique(sides).tolist()) - {0} == (
            {LEFT_SIDE, RIGHT_SIDE} if whole else {RIGHT_SIDE}
        )
        # Every labelled pixel was read from a place in the atlas, which has a side.
        assert sides[torn.registered.labels > 0].min() >= LEFT_SIDE

    def test_label_file_states_the_pixel_size_it_is_given(
        self, aligner: SectionAligner, intact: AlignedSection
    ) -> None:
        contents = aligner.contents(intact, 1.0, pixel_size_um=0.65)

        with tifffile.TiffFile(io.BytesIO(contents["Annotation"])) as file:
            page = file.pages.first
            stated = json.loads(page.description)
            across = page.tags["XResolution"].value
        assert stated["pixel_size_um"] == 0.65
        assert across[0] / across[1] == pytest.approx(10_000 / 0.65, rel=1e-6)

    def test_labels_are_the_bytes_an_npy_file_of_them_held(
        self, written: tuple[Path, dict[str, Any]], torn: AlignedSection, tmp_path: Path
    ) -> None:
        folder, _ = written
        np.save(tmp_path / "Annotation_torn.npy", torn.registered.labels)

        earlier = np.load(tmp_path / "Annotation_torn.npy")
        labels = read_labels(folder / "Annotation_torn.tif")

        assert (labels.dtype, labels.shape) == (earlier.dtype, earlier.shape)
        assert labels.tobytes() == earlier.tobytes()

    def test_files_hold_what_the_section_came_out_as(
        self, written: tuple[Path, dict[str, Any]], torn: AlignedSection, atlas: ArrayAtlas
    ) -> None:
        folder, _ = written
        registered = torn.registered

        labels = read_labels(folder / "Annotation_torn.tif")
        assert labels.dtype == np.uint32
        np.testing.assert_array_equal(labels, registered.labels)
        np.testing.assert_array_equal(
            cv2.imread(str(folder / "Atlas_torn.png"), cv2.IMREAD_UNCHANGED),
            registered.atlas_on_section,
        )
        colours = colorize_annotation(labels, atlas.structure_map)
        np.testing.assert_array_equal(
            cv2.imread(str(folder / "Label_torn.png"))[..., ::-1], colours
        )
        composite = cv2.imread(str(folder / "Composite_torn.png"))[..., ::-1]
        expected = cv2.addWeighted(
            cv2.cvtColor(torn.tissue.as_stored, cv2.COLOR_GRAY2RGB), 0.8, colours, 0.2, 0
        )
        np.testing.assert_array_equal(composite, expected)

    def test_label_image_shows_each_structure_in_the_colour_of_the_atlas(
        self, written: tuple[Path, dict[str, Any]]
    ) -> None:
        folder, _ = written
        labels = read_labels(folder / "Annotation_torn.tif")
        red_green_blue = cv2.imread(str(folder / "Label_torn.png"))[..., ::-1]

        for structure_id in (synthetic.CORTEX, synthetic.STRIATUM, synthetic.THALAMUS):
            colour = synthetic.STRUCTURES[structure_id]["color"]
            assert (labels == structure_id).any()
            assert (red_green_blue[labels == structure_id] == colour).all()
        assert not red_green_blue[labels == 0].any()

    def test_masks_are_those_of_the_section_with_the_cut_of_the_atlas(
        self, written: tuple[Path, dict[str, Any]], torn: AlignedSection, atlas: ArrayAtlas
    ) -> None:
        folder, _ = written
        dense = torn.registered.dense
        assert dense is not None and dense.cut is not None

        with np.load(folder / "Masks_torn.npz") as masks:
            assert sorted(masks.files) == ["cut", "gaps", "outline", "tissue"]
            for name in ("outline", "tissue", "gaps"):
                assert masks[name].dtype == np.bool_
                np.testing.assert_array_equal(masks[name], getattr(dense.masks, name))
            np.testing.assert_array_equal(masks["cut"], dense.cut)
            assert masks["cut"].shape == slice_for_alignment(atlas, _alignment()).labels.shape
            assert masks["tissue"].shape == torn.tissue.image.shape

    def test_section_whose_atlas_was_not_cut_has_no_cut_among_its_masks(
        self, aligner: SectionAligner, intact: AlignedSection, tmp_path: Path
    ) -> None:
        contents = aligner.contents(intact, 0.0)
        SectionFiles(tmp_path, "intact").write(contents)

        assert sorted(contents) == ["Annotation", "Atlas", "Composite", "Label", "Masks", "Report"]
        with np.load(tmp_path / "Masks_intact.npz") as masks:
            assert sorted(masks.files) == ["gaps", "outline", "tissue"]

    def test_report_file_is_strict_json_and_is_what_the_alignment_returned(
        self, written: tuple[Path, dict[str, Any]]
    ) -> None:
        folder, report = written
        text = (folder / "Report_torn.json").read_text(encoding="utf-8")

        def refuse(constant: str) -> None:
            raise AssertionError(f"the report holds {constant}")

        assert json.loads(text, parse_constant=refuse) == report
        _assert_strict_json(report)
        assert report["section"] == "torn"
        assert report["alignment"]["cut_px"] > 0
        assert 0 < report["seconds"] < 60

    def test_classical_registration_writes_no_masks(
        self,
        atlas: ArrayAtlas,
        groups: StructureGroups,
        classical_registrar: ClassicalRegistrar,
        config: BelljarConfig,
        slides: dict[str, Path],
        tmp_path: Path,
    ) -> None:
        aligner = SectionAligner(atlas, groups, classical_registrar, config)

        report = aligner.align_file(slides["intact"], _alignment("intact"), tmp_path)

        assert sorted(path.name for path in tmp_path.iterdir()) == [
            "Annotation_intact.tif",
            "Atlas_intact.png",
            "Composite_intact.png",
            "Label_intact.png",
            "Report_intact.json",
        ]
        assert report["method"]["name"] == "classical"
        assert read_labels(tmp_path / "Annotation_intact.tif").dtype == np.uint32

    def test_composite_of_a_brightfield_section_shows_the_image_as_it_is_stored(
        self,
        aligner: SectionAligner,
        atlas: ArrayAtlas,
        slides: dict[str, Path],
        tmp_path: Path,
    ) -> None:
        stored = cv2.imread(str(slides["brightfield"]), cv2.IMREAD_UNCHANGED)

        aligner.align_file(slides["brightfield"], _alignment("brightfield"), tmp_path)

        labels = read_labels(tmp_path / "Annotation_brightfield.tif")
        colours = colorize_annotation(labels, atlas.structure_map)
        composite = cv2.imread(str(tmp_path / "Composite_brightfield.png"))[..., ::-1]
        np.testing.assert_array_equal(
            composite,
            cv2.addWeighted(cv2.cvtColor(stored, cv2.COLOR_GRAY2RGB), 0.8, colours, 0.2, 0),
        )
        # The slide is bright and the tissue dark, as in the file and not as it was registered.
        slide, tissue = labels == 0, labels == synthetic.STRIATUM
        assert composite[slide].mean() > 200 > composite[tissue].mean()
        # The other images are those of the same section imaged with bright tissue.
        aligner.align_file(slides["intact"], _alignment("intact"), tmp_path)
        for kind in ("Atlas", "Label"):
            np.testing.assert_array_equal(
                cv2.imread(str(tmp_path / f"{kind}_brightfield.png")),
                cv2.imread(str(tmp_path / f"{kind}_intact.png")),
            )

    def test_polarity_set_by_the_user_reaches_the_report(
        self, aligner: SectionAligner, slides: dict[str, Path], tmp_path: Path
    ) -> None:
        report = aligner.align_file(
            slides["brightfield"], _alignment("brightfield"), tmp_path, "brightfield"
        )
        decided = aligner.align_file(slides["brightfield"], _alignment("decided"), tmp_path)

        assert report["polarity"]["polarity"] == decided["polarity"]["polarity"] == "brightfield"
        assert report["polarity"]["source"] == "user"
        assert decided["polarity"]["source"] == "pixels"
        np.testing.assert_array_equal(
            read_labels(tmp_path / "Annotation_brightfield.tif"),
            read_labels(tmp_path / "Annotation_decided.tif"),
        )


KINDS = ["Annotation", "Atlas", "Composite", "Label", "Masks", "Report"]
EXTENSIONS = {
    "Annotation": "tif",
    "Atlas": "png",
    "Composite": "png",
    "Label": "png",
    "Masks": "npz",
    "Report": "json",
}


def _names(folder: Path) -> list[str]:
    return sorted(path.name for path in folder.iterdir())


def _file_names(section: str, kinds: list[str] = KINDS) -> list[str]:
    return sorted(f"{kind}_{section}.{EXTENSIONS[kind]}" for kind in kinds)


class TestSectionFiles:
    CONTENTS = {kind: f"{kind} of this run".encode() for kind in KINDS}

    def test_files_are_named_by_kind_and_section(self, tmp_path: Path) -> None:
        files = SectionFiles(tmp_path, "s1")

        assert sorted(files.paths) == KINDS
        assert sorted(path.name for path in files.paths.values()) == _file_names("s1")
        assert {path.parent for path in files.paths.values()} == {tmp_path}

    def test_name_that_is_not_a_plain_file_name_names_no_files(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError, match="cannot name the files of a section"):
            SectionFiles(tmp_path, "../s1")

    def test_written_files_hold_their_contents_and_no_part_file_is_left(
        self, tmp_path: Path
    ) -> None:
        files = SectionFiles(tmp_path, "s1")

        files.write(self.CONTENTS)

        assert _names(tmp_path) == _file_names("s1")
        for kind, path in files.paths.items():
            assert path.read_bytes() == self.CONTENTS[kind]

    def test_section_without_masks_gets_the_files_it_has(self, tmp_path: Path) -> None:
        without_masks = {kind: data for kind, data in self.CONTENTS.items() if kind != "Masks"}

        SectionFiles(tmp_path, "s1").write(without_masks)

        assert _names(tmp_path) == _file_names("s1", [kind for kind in KINDS if kind != "Masks"])

    def test_labels_are_moved_into_place_after_every_other_file(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        moved: list[tuple[str, list[str]]] = []
        replace = section_alignment.os.replace

        def recording(source: Path, destination: Path) -> None:
            in_place = [name for name in _names(tmp_path) if not name.endswith(".part")]
            moved.append((destination.name, in_place))
            replace(source, destination)

        monkeypatch.setattr(section_alignment.os, "replace", recording)

        SectionFiles(tmp_path, "s1").write(self.CONTENTS)

        # Nothing is in place before every file is written, and the labels come last.
        assert moved[0][1] == []
        assert moved[-1] == ("Annotation_s1.tif", _file_names("s1", KINDS[1:]))
        assert sorted(name for name, _ in moved) == _file_names("s1")

    @pytest.mark.parametrize("failing", ["Atlas_s1.png", "Report_s1.json", "Annotation_s1.tif"])
    def test_failure_while_the_files_are_moved_leaves_none_of_them(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failing: str
    ) -> None:
        replace = section_alignment.os.replace

        def failing_once_there(source: Path, destination: Path) -> None:
            if destination.name == failing:
                raise OSError("no space left on device")
            replace(source, destination)

        monkeypatch.setattr(section_alignment.os, "replace", failing_once_there)
        SectionFiles(tmp_path, "other").write(self.CONTENTS)

        with pytest.raises(OSError, match="no space left"):
            SectionFiles(tmp_path, "s1").write(self.CONTENTS)

        assert _names(tmp_path) == _file_names("other")

    def test_failure_while_the_files_are_written_leaves_none_of_them(self, tmp_path: Path) -> None:
        not_bytes = {**self.CONTENTS, "Report": None}

        with pytest.raises(TypeError):
            SectionFiles(tmp_path, "s1").write(not_bytes)  # type: ignore[arg-type]

        assert _names(tmp_path) == []

    def test_files_of_an_earlier_run_are_replaced(self, tmp_path: Path) -> None:
        files = SectionFiles(tmp_path, "s1")
        files.write({kind: b"of an earlier run" for kind in KINDS})

        files.write(self.CONTENTS)

        assert [path.read_bytes() for path in files.paths.values()] == [
            self.CONTENTS[kind] for kind in files.paths
        ]

    def test_labels_an_earlier_version_left_as_an_array_file_go_once_the_section_is_written(
        self, tmp_path: Path
    ) -> None:
        (tmp_path / "Annotation_s1.npy").write_bytes(b"labels of an earlier version")
        (tmp_path / "Annotation_s2.npy").write_bytes(b"of another section")

        SectionFiles(tmp_path, "s1").write(self.CONTENTS)

        assert _names(tmp_path) == sorted([*_file_names("s1"), "Annotation_s2.npy"])

    def test_labels_of_an_earlier_version_outlast_a_removal_and_a_write_that_fails(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        earlier = b"labels of an earlier version"
        (tmp_path / "Annotation_s1.npy").write_bytes(earlier)
        files = SectionFiles(tmp_path, "s1")

        files.remove()
        assert _names(tmp_path) == ["Annotation_s1.npy"]

        replace = os.replace

        def fail_on_the_labels(source: Path, target: Path) -> None:
            if target.name == "Annotation_s1.tif":
                raise OSError("the disk is full")
            replace(source, target)

        monkeypatch.setattr(os, "replace", fail_on_the_labels)
        with pytest.raises(OSError, match="the disk is full"):
            files.write(self.CONTENTS)

        assert _names(tmp_path) == ["Annotation_s1.npy"]
        assert (tmp_path / "Annotation_s1.npy").read_bytes() == earlier

    def test_removal_takes_every_file_and_part_file_of_the_section_and_no_other(
        self, tmp_path: Path
    ) -> None:
        files = SectionFiles(tmp_path, "s1")
        files.write(self.CONTENTS)
        SectionFiles(tmp_path, "s10").write(self.CONTENTS)
        (tmp_path / "Atlas_s1.png.part").write_bytes(b"left by a run that was killed")
        (tmp_path / "notes_s1.txt").write_text("kept")

        files.remove()
        files.remove()

        assert _names(tmp_path) == sorted([*_file_names("s10"), "notes_s1.txt"])

    @pytest.mark.parametrize(
        "contents",
        [
            {kind: b"" for kind in KINDS if kind != "Annotation"},
            {**{kind: b"" for kind in KINDS}, "Overlay": b""},
            {},
        ],
        ids=["no labels", "a file a section does not have", "nothing"],
    )
    def test_contents_that_are_not_the_files_of_a_section_are_refused(
        self, tmp_path: Path, contents: dict[str, bytes]
    ) -> None:
        with pytest.raises(ValueError, match="the files of a section are"):
            SectionFiles(tmp_path, "s1").write(contents)

        assert _names(tmp_path) == []


class TestAllOrNone:
    """The files of a section through ``align_file``: all of this run, or none."""

    def test_files_left_by_an_earlier_run_are_removed_when_the_section_fails(
        self, aligner: SectionAligner, slides: dict[str, Path], tmp_path: Path
    ) -> None:
        aligner.align_file(slides["intact"], _alignment("s1"), tmp_path)
        aligner.align_file(slides["intact"], _alignment("s2"), tmp_path)
        assert _names(tmp_path) == sorted([*_file_names("s1"), *_file_names("s2")])

        with pytest.raises(ValueError, match="names the hemisphere 'R'"):
            aligner.align_file(slides["intact"], _alignment("s1", hemisphere="R"), tmp_path)

        assert _names(tmp_path) == _file_names("s2")

    def test_failure_after_the_images_are_in_place_leaves_nothing_of_the_section(
        self,
        aligner: SectionAligner,
        slides: dict[str, Path],
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        aligner.align_file(slides["intact"], _alignment("s2"), tmp_path)
        replace = section_alignment.os.replace
        in_place_at_the_failure: list[str] = []

        def failing_at_the_report(source: Path, destination: Path) -> None:
            if destination.name == "Report_s1.json":
                in_place_at_the_failure.extend(_names(tmp_path))
                raise OSError("no space left on device")
            replace(source, destination)

        monkeypatch.setattr(section_alignment.os, "replace", failing_at_the_report)

        with pytest.raises(OSError, match="no space left"):
            aligner.align_file(slides["intact"], _alignment("s1"), tmp_path)

        assert "Atlas_s1.png" in in_place_at_the_failure
        assert "Masks_s1.npz" in in_place_at_the_failure
        assert "Annotation_s1.tif" not in in_place_at_the_failure
        assert _names(tmp_path) == _file_names("s2")

    def test_masks_of_a_dense_run_do_not_outlive_a_classical_run_of_the_section(
        self,
        atlas: ArrayAtlas,
        groups: StructureGroups,
        aligner: SectionAligner,
        classical_registrar: ClassicalRegistrar,
        config: BelljarConfig,
        slides: dict[str, Path],
        tmp_path: Path,
    ) -> None:
        aligner.align_file(slides["intact"], _alignment("s1"), tmp_path)
        assert "Masks_s1.npz" in _names(tmp_path)
        classical = SectionAligner(atlas, groups, classical_registrar, config)

        report = classical.align_file(slides["intact"], _alignment("s1"), tmp_path)

        assert report["method"]["name"] == "classical"
        assert _names(tmp_path) == _file_names("s1", [kind for kind in KINDS if kind != "Masks"])
        written = json.loads((tmp_path / "Report_s1.json").read_text(encoding="utf-8"))
        assert written == report


class TestSummaryAndWarning:
    @pytest.fixture(scope="class")
    def report(self, aligner: SectionAligner, intact: AlignedSection) -> dict[str, Any]:
        return aligner.report(intact, 1.5)

    @staticmethod
    def _changed(report: dict[str, Any], **changes: dict[str, Any]) -> dict[str, Any]:
        changed = json.loads(json.dumps(report))
        for key, values in changes.items():
            if isinstance(changed[key], dict):
                changed[key].update(values)
            else:
                changed[key] = values
        return changed

    def test_summary_is_the_row_of_a_table_of_sections(self, report: dict[str, Any]) -> None:
        assert section_summary(report) == {
            "section": "intact",
            "method": "dense",
            "candidate": "first",
            "check_folding": False,
            "check_position": False,
            "outline_dice": report["measures"]["outline"],
            "seconds": 1.5,
        }

    def test_summary_of_the_classical_registration_has_no_candidate(
        self,
        atlas: ArrayAtlas,
        groups: StructureGroups,
        classical_registrar: ClassicalRegistrar,
        config: BelljarConfig,
        classical: AlignedSection,
    ) -> None:
        report = SectionAligner(atlas, groups, classical_registrar, config).report(classical, 2.0)

        summary = section_summary(report)

        assert summary["method"] == "classical"
        assert summary["candidate"] is None and summary["check_folding"] is None
        assert summary["outline_dice"] == classical.measures.outline

    def test_section_that_asks_for_nothing_gets_no_warning(self, report: dict[str, Any]) -> None:
        assert check_warning(report) is None

    def test_folding_is_named_with_the_larger_of_its_two_shares(
        self, report: dict[str, Any]
    ) -> None:
        folded = self._changed(
            report,
            check_folding=True,  # type: ignore[arg-type]
            alignment={"folding": 0.004, "final_folding": 0.0123},
        )

        assert check_warning(folded) == (
            "Check intact: its registration folds on 1.2% of the section"
        )

    def test_fall_back_to_the_affine_is_named(self, report: dict[str, Any]) -> None:
        fallen_back = self._changed(
            report,
            check_folding=True,  # type: ignore[arg-type]
            alignment={"folding": 0.081, "final_folding": 0.0, "used_affine_fallback": True},
        )

        assert check_warning(fallen_back) == (
            "Check intact: its registration folded on 8.1% of the section and the labels came "
            "through the affine alone"
        )

    @pytest.mark.parametrize("offset", OFFSET_LIMITS)
    def test_layer_4_at_the_end_of_its_search_range_is_named(
        self, report: dict[str, Any], offset: float
    ) -> None:
        off = self._changed(
            report,
            check_position=True,  # type: ignore[arg-type]
            measures={"l4_offset": offset},
        )

        assert check_warning(off) == (
            f"Check intact: its layer 4 label lies {abs(offset):.0f}% of the cortical thickness "
            "or more off the bright band, the end of the range searched"
        )

    def test_report_says_where_a_converted_position_was_stated(
        self, aligner: SectionAligner, intact: AlignedSection
    ) -> None:
        converted = replace(
            intact,
            alignment=replace(intact.alignment, ap_position=2.5),
            converted_from=ConvertedPosition("allen_ccfv3_2022_10um", 1320, 1, 1319, 412.5),
            check_position=True,
        )

        report = aligner.report(converted, 1.0)

        assert report["slice"]["ap_position"] == 2.5
        assert report["slice"]["converted_from"] == {
            "atlas": "allen_ccfv3_2022_10um",
            "planes": 1320,
            "first_plane": 1,
            "last_plane": 1319,
            "ap_position": 412.5,
        }
        assert section_summary(report)["check_position"] is True
        assert check_warning(report) == (
            "Check intact: its position, plane 2, was converted from plane 412 of the 1320 of "
            "allen_ccfv3_2022_10um"
        )

    def test_report_of_a_position_that_was_not_converted_says_so(
        self, report: dict[str, Any]
    ) -> None:
        assert report["slice"]["converted_from"] is None

    def test_report_written_before_positions_were_converted_gets_no_warning(
        self, report: dict[str, Any]
    ) -> None:
        earlier = json.loads(json.dumps(report))
        del earlier["slice"]["converted_from"]

        assert check_warning(earlier) is None

    def test_poor_overlap_with_the_tissue_is_named_beside_the_folding(
        self, report: dict[str, Any]
    ) -> None:
        poor = self._changed(
            report,
            check_folding=True,  # type: ignore[arg-type]
            check_position=True,  # type: ignore[arg-type]
            alignment={"folding": 0.02, "final_folding": 0.01},
            measures={"outline": 0.8712},
        )

        assert check_warning(poor) == (
            "Check intact: its registration folds on 2.0% of the section; its labels and its "
            "tissue overlap with a Dice of 0.87, under 0.9"
        )
