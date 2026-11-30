"""Scores recorded in the registration fixtures must be reproduced.

The fixtures hold, for three sections, a set of labels and every score that was
recorded for them. These tests need the fixture folder and are skipped without it.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from belljar.evaluation.measures import (
    Layer4Offset,
    layer4_offset,
    section_measures,
    tissue_reference_mask,
)
from belljar.evaluation.metrics import (
    LAYER_INTERFACES,
    dice_per_structure,
    jaggedness,
    layer_accuracy,
    layer_boundary_distances,
    mean_dice,
    mean_layer_dice,
    waviness,
)
from belljar.evaluation.structures import StructureGroups
from tests import registration_fixtures as fixtures

EXACT_STEMS = ("281", "R219_s010", "R309_s004")
HAND_LABELLED_STEMS = ("281",)

LABEL_FREE_SCORES = (
    "outline",
    "coverage",
    "step",
    "l4_band",
    "l4_offset",
    "granule",
    "l23_l1",
    "variance_explained",
)

# The fixtures name each interface by the layer codes on its two sides.
INTERFACE_CODES = dict(zip(("1|2", "2|3", "3|4", "4|5", "5|6"), LAYER_INTERFACES, strict=True))


def _approx(expected: float) -> Any:
    return pytest.approx(expected, rel=1e-6, abs=1e-6)


class ExactCase:
    """One exact entry: its section, labels, tissue mask and recorded scores."""

    def __init__(self, stem: str, manifest: fixtures.RegistrationManifest) -> None:
        entry = manifest.exact[stem]
        self.section = fixtures.load_section(entry.section, manifest)
        self.labels = fixtures.load_exact_labels(stem)
        self.scores = entry.scores
        if self.section.tissue_mask is not None:
            self.tissue_mask = self.section.tissue_mask
        else:
            self.tissue_mask = tissue_reference_mask(self.section.tissue)


@pytest.fixture(scope="module")
def manifest() -> fixtures.RegistrationManifest:
    try:
        return fixtures.load_manifest()
    except FileNotFoundError as missing:
        pytest.skip(str(missing))


@pytest.fixture(scope="module")
def groups(manifest: fixtures.RegistrationManifest) -> StructureGroups:
    return StructureGroups.from_structure_map(fixtures.load_structure_map())


@pytest.fixture(scope="module")
def cases(manifest: fixtures.RegistrationManifest) -> dict[str, ExactCase]:
    return {stem: ExactCase(stem, manifest) for stem in manifest.exact}


def test_fixtures_hold_the_expected_exact_entries(
    manifest: fixtures.RegistrationManifest,
) -> None:
    assert sorted(manifest.exact) == sorted(EXACT_STEMS)
    for stem in HAND_LABELLED_STEMS:
        assert "dice_per_structure" in manifest.exact[stem].scores


@pytest.mark.parametrize("stem", EXACT_STEMS)
class TestRecordedScores:
    def test_label_free_measures(
        self, stem: str, cases: dict[str, ExactCase], groups: StructureGroups
    ) -> None:
        case = cases[stem]
        measured = section_measures(
            case.section.tissue, case.labels, case.tissue_mask, groups
        ).to_dict()

        for name in LABEL_FREE_SCORES:
            assert case.scores[name] is not None, name
            assert measured[name] == _approx(case.scores[name]), name
        # Edge alignment is a ratio of two float32 means, so it carries float32 precision.
        assert measured["edge_alignment"] == pytest.approx(
            case.scores["edge_alignment"], rel=1e-5, abs=1e-6
        )

    def test_layer_4_offset_detail(
        self, stem: str, cases: dict[str, ExactCase], groups: StructureGroups
    ) -> None:
        case = cases[stem]
        recorded = case.scores["l4_offset_detail"]
        offset = layer4_offset(case.section.tissue, case.labels, case.tissue_mask, groups)

        assert isinstance(offset, Layer4Offset)
        assert offset.best_percent == recorded["best"]
        assert offset.contrast_at_zero == _approx(recorded["at_zero"])
        assert offset.contrast_at_best == _approx(recorded["at_best"])
        assert offset.thickness_px == _approx(recorded["thickness_px"])

    def test_jaggedness_and_waviness(
        self, stem: str, cases: dict[str, ExactCase], groups: StructureGroups
    ) -> None:
        case = cases[stem]
        assert jaggedness(case.labels, groups) == _approx(case.scores["jaggedness"])
        assert waviness(case.labels, groups) == _approx(case.scores["waviness"])


@pytest.mark.parametrize("stem", HAND_LABELLED_STEMS)
class TestRecordedScoresAgainstHandLabels:
    def test_dice(self, stem: str, cases: dict[str, ExactCase], groups: StructureGroups) -> None:
        case = cases[stem]
        assert case.section.hand_labels is not None
        table = dice_per_structure(case.labels, case.section.hand_labels, groups)
        recorded = case.scores["dice_per_structure"]

        assert list(table) == list(recorded)
        for name, expected in recorded.items():
            if expected is None:
                assert table[name] is None, name
            else:
                assert table[name] == _approx(expected), name
        assert mean_dice(table) == _approx(case.scores["dice"])
        assert mean_layer_dice(table) == _approx(case.scores["layer_dice"])

    def test_layer_boundaries(
        self, stem: str, cases: dict[str, ExactCase], groups: StructureGroups
    ) -> None:
        case = cases[stem]
        assert case.section.hand_labels is not None
        distances = layer_boundary_distances(case.labels, case.section.hand_labels, groups)
        recorded = {
            INTERFACE_CODES[codes]: median for codes, median in case.scores["boundary_px"].items()
        }

        assert list(distances.interfaces) == list(recorded)
        for name, expected in recorded.items():
            assert distances.interfaces[name].median == _approx(expected), name
        accuracy = layer_accuracy(case.labels, case.section.hand_labels, groups)
        assert accuracy == _approx(case.scores["layer_accuracy"])


def test_real_structure_map_groups(groups: StructureGroups) -> None:
    """The mouse atlas has every group, and the two layer definitions differ as documented."""
    assert len(groups.named_groups) == 10
    assert all(ids.size > 0 for ids in groups.dice_structures.values())
    assert groups.sensory_cortex.size > 0
    assert groups.dentate_granule.size == 1
    for strict, loose in (
        (groups.layer_1, groups.any_region_layer_1),
        (groups.layer_2_3, groups.any_region_layer_2_3),
    ):
        assert set(strict.tolist()) < set(loose.tolist())
        assert np.isin(strict, groups.isocortex).all()
        assert not np.isin(np.setdiff1d(loose, strict), groups.isocortex).any()


def test_real_structure_map_misses_no_group(groups: StructureGroups) -> None:
    assert groups.missing() == []
