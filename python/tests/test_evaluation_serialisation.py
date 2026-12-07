"""Every result's ``to_dict()`` must survive strict JSON encoding."""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pytest

from belljar.evaluation.measures import (
    Layer4Offset,
    SectionMeasures,
    layer4_offset,
    section_measures,
)
from belljar.evaluation.metrics import (
    LAYER_INTERFACES,
    DistanceSummary,
    LayerBoundaryDistances,
    PairedComparison,
    compare_paired,
    dice_per_structure,
    layer_boundary_distances,
)
from belljar.evaluation.structures import StructureGroups
from tests import evaluation_synthetic as syn


@pytest.fixture(scope="module")
def groups() -> StructureGroups:
    return StructureGroups.from_structure_map(syn.synthetic_structure_map())


def _assert_plain(value: Any) -> None:
    """Only dicts, strings, None, and built-in ints and finite floats, all the way down."""
    if isinstance(value, dict):
        for key, item in value.items():
            assert type(key) is str
            _assert_plain(item)
    elif value is not None:
        assert type(value) in (float, int, str), type(value)


def _round_trip(as_dict: dict[str, Any]) -> None:
    _assert_plain(as_dict)
    assert json.loads(json.dumps(as_dict, allow_nan=False)) == as_dict


class TestSectionMeasures:
    def test_complete_section(self, groups: StructureGroups) -> None:
        result = section_measures(
            syn.cortex_tissue(), syn.cortex_labels(), syn.cortex_tissue_mask(), groups
        )
        as_dict = result.to_dict()
        assert None not in as_dict.values()
        _round_trip(as_dict)

    def test_none_entries(self, groups: StructureGroups) -> None:
        labels = np.where(syn.cortex_labels() > 0, syn.CAUDOPUTAMEN, 0).astype(np.uint32)
        as_dict = section_measures(
            syn.cortex_tissue(), labels, syn.cortex_tissue_mask(), groups
        ).to_dict()
        assert as_dict == {
            "outline": 1.0,
            "coverage": 1.0,
            "step": None,
            "l4_band": None,
            "l4_offset": None,
            "granule": None,
            "l23_l1": None,
            "variance_explained": pytest.approx(0.0, abs=1e-12),
            "edge_alignment": None,
        }
        _round_trip(as_dict)

    def test_nan_and_numpy_scalars_do_not_survive(self) -> None:
        result = SectionMeasures(
            outline=np.float64(0.5),
            coverage=np.float32(0.25),
            step=float("nan"),
            l4_band=float("inf"),
            l4_offset=None,
            granule=None,
            l23_l1=None,
            variance_explained=None,
            edge_alignment=None,
        )
        as_dict = result.to_dict()
        assert as_dict["outline"] == 0.5
        assert as_dict["coverage"] == 0.25
        assert as_dict["step"] is None
        assert as_dict["l4_band"] is None
        _round_trip(as_dict)


class TestLayer4Offset:
    def test_measured_offset(self, groups: StructureGroups) -> None:
        offset = layer4_offset(
            syn.cortex_tissue(), syn.cortex_labels(8), syn.cortex_tissue_mask(), groups
        )
        assert offset is not None
        as_dict = offset.to_dict()
        assert list(as_dict) == [
            "best_percent",
            "contrast_at_zero",
            "contrast_at_best",
            "thickness_px",
        ]
        assert as_dict["best_percent"] == offset.best_percent
        _round_trip(as_dict)

    def test_missing_contrast_at_zero(self) -> None:
        offset = Layer4Offset(
            best_percent=-3.0, contrast_at_zero=None, contrast_at_best=0.4, thickness_px=150.0
        )
        as_dict = offset.to_dict()
        assert as_dict["contrast_at_zero"] is None
        _round_trip(as_dict)


class TestLayerBoundaryDistances:
    def test_pixels(self, groups: StructureGroups) -> None:
        result = layer_boundary_distances(syn.cortex_labels(3), syn.cortex_labels(), groups)
        as_dict = result.to_dict()

        assert list(as_dict) == ["unit", "interfaces", "pooled", "mean_of_medians"]
        assert as_dict["unit"] == "px"
        assert list(as_dict["interfaces"]) == list(LAYER_INTERFACES)
        assert as_dict["interfaces"]["L4 | L5"] == {
            "median": 2.5,
            "mean": 2.5,
            "p95": 3.0,
            "within_50um": None,
        }
        assert as_dict["pooled"]["median"] == 2.5
        assert as_dict["mean_of_medians"] == 2.5
        _round_trip(as_dict)

    def test_micrometres(self, groups: StructureGroups) -> None:
        result = layer_boundary_distances(
            syn.cortex_labels(3), syn.cortex_labels(), groups, um_per_px=20.0
        )
        as_dict = result.to_dict()
        assert as_dict["unit"] == "um"
        assert as_dict["pooled"]["within_50um"] == 0.5
        _round_trip(as_dict)

    def test_nothing_measurable(self, groups: StructureGroups) -> None:
        blank = np.zeros((40, 40), dtype=np.uint32)
        as_dict = layer_boundary_distances(blank, blank, groups).to_dict()
        assert as_dict == {
            "unit": "px",
            "interfaces": {},
            "pooled": None,
            "mean_of_medians": None,
        }
        _round_trip(as_dict)

    def test_summary_alone(self) -> None:
        summary = DistanceSummary(
            median=np.float64(2.0),
            mean=2.5,
            p95=float("nan"),
            within_50um=None,
        )
        as_dict = summary.to_dict()
        assert as_dict == {"median": 2.0, "mean": 2.5, "p95": None, "within_50um": None}
        _round_trip(as_dict)
        nested = LayerBoundaryDistances(
            unit="px", interfaces={"L1 | L2/3": summary}, pooled=summary
        )
        _round_trip(nested.to_dict())


class TestPairedComparison:
    def test_tested_comparison(self) -> None:
        result = compare_paired([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], [0.0] * 6)
        as_dict = result.to_dict()
        assert as_dict == {
            "n": 6,
            "mean_a": 3.5,
            "mean_b": 0.0,
            "a_wins": 6,
            "p_value": pytest.approx(2 / 64),
            "difference_low": as_dict["difference_low"],
            "difference_high": as_dict["difference_high"],
        }
        # The mean of the six differences, 1 to 6, lies inside its interval.
        assert 1.0 < as_dict["difference_low"] < 3.5 < as_dict["difference_high"] < 6.0
        _round_trip(as_dict)

    def test_too_few_pairs_for_a_p_value(self) -> None:
        result = compare_paired([2.0, 3.0], [1.0, 1.0])
        assert result.p_value is None
        as_dict = result.to_dict()
        assert as_dict["p_value"] is None
        assert as_dict["mean_a"] == 2.5
        _round_trip(as_dict)

    def test_no_pairs(self) -> None:
        result = compare_paired([None, float("nan")], [1.0, 2.0])
        assert (result.mean_a, result.mean_b, result.p_value) == (None, None, None)
        assert result.to_dict() == {
            "n": 0,
            "mean_a": None,
            "mean_b": None,
            "a_wins": 0,
            "p_value": None,
            "difference_low": None,
            "difference_high": None,
        }
        _round_trip(result.to_dict())

    def test_numpy_integers_do_not_survive(self) -> None:
        result = PairedComparison(
            n=np.int64(3),
            mean_a=1.0,
            mean_b=2.0,
            a_wins=np.int32(1),
            p_value=None,
        )
        _round_trip(result.to_dict())

    def test_interval_that_is_not_finite_does_not_survive(self) -> None:
        untested = compare_paired([2.0, 3.0], [1.0, 1.0])
        not_finite = PairedComparison(
            n=6,
            mean_a=1.0,
            mean_b=2.0,
            a_wins=0,
            p_value=None,
            difference_low=np.float32("nan"),
            difference_high=np.float64(1.5),
        )

        assert untested.to_dict()["difference_low"] is None
        assert untested.to_dict()["difference_high"] is None
        assert not_finite.to_dict()["difference_low"] is None
        assert not_finite.to_dict()["difference_high"] == 1.5
        _round_trip(not_finite.to_dict())


def test_dice_table_is_json_safe(groups: StructureGroups) -> None:
    table = dice_per_structure(syn.cortex_labels(5), syn.cortex_labels(), groups)
    assert None in table.values()
    _round_trip(table)
