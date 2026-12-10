"""Tests for typed pipeline step parameters."""

import json
import pickle
import sys
from dataclasses import dataclass
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest
from pydantic import ValidationError

from belljar.atlas.provider import AtlasProvider
from belljar.config import BelljarConfig, RegistrationConfig
from belljar.io.project import migrate_pickle_alignment
from belljar.pipeline.count import CountStep
from belljar.pipeline.params import (
    AlignParams,
    CollateParams,
    CountParams,
    DetectParams,
    EstimateParams,
    MaxProjectionParams,
    SharpenParams,
)
from belljar.types import ADULT_POSITION_ATLAS, PositionAtlas, SliceAlignment


@dataclass
class AtlasSlice:
    """What the desktop app pickles for one section of an alignment."""

    section_name: str
    ap_position: int
    x_angle: float
    y_angle: float
    region: str = "A"
    hemisphere: str = "W"


class TestParamsModels:
    def test_count_params_from_json_yields_paths(self) -> None:
        payload = json.dumps(
            {
                "predictions_dir": "/p",
                "annotations_dir": "/a",
                "output_dir": "/o",
                "pixel_size_um": 0.65,
            }
        )
        params = CountParams(**json.loads(payload))
        assert params.predictions_dir == Path("/p")
        assert params.annotations_dir == Path("/a")
        assert params.output_dir == Path("/o")
        assert params.include_layers is False

    def test_missing_field_names_the_field(self) -> None:
        with pytest.raises(ValidationError) as excinfo:
            CountParams(predictions_dir="/p", output_dir="/o", pixel_size_um=0.65)
        assert "annotations_dir" in str(excinfo.value)

    @pytest.mark.parametrize(
        "cls,kwargs",
        [
            (MaxProjectionParams, {"input_dir": "/i", "output_dir": "/o"}),
            (SharpenParams, {"input_dir": "/i", "output_dir": "/o"}),
            (EstimateParams, {"input_dir": "/i", "output_dir": "/o"}),
            (AlignParams, {"input_dir": "/i", "output_dir": "/o", "alignments": []}),
            (DetectParams, {"input_dir": "/i", "output_dir": "/o", "model_path": "/m"}),
            (
                CountParams,
                {
                    "predictions_dir": "/p",
                    "annotations_dir": "/a",
                    "output_dir": "/o",
                    "pixel_size_um": 0.65,
                },
            ),
            (CollateParams, {"input_csv": "/c", "output_dir": "/o"}),
        ],
    )
    def test_extra_fields_rejected(self, cls, kwargs) -> None:
        with pytest.raises(ValidationError) as excinfo:
            cls(**kwargs, structure_map={})
        assert "structure_map" in str(excinfo.value)

    def test_align_alignments_become_slice_alignments(self) -> None:
        params = AlignParams(
            input_dir="/i",
            output_dir="/o",
            alignments=[
                {
                    "section_name": "s0",
                    "ap_position": 10,
                    "x_angle": 0.0,
                    "y_angle": 0.0,
                    "anchoring_vectors": {"ox": 1.0},
                }
            ],
        )
        assert params.alignments[0].section_name == "s0"
        assert isinstance(params.alignments[0].ap_position, float)


class TestConfigRejectsUnknownKeys:
    def test_registration_rejects_stale_key(self) -> None:
        with pytest.raises(ValidationError) as excinfo:
            RegistrationConfig(rigid_learning_rate=1.0)
        assert "rigid_learning_rate" in str(excinfo.value)

    def test_top_level_rejects_unknown_key(self) -> None:
        with pytest.raises(ValidationError):
            BelljarConfig.model_validate({"nonsense": 1})

    def test_roundtrip_still_loads(self, tmp_path) -> None:
        config = BelljarConfig()
        config.save(tmp_path / "c.json")
        assert BelljarConfig.load(tmp_path / "c.json") == config


def _provider_with_structures(structures: dict) -> AtlasProvider:
    atlas = MagicMock()
    atlas.structures = structures
    provider = AtlasProvider("test_atlas")
    provider._atlas = atlas
    return provider


class TestProviderStructureMap:
    def test_keys_are_plain_ints(self) -> None:
        provider = _provider_with_structures(
            {
                np.uint32(7): {
                    "name": "Region",
                    "acronym": "R",
                    "rgb_triplet": [1, 2, 3],
                    "structure_id_path": [997, 7],
                }
            }
        )
        keys = list(provider.structure_map)
        assert all(type(k) is int for k in keys)
        assert provider.structure_map[7]["acronym"] == "R"
        assert provider.structure_map[0]["acronym"] == "LIW"


def _detections(tmp_path: Path) -> Path:
    import pickle

    from belljar.types import DetectionResult

    pred_dir = tmp_path / "pred"
    pred_dir.mkdir()
    result = DetectionResult(
        boxes=[[2.0, 2.0, 6.0, 6.0], [30.0, 30.0, 34.0, 34.0]],
        scores=[0.9, 0.9],
        image_width=40,
        image_height=40,
    )
    with open(pred_dir / "s01.pkl", "wb") as f:
        pickle.dump([result], f)
    return pred_dir


class TestCountUsesProviderStructureMap:
    def test_counts_with_structure_map_from_provider(self, tmp_path) -> None:
        from belljar.pipeline.progress import NoProgress

        pred_dir = _detections(tmp_path)
        ann_dir = tmp_path / "ann"
        ann_dir.mkdir()
        annotation = np.zeros((40, 40), dtype=np.uint32)
        annotation[:20] = 5
        annotation[20:] = 6
        np.save(ann_dir / "s01.npy", annotation)

        provider = _provider_with_structures(
            {
                5: {"name": "Top", "acronym": "TOP", "structure_id_path": [997, 5]},
                6: {"name": "Bottom", "acronym": "BOT", "structure_id_path": [997, 6]},
            }
        )
        step = CountStep(BelljarConfig(), atlas_provider=provider)
        params = CountParams(
            predictions_dir=pred_dir,
            annotations_dir=ann_dir,
            output_dir=tmp_path / "out",
            pixel_size_um=0.65,
        )
        result = step.run(NoProgress(), params)

        assert result.success, result.errors
        assert result.metrics["total_detections_assigned"] == 2
        csv_text = (tmp_path / "out" / "count_results.csv").read_text()
        assert "TOP,Top" in csv_text
        assert "BOT,Bottom" in csv_text


class TestAlignPixelSize:
    BASE = {"input_dir": "/i", "output_dir": "/o", "alignments": []}

    def test_pixel_size_need_not_be_given(self) -> None:
        assert AlignParams.model_validate(self.BASE).pixel_size_um is None

    @pytest.mark.parametrize("size", [0, -0.65, float("nan"), float("inf")])
    def test_pixel_size_that_is_no_length_is_refused(self, size: float) -> None:
        with pytest.raises(ValidationError, match="pixel_size_um"):
            AlignParams.model_validate({**self.BASE, "pixel_size_um": size})


class TestPositionsAtlas:
    BASE = {"input_dir": "/i", "output_dir": "/o", "alignments": []}

    def test_alignments_need_not_name_an_atlas(self) -> None:
        assert AlignParams.model_validate(self.BASE).positions_atlas is None

    def test_adult_atlas_of_the_estimator_is_the_2022_annotation(self) -> None:
        assert PositionAtlas("allen_ccfv3_2022_10um", 1320, 1, 1319) == ADULT_POSITION_ATLAS

    def test_alignments_name_the_atlas_of_their_positions_and_where_its_brain_lies(self) -> None:
        stated = {
            "name": "demba_allen_seg_dev_mouse_p4_20um",
            "planes": 705,
            "first_plane": 69,
            "last_plane": 575,
        }

        params = AlignParams.model_validate({**self.BASE, "positions_atlas": stated})

        assert params.positions_atlas == PositionAtlas(
            "demba_allen_seg_dev_mouse_p4_20um", 705, 69, 575
        )

    def test_atlas_without_the_ends_of_its_brain_is_read_with_those_of_the_adult_one(self) -> None:
        stated = {"name": "allen_mouse_10um", "planes": 1320}

        params = AlignParams.model_validate({**self.BASE, "positions_atlas": stated})

        assert params.positions_atlas == PositionAtlas("allen_mouse_10um", 1320, 1, 1319)

    @pytest.mark.parametrize(
        "stated",
        [
            {"name": "some_atlas"},
            {"planes": 705},
            {"name": "", "planes": 1320},
            {"name": "some_atlas", "planes": 0},
            {"name": "some_atlas", "planes": 1320, "resolution": 20},
            {"name": "some_atlas", "planes": 705},
            {"name": "some_atlas", "planes": 705, "first_plane": 600, "last_plane": 100},
            {"name": "some_atlas", "planes": 705, "first_plane": 100, "last_plane": 100},
            {"name": "some_atlas", "planes": 705, "first_plane": -1, "last_plane": 100},
            {"name": "some_atlas", "planes": 705, "first_plane": 0, "last_plane": 705},
            "some_atlas",
        ],
        ids=[
            "no planes",
            "no name",
            "empty name",
            "no plane at all",
            "unknown field",
            "adult brain that does not fit",
            "ends out of order",
            "brain of one plane",
            "front before the volume",
            "back behind the volume",
            "a name",
        ],
    )
    def test_atlas_that_cannot_be_the_atlas_of_positions_is_refused(self, stated: object) -> None:
        with pytest.raises(ValidationError):
            AlignParams.model_validate({**self.BASE, "positions_atlas": stated})

    def test_position_keeps_its_share_of_the_way_through_the_brain(self) -> None:
        adult = PositionAtlas("allen_ccfv3_2022_10um", 1320, 1, 1319)
        young = PositionAtlas("demba_allen_seg_dev_mouse_p4_20um", 705, 69, 575)

        assert adult.plane_in(young, 1.0) == 69.0
        assert adult.plane_in(young, 660.0) == 322.0
        assert adult.plane_in(young, 1319.0) == 575.0
        assert young.plane_in(adult, 322.0) == 660.0

    def test_position_off_the_brain_is_carried_on_and_held_inside_the_volume(self) -> None:
        source = PositionAtlas("source", 100, 10, 90)
        target = PositionAtlas("target", 50, 5, 45)

        assert source.plane_in(target, 0.0) == 0.0
        assert source.plane_in(target, 99.0) == 49.0
        assert source.plane_in(target, 94.0) == 47.0
        assert source.plane_in(target, -40.0) == 0.0
        assert source.plane_in(target, 400.0) == 49.0

    def test_position_in_its_own_atlas_is_left_as_it_is(self) -> None:
        adult = PositionAtlas("allen_ccfv3_2022_10um", 1320, 1, 1319)

        assert adult.lies_as(PositionAtlas("allen_ccfv3_2022_10um", 1320, 1, 1319))
        assert adult.plane_in(adult, 431.7) == 431.7

    @pytest.mark.parametrize(
        "other",
        [
            PositionAtlas("allen_ccfv3_2022_10um", 1320, 40, 1300),
            PositionAtlas("allen_ccfv3_2022_10um", 705, 1, 700),
        ],
        ids=["another extent", "other planes"],
    )
    def test_two_atlases_of_one_name_that_differ_contradict_each_other(
        self, other: PositionAtlas
    ) -> None:
        adult = PositionAtlas("allen_ccfv3_2022_10um", 1320, 1, 1319)

        with pytest.raises(ValueError, match="both called allen_ccfv3_2022_10um"):
            adult.lies_as(other)
        with pytest.raises(ValueError, match="both called allen_ccfv3_2022_10um"):
            other.lies_as(adult)

    def test_atlas_of_another_name_with_its_brain_between_the_same_planes_is_the_same_place(
        self,
    ) -> None:
        adult = PositionAtlas("allen_ccfv3_2022_10um", 1320, 1, 1319)

        assert adult.lies_as(PositionAtlas("allen_mouse_10um", 1320, 1, 1319))
        assert adult.plane_in(PositionAtlas("allen_mouse_10um", 1320, 1, 1319), 431.7) == 431.7
        assert not adult.lies_as(PositionAtlas("allen_mouse_10um", 1320, 0, 1319))
        assert not adult.lies_as(PositionAtlas("allen_mouse_10um", 1321, 1, 1319))


class TestSliceAlignmentRows:
    def test_estimate_row_fields_are_typed(self) -> None:
        params = AlignParams.model_validate(
            {
                "input_dir": "/i",
                "output_dir": "/o",
                "alignments": [
                    {
                        "section_name": "s0",
                        "ap_position": 10,
                        "x_angle": 0.0,
                        "y_angle": 0.0,
                        "anchoring_vectors": {"ox": 1.0, "oy": 0.0},
                        "uncertainty": [0.1] * 9,
                    }
                ],
            }
        )
        row = params.alignments[0]
        assert row.anchoring_vectors == {"ox": 1.0, "oy": 0.0}
        assert row.uncertainty == [0.1] * 9

    def test_row_without_a_tilt_model_is_stated_in_the_rotation_model(self) -> None:
        row = {"section_name": "s0", "ap_position": 10, "x_angle": 1.0, "y_angle": 2.0}

        params = AlignParams.model_validate(
            {"input_dir": "/i", "output_dir": "/o", "alignments": [row]}
        )

        assert params.alignments[0].tilt_model == "rotation"
        assert SliceAlignment("s0", 10.0, 1.0, 2.0).tilt_model == "rotation"

    def test_row_can_name_the_linear_tilt_model(self) -> None:
        row = {
            "section_name": "s0",
            "ap_position": 10,
            "x_angle": 1.0,
            "y_angle": 2.0,
            "tilt_model": "linear",
        }

        params = AlignParams.model_validate(
            {"input_dir": "/i", "output_dir": "/o", "alignments": [row]}
        )

        assert params.alignments[0].tilt_model == "linear"

    def test_unknown_tilt_model_is_rejected(self) -> None:
        row = {
            "section_name": "s0",
            "ap_position": 10,
            "x_angle": 1.0,
            "y_angle": 2.0,
            "tilt_model": "sheared",
        }

        with pytest.raises(ValidationError, match="'rotation' or 'linear'"):
            AlignParams.model_validate(
                {"input_dir": "/i", "output_dir": "/o", "alignments": [row]}
            )

    def test_alignment_migrated_from_the_desktop_app_is_stated_in_the_linear_model(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # The desktop app pickled its slices from a script run directly.
        monkeypatch.setattr(AtlasSlice, "__module__", "__main__")
        monkeypatch.setattr(sys.modules["__main__"], "AtlasSlice", AtlasSlice, raising=False)
        pickled = tmp_path / "alignment.pkl"
        with open(pickled, "wb") as file:
            pickle.dump({"s0.png": AtlasSlice("s0.png", 713, -0.05, 0.0, "C", "L")}, file)

        migrated = migrate_pickle_alignment(pickled)

        assert migrated == {
            "s0.png": SliceAlignment(
                "s0.png", 713.0, -0.05, 0.0, region="C", hemisphere="L", tilt_model="linear"
            )
        }

    def test_misspelled_key_is_rejected(self) -> None:
        with pytest.raises(ValidationError) as excinfo:
            AlignParams.model_validate(
                {
                    "input_dir": "/i",
                    "output_dir": "/o",
                    "alignments": [
                        {
                            "section_name": "s0",
                            "ap_position": 10,
                            "x_angle": 0.0,
                            "y_angle": 0.0,
                            "linkd": False,
                        }
                    ],
                }
            )
        assert "linkd" in str(excinfo.value)
