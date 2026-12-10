"""The detections file of an image: what it holds and what it refuses."""

from __future__ import annotations

import json
import pickle
import time
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest

from belljar.io import detection_files
from belljar.io.detection_files import (
    encode_detections,
    read_detection_pickle,
    read_detections,
)
from belljar.types import DetectionResult

if TYPE_CHECKING:
    from pathlib import Path

FOUND = [
    DetectionResult(
        boxes=[[1.25, 2.0, 3.5, 4.0], [0.1, 1e-9, 0.30000000000000004, 0.2]],
        scores=[0.9, 1 / 3],
        image_width=12000,
        image_height=9000,
        channel_index=0,
        model_name="cells v3",
        confidence_threshold=0.25,
        eccentricity_filter_version=1,
    ),
    DetectionResult([], [], 12000, 9000, channel_index=1),
]


def _written(tmp_path: Path, stated: Any) -> Path:
    path = tmp_path / "s1.json"
    path.write_text(json.dumps(stated), encoding="utf-8")
    return path


def _stated() -> dict[str, Any]:
    return json.loads(encode_detections(FOUND))


class TestFile:
    def test_every_channel_comes_back_as_it_went_in_also_one_without_a_cell(
        self, tmp_path: Path
    ) -> None:
        (tmp_path / "s1.json").write_bytes(encode_detections(FOUND))

        assert read_detections(tmp_path / "s1.json") == FOUND

    def test_file_is_json_that_states_its_format_and_one_entry_per_channel(self) -> None:
        stated = _stated()

        assert sorted(stated) == ["channels", "format", "schema"]
        assert (stated["format"], stated["schema"]) == ("belljar-detections", 1)
        assert stated["channels"][1] == {
            "channel_index": 1,
            "image_width": 12000,
            "image_height": 9000,
            "model_name": "",
            "confidence_threshold": 0.0,
            "eccentricity_filter_version": 0,
            "boxes": [],
            "scores": [],
        }

    def test_numbers_of_numpy_are_written_as_plain_ones(self) -> None:
        found = DetectionResult(
            boxes=[[np.float32(1.5), np.float64(2), np.int64(3), 4]],
            scores=[np.float32(0.5)],
            image_width=np.int64(40),
            image_height=30,
        )

        (channel,) = json.loads(encode_detections([found]))["channels"]

        assert channel["boxes"] == [[1.5, 2.0, 3.0, 4.0]]
        assert (channel["scores"], channel["image_width"]) == ([0.5], 40)

    @pytest.mark.parametrize(
        "found",
        [
            DetectionResult([[1, 2, 3, 4]], [], 10, 20),
            DetectionResult([[1, 2, 3]], [0.5], 10, 20),
            DetectionResult([[1, 2, 3, float("nan")]], [0.5], 10, 20),
            DetectionResult([[1, 2, 3, 4]], [float("inf")], 10, 20),
        ],
        ids=["no score", "three edges", "nan", "infinite"],
    )
    def test_detections_that_do_not_fit_are_not_written(self, found: DetectionResult) -> None:
        with pytest.raises(ValueError, match="the detections holds a channel"):
            encode_detections([found])


class TestRefusal:
    def test_json_from_elsewhere_is_no_detections_file(self, tmp_path: Path) -> None:
        for stated in ({"schema": 2, "section": "s1"}, [1, 2], "text"):
            with pytest.raises(ValueError, match="s1.json is not a detections file"):
                read_detections(_written(tmp_path, stated))

    def test_file_that_is_no_json_is_named(self, tmp_path: Path) -> None:
        (tmp_path / "s1.json").write_bytes(b"\x80\x04\x95")

        with pytest.raises(ValueError, match="s1.json could not be read as JSON"):
            read_detections(tmp_path / "s1.json")

    def test_newer_schema_is_refused_by_its_number(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError, match="of schema 2; this version reads schema 1"):
            read_detections(_written(tmp_path, {**_stated(), "schema": 2}))

    @pytest.mark.parametrize(
        ("key", "value", "said"),
        [
            ("boxes", [[1, 2, 3], [1, 2, 3, 4]], "four edges"),
            ("scores", [], "2 boxes and 0 scores"),
            ("image_width", "wide", "no whole number"),
            ("image_width", 12000.5, "no whole number"),
            ("boxes", [[1, 2, 3, "4"], [1, 2, 3, 4]], "no number"),
            ("scores", [True, 0.5], "no number"),
            ("boxes", {"0": [1, 2, 3, 4]}, "no list"),
            ("boxes", [[1, 2, 3, 4], 5], "four edges"),
            ("boxes", [[1, 2, 3, 4], "abcd"], "four edges"),
            ("scores", "ab", "no list"),
            ("image_width", 0, "1 to 1000000"),
            ("image_height", -9000, "1 to 1000000"),
            ("image_width", 1_000_001, "1 to 1000000"),
            ("image_height", 10**400, "1 to 1000000"),
            ("image_width", True, "no whole number"),
            ("boxes", [[3, 2, 1, 4], [1, 2, 3, 4]], "edges the wrong way round"),
            ("boxes", [[1, 4, 3, 2], [1, 2, 3, 4]], "edges the wrong way round"),
            ("confidence_threshold", "0.25", "no number"),
            ("model_name", 5, "the name of the model is no text"),
            ("model_name", ["cells", "v3"], "the name of the model is no text"),
            ("model_name", None, "the name of the model is no text"),
            ("model_name", "v" * 201, "the name of the model is no text"),
            ("eccentricity_filter_version", "1", "no whole number"),
            ("channel_index", None, "no whole number"),
            ("image_width", [12000], "a list is no whole number"),
            ("channel_index", 0.5, "no whole number"),
        ],
    )
    def test_channel_that_does_not_fit_is_refused(
        self, tmp_path: Path, key: str, value: Any, said: str
    ) -> None:
        stated = _stated()
        stated["channels"][0][key] = value

        with pytest.raises(ValueError, match=said):
            read_detections(_written(tmp_path, stated))

    def test_channel_without_a_key_is_refused(self, tmp_path: Path) -> None:
        stated = _stated()
        del stated["channels"][0]["image_height"]

        with pytest.raises(ValueError, match="s1.json holds a channel without 'image_height'"):
            read_detections(_written(tmp_path, stated))

    @pytest.mark.parametrize("number", ["1e999", "-1e999", "NaN", "Infinity", str(10**400)])
    def test_number_too_large_or_not_one_is_refused_as_any_other_value(
        self, tmp_path: Path, number: str
    ) -> None:
        text = json.dumps(_stated()).replace("1.25", number, 1)
        assert number in text
        (tmp_path / "s1.json").write_text(text, encoding="utf-8")

        with pytest.raises(ValueError, match="s1.json holds a channel that is not the detections"):
            read_detections(tmp_path / "s1.json")

    def test_file_nested_too_deep_to_read_is_refused_as_no_json(self, tmp_path: Path) -> None:
        (tmp_path / "s1.json").write_text("[" * 200_000 + "]" * 200_000, encoding="utf-8")

        with pytest.raises(ValueError, match="s1.json could not be read as JSON"):
            read_detections(tmp_path / "s1.json")

    def test_file_that_is_no_text_is_refused_as_no_json(self, tmp_path: Path) -> None:
        (tmp_path / "s1.json").write_bytes(b"\xff\xfe\x00{")

        with pytest.raises(ValueError, match="s1.json could not be read as JSON"):
            read_detections(tmp_path / "s1.json")

    def test_shape_of_a_channel_is_checked_before_any_of_its_numbers(self, tmp_path: Path) -> None:
        stated = _stated()
        stated["channels"][0]["boxes"] = [["not a number", 2, 3, 4]] * 3
        stated["channels"][0]["scores"] = [0.5]

        with pytest.raises(ValueError, match="3 boxes and 1 scores"):
            read_detections(_written(tmp_path, stated))

    def test_more_cells_than_a_channel_may_hold_are_refused_by_their_number(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(detection_files, "_MAX_CELLS", 1)

        with pytest.raises(ValueError, match="2 boxes, where at most 1 are read"):
            read_detections(_written(tmp_path, _stated()))

    def test_more_channels_than_a_file_may_hold_are_refused(self, tmp_path: Path) -> None:
        stated = _stated()
        stated["channels"] = [stated["channels"][1]] * 65

        with pytest.raises(ValueError, match="more than 64 channels"):
            read_detections(_written(tmp_path, stated))

    def test_file_larger_than_a_detections_file_may_be_is_refused_unread(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        path = _written(tmp_path, _stated())
        monkeypatch.setattr(detection_files, "_MAX_FILE_BYTES", path.stat().st_size - 1)

        def refuse(*args: object, **kwargs: object) -> str:
            raise AssertionError("the file was read")

        monkeypatch.setattr(type(path), "read_text", refuse)

        with pytest.raises(ValueError, match="a detections file is at most"):
            read_detections(path)


class TestBoxes:
    def test_box_partly_or_wholly_off_the_image_is_kept_as_it_is(self, tmp_path: Path) -> None:
        boxes = [[-5.0, -5.0, 3.0, 3.0], [11990.0, 8990.0, 12010.0, 9010.0], [2e4, 2e4, 3e4, 3e4]]
        found = DetectionResult(boxes, [0.5, 0.5, 0.5], 12000, 9000)
        (tmp_path / "s1.json").write_bytes(encode_detections([found]))

        (read,) = read_detections(tmp_path / "s1.json")

        assert read.boxes == boxes

    def test_box_without_width_or_height_is_kept(self, tmp_path: Path) -> None:
        found = DetectionResult([[4.0, 4.0, 4.0, 4.0]], [0.5], 12000, 9000)
        (tmp_path / "s1.json").write_bytes(encode_detections([found]))

        assert read_detections(tmp_path / "s1.json")[0].boxes == [[4.0, 4.0, 4.0, 4.0]]

    def test_box_stated_the_wrong_way_round_is_not_written(self) -> None:
        with pytest.raises(ValueError, match="edges the wrong way round"):
            encode_detections([DetectionResult([[3.0, 2.0, 1.0, 4.0]], [0.5], 12000, 9000)])


class TestPickledRecords:
    ALLOWED = ("belljar.types", "DetectionResult")

    @staticmethod
    def _record(tmp_path: Path, **state: object) -> Path:
        """A pickle of one channel made without ``__init__``, holding the attributes given."""
        found = DetectionResult.__new__(DetectionResult)
        found.__dict__.update(state)
        path = tmp_path / "s1.pkl"
        path.write_bytes(pickle.dumps([found]))
        return path

    def test_name_that_is_a_list_reached_by_many_paths_is_refused_without_laying_it_out(
        self, tmp_path: Path
    ) -> None:
        shared: list[object] = []
        for _ in range(40):
            shared = [shared, shared]
        path = self._record(
            tmp_path, boxes=[], scores=[], image_width=10, image_height=10, model_name=shared
        )
        started = time.perf_counter()

        with pytest.raises(ValueError, match="the name of the model is no text"):
            read_detection_pickle(path)

        assert time.perf_counter() - started < 0.5

    def test_record_of_a_version_with_fewer_fields_is_read_at_their_defaults(
        self, tmp_path: Path
    ) -> None:
        path = self._record(
            tmp_path, boxes=[[1, 2, 3, 4]], scores=[0.5], image_width=10, image_height=20
        )

        (read,) = read_detection_pickle(path)

        assert read == DetectionResult([[1.0, 2.0, 3.0, 4.0]], [0.5], 10, 20)

    def test_record_without_the_size_of_its_image_is_refused(self, tmp_path: Path) -> None:
        path = self._record(tmp_path, boxes=[], scores=[])

        with pytest.raises(ValueError, match="s1.pkl holds a channel without 'image_width'"):
            read_detection_pickle(path)

    @pytest.mark.parametrize(
        "state",
        [
            {"image_width": "10"},
            {"image_width": 10.0},
            {"scores": (0.5,)},
            {"boxes": [[1, 2, 3, [4]]]},
            {"confidence_threshold": [0.25]},
            {"channel_index": {"0": 0}},
        ],
        ids=str,
    )
    def test_attribute_of_another_type_than_its_field_is_refused(
        self, tmp_path: Path, state: dict[str, object]
    ) -> None:
        whole = {"boxes": [[1, 2, 3, 4]], "scores": [0.5], "image_width": 10, "image_height": 20}

        with pytest.raises(ValueError, match="s1.pkl holds a channel that is not the detections"):
            read_detection_pickle(self._record(tmp_path, **{**whole, **state}))
