"""The detections file of an image: what it holds and what it refuses."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest

from belljar.io.detection_files import encode_detections, read_detections
from belljar.types import DetectionResult

if TYPE_CHECKING:
    from pathlib import Path

FOUND = [
    DetectionResult(
        boxes=[[1.25, 2.0, 3.5, 4.0], [0.1, 0.2, 0.30000000000000004, 1e-9]],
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
            ("boxes", [[1, 2, 3]], "four edges"),
            ("scores", [], "2 boxes and 0 scores"),
            ("image_width", "wide", "no whole number"),
            ("image_width", 12000.5, "no whole number"),
            ("boxes", [[1, 2, 3, "4"], [1, 2, 3, 4]], "no number"),
            ("scores", [True, 0.5], "no number"),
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
