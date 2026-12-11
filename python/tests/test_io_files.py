"""Files beside the project: labels, detections, earlier pickles, settings, and whole writes."""

from __future__ import annotations

import json
import pickle
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest
import tifffile

from belljar.config import BelljarConfig
from belljar.detection.detector import detection_planes
from belljar.io.atomic import written_whole
from belljar.io.detection_files import encode_detections, read_detections
from belljar.io.formats import to_uint8_by_depth
from belljar.io.label_files import (
    LEFT_SIDE,
    RIGHT_SIDE,
    UNKNOWN_SIDE,
    LabelDescription,
    encode_label_file,
    read_label_description,
    read_labels,
    read_sides,
)
from belljar.io.restricted_pickle import ForbiddenPickle, load_restricted
from belljar.io.user_settings import (
    SCHEMA_VERSION,
    SETTINGS_FILE,
    NotASetting,
    UserSettings,
)
from belljar.types import DetectionResult

if TYPE_CHECKING:
    from pathlib import Path

# Structure ids of the 2022 Allen annotation; the last three do not fit a signed 32-bit integer.
REAL_IDS = [0, 1, 997, 312782546, 2147483647, 2147483648, 3000000000, 4294967295, 614454277]

DESCRIBED = LabelDescription(
    atlas_name="allen_ccfv3_2022_10um",
    atlas_version=None,
    source_width=1300,
    source_height=700,
    hemisphere="W",
    pixel_size_um=0.65,
)


def _labels(height: int = 700, width: int = 1300) -> np.ndarray:
    ids = np.array(REAL_IDS, dtype=np.uint32)
    return ids[np.random.default_rng(4).integers(0, len(ids), size=(height, width))]


def _written(tmp_path: Path, labels: np.ndarray, described: LabelDescription = DESCRIBED) -> Path:
    path = tmp_path / "Annotation_s1.tif"
    path.write_bytes(encode_label_file(labels, described))
    return path


class TestLabelFile:
    def test_ids_above_two_to_the_31_come_back_as_they_went_in(self, tmp_path: Path) -> None:
        labels = _labels()
        assert int(labels.max()) == 4294967295 and (labels > 2**31).any()

        read = read_labels(_written(tmp_path, labels))

        assert read.dtype == np.uint32
        np.testing.assert_array_equal(read, labels)

    @staticmethod
    def _sides(height: int = 700, width: int = 1300) -> np.ndarray:
        sides = np.full((height, width), LEFT_SIDE, np.uint8)
        sides[:, width // 2 :] = RIGHT_SIDE
        sides[:5] = UNKNOWN_SIDE
        return sides

    def test_sides_and_labels_are_read_back_as_they_were_written(self, tmp_path: Path) -> None:
        path = tmp_path / "Annotation_s1.tif"
        path.write_bytes(encode_label_file(_labels(), DESCRIBED, self._sides()))

        np.testing.assert_array_equal(read_labels(path), _labels())
        sides = read_sides(path)
        assert sides is not None and sides.dtype == np.uint8
        np.testing.assert_array_equal(sides, self._sides())

    def test_file_that_is_no_tiff_is_named(self, tmp_path: Path) -> None:
        (tmp_path / "Annotation_s1.tif").write_bytes(b"not a tiff at all")

        with pytest.raises(ValueError, match="Annotation_s1.tif could not be decoded as a label"):
            read_labels(tmp_path / "Annotation_s1.tif")
        with pytest.raises(ValueError, match="Annotation_s1.tif could not be read as a TIFF"):
            read_label_description(tmp_path / "Annotation_s1.tif")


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


class TestDetectionsFile:
    def test_every_channel_comes_back_as_it_went_in_also_one_without_a_cell(
        self, tmp_path: Path
    ) -> None:
        (tmp_path / "s1.json").write_bytes(encode_detections(FOUND))

        assert read_detections(tmp_path / "s1.json") == FOUND

    def test_file_that_is_no_json_is_named(self, tmp_path: Path) -> None:
        (tmp_path / "s1.json").write_bytes(b"\x80\x04\x95")

        with pytest.raises(ValueError, match="s1.json could not be read as JSON"):
            read_detections(tmp_path / "s1.json")


RAN: list[str] = []


def _run(what: str) -> str:
    RAN.append(what)
    return what


class Carrier:
    """Pickles as a call of `_run`, as a file made to run code does."""

    def __reduce__(self) -> tuple[Any, tuple[str]]:
        return (_run, ("carried",))


def _pickled(tmp_path: Path, value: Any, protocol: int = pickle.DEFAULT_PROTOCOL) -> Path:
    path = tmp_path / "held.pkl"
    path.write_bytes(pickle.dumps(value, protocol=protocol))
    return path


class TestEarlierPickle:
    @pytest.mark.parametrize("protocol", range(pickle.HIGHEST_PROTOCOL + 1))
    def test_arrays_come_back_as_they_went_in(self, tmp_path: Path, protocol: int) -> None:
        labels = np.array([[0, 997, 614454277], [4294967295, 1, 2147483648]], dtype=np.uint32)

        read = load_restricted(_pickled(tmp_path, labels, protocol))

        assert read.dtype == np.uint32
        np.testing.assert_array_equal(read, labels)

    def test_pickle_that_carries_a_call_is_refused_and_the_call_is_not_made(
        self, tmp_path: Path
    ) -> None:
        path = _pickled(tmp_path, Carrier())
        RAN.clear()
        assert pickle.loads(path.read_bytes()) == "carried" and RAN == ["carried"]
        RAN.clear()

        with pytest.raises(ForbiddenPickle, match=r"held\.pkl is a pickle that names .*_run"):
            load_restricted(path)

        assert RAN == []


@pytest.fixture
def home(tmp_path: Path) -> Path:
    return tmp_path / "home"


def _settings(home: Path, base: BelljarConfig | None = None) -> UserSettings:
    return UserSettings(home, base or BelljarConfig(home_dir=home))


def _write(home: Path, content: Any) -> bytes:
    home.mkdir(parents=True, exist_ok=True)
    raw = content if isinstance(content, bytes) else json.dumps(content).encode()
    (home / SETTINGS_FILE).write_bytes(raw)
    return raw


def _names(home: Path) -> list[str]:
    return sorted(path.name for path in home.iterdir())


def _file(home: Path) -> Any:
    return json.loads((home / SETTINGS_FILE).read_text(encoding="utf-8"))


class TestUserSettings:
    def test_home_without_a_file_has_no_settings_and_gets_none_by_being_read(
        self, home: Path
    ) -> None:
        settings = _settings(home)
        config = BelljarConfig(home_dir=home)

        assert (settings.status, settings.problem, settings.values) == ("missing", None, {})
        assert settings.applied(config) is config
        assert settings.path == home / SETTINGS_FILE
        assert not home.exists()

    def test_file_holds_only_what_was_set(self, home: Path) -> None:
        settings = _settings(home)

        settings.set({"align": {"torch_threads": 2}})
        settings.set({"detection": {"tile_size": 512}, "align": {"fetch_weights": False}})

        assert _file(home) == {
            "schema_version": SCHEMA_VERSION,
            "values": {
                "align": {"torch_threads": 2, "fetch_weights": False},
                "detection": {"tile_size": 512},
            },
        }
        assert settings.status == "ok"

    def test_values_are_read_back_and_laid_over_the_configuration(self, home: Path) -> None:
        _settings(home).set({"align": {"torch_threads": 2}})
        config = BelljarConfig(home_dir=home)

        settings = _settings(home)
        applied = settings.applied(config)

        assert settings.status == "ok"
        assert applied.align.torch_threads == 2
        assert applied.align.fetch_weights is config.align.fetch_weights
        assert applied.home_dir == home

    @pytest.mark.parametrize(
        ("values", "named"),
        [
            ({"align": {"nonsense": 1}}, "align.nonsense"),
            ({"align": {"torch_threads": "many"}}, "align.torch_threads"),
            ({"home_dir": "/elsewhere"}, "home_dir"),
        ],
    )
    def test_what_is_no_setting_is_refused_by_name_and_nothing_is_written(
        self, home: Path, values: dict[str, Any], named: str
    ) -> None:
        settings = _settings(home)

        with pytest.raises(NotASetting) as refused:
            settings.set({"detection": {"tile_size": 512}, **values})

        assert any(problem.startswith(f"{named}: ") for problem in refused.value.problems)
        assert settings.values == {}
        assert not (home / SETTINGS_FILE).exists()

    @pytest.mark.parametrize(
        ("content", "status"),
        [
            (b"{", "malformed"),
            ({"schema_version": 2, "values": {"align": {"torch_threads": 2}}}, "newer_version"),
        ],
    )
    def test_defaults_are_used_and_the_file_is_left_as_it_is(
        self, home: Path, content: Any, status: str
    ) -> None:
        raw = _write(home, content)
        config = BelljarConfig(home_dir=home)

        settings = _settings(home)

        assert settings.status == status
        assert settings.problem is not None
        assert settings.problem.endswith("The defaults are used in their place.")
        assert settings.values == {}
        assert settings.applied(config) is config
        assert (home / SETTINGS_FILE).read_bytes() == raw
        assert _names(home) == [SETTINGS_FILE]

    def test_name_of_the_atlas_that_is_no_setting_is_read_as_absent(self, home: Path) -> None:
        _write(
            home,
            {
                "schema_version": SCHEMA_VERSION,
                "values": {"atlas": {"use_legacy": True}, "align": {"torch_threads": 2}},
            },
        )

        settings = _settings(home)

        assert (settings.status, settings.problem) == ("ok", None)
        assert settings.values == {"align": {"torch_threads": 2}}


def test_file_is_in_place_once_the_block_has_ended(tmp_path: Path) -> None:
    path = tmp_path / "s1.json"

    with written_whole(path) as part:
        part.write_text("{}")
        assert _names(tmp_path) == ["s1.json.part"]

    assert _names(tmp_path) == ["s1.json"]
    assert path.read_text() == "{}"


def test_image_is_brought_to_eight_bits_by_its_depth() -> None:
    assert to_uint8_by_depth(np.array([[0, 256, 65535]], dtype=np.uint16)).tolist() == [[0, 1, 255]]
    assert to_uint8_by_depth(np.array([[0.0, 0.5, 1.0]], dtype=np.float32)).tolist() == [
        [0, 127, 255]
    ]
    assert to_uint8_by_depth(np.array([[3, 200]], dtype=np.uint8)).tolist() == [[3, 200]]


def test_cells_are_detected_on_each_plane_of_a_tiff_of_three_dimensions(tmp_path: Path) -> None:
    planes = np.arange(2 * 4 * 6, dtype=np.uint16).reshape(2, 4, 6)
    tifffile.imwrite(tmp_path / "two.tif", planes)
    tifffile.imwrite(tmp_path / "one.tif", planes[0])

    two = detection_planes(tmp_path / "two.tif")

    assert len(two) == 2 and np.array_equal(two[1], planes[1])
    assert [plane.shape for plane in detection_planes(tmp_path / "one.tif")] == [(4, 6)]
