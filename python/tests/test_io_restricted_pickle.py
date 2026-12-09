"""The reader of earlier pickles: what it reads, and that it runs nothing a file names."""

from __future__ import annotations

import pickle
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest

from belljar.io.detection_files import read_detection_pickle
from belljar.io.restricted_pickle import ForbiddenPickle, load_restricted
from belljar.types import DetectionResult

if TYPE_CHECKING:
    from pathlib import Path

RAN: list[str] = []


def _run(what: str) -> str:
    RAN.append(what)
    return what


class Carrier:
    """Pickles as a call of :func:`_run`, as a file made to run code does."""

    def __reduce__(self) -> tuple[Any, tuple[str]]:
        return (_run, ("carried",))


def _pickled(tmp_path: Path, value: Any, protocol: int = pickle.DEFAULT_PROTOCOL) -> Path:
    path = tmp_path / "held.pkl"
    path.write_bytes(pickle.dumps(value, protocol=protocol))
    return path


class TestPlainValues:
    @pytest.mark.parametrize("protocol", range(pickle.HIGHEST_PROTOCOL + 1))
    def test_arrays_come_back_as_they_went_in(self, tmp_path: Path, protocol: int) -> None:
        labels = np.array([[0, 997, 614454277], [4294967295, 1, 2147483648]], dtype=np.uint32)

        read = load_restricted(_pickled(tmp_path, labels, protocol))

        assert read.dtype == np.uint32
        np.testing.assert_array_equal(read, labels)

    def test_lists_tables_numbers_and_text_are_read(self, tmp_path: Path) -> None:
        held = {"boxes": [[1.5, 2, 3, 4]], "size": (10, 20), "name": "s1", "score": np.float32(0.5)}

        assert load_restricted(_pickled(tmp_path, held)) == held

    def test_file_that_is_no_pickle_is_refused(self, tmp_path: Path) -> None:
        (tmp_path / "held.pkl").write_bytes(b"not a pickle")

        with pytest.raises(ForbiddenPickle, match="held.pkl could not be read as a pickle"):
            load_restricted(tmp_path / "held.pkl")


class TestRefusal:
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

    def test_call_hidden_inside_an_array_or_a_list_is_refused(self, tmp_path: Path) -> None:
        hidden = np.empty(2, dtype=object)
        hidden[0] = Carrier()
        RAN.clear()

        for value in (hidden, [1, {"deep": [Carrier()]}]):
            with pytest.raises(ForbiddenPickle):
                load_restricted(_pickled(tmp_path, value))

        assert RAN == []

    @pytest.mark.parametrize(
        "payload",
        [
            b"cos\nsystem\n(S'echo ran'\ntR.",
            b"cbuiltins\neval\n(S'1+1'\ntR.",
            b"cbuiltins\ngetattr\n.",
            b"csubprocess\nPopen\n.",
        ],
        ids=["os.system", "eval", "getattr", "subprocess"],
    )
    def test_names_of_the_standard_library_are_refused(
        self, tmp_path: Path, payload: bytes
    ) -> None:
        (tmp_path / "held.pkl").write_bytes(payload)

        with pytest.raises(ForbiddenPickle, match="which is not read"):
            load_restricted(tmp_path / "held.pkl")

    def test_class_is_read_only_where_the_caller_names_it(self, tmp_path: Path) -> None:
        path = _pickled(tmp_path, [DetectionResult([[1, 2, 3, 4]], [0.5], 10, 20)])

        with pytest.raises(ForbiddenPickle, match="belljar.types.DetectionResult"):
            load_restricted(path)

        (read,) = load_restricted(path, {("belljar.types", "DetectionResult"): DetectionResult})
        assert read == DetectionResult([[1, 2, 3, 4]], [0.5], 10, 20)


class TestDetectionPickle:
    def test_detections_an_earlier_version_pickled_are_read(self, tmp_path: Path) -> None:
        found = [
            DetectionResult(
                boxes=[[1.0, 2.0, 3.0, 4.0], [5.5, 6.5, 7.5, 8.5]],
                scores=[0.9, 0.4],
                image_width=40,
                image_height=30,
                channel_index=1,
                model_name="cells",
                confidence_threshold=0.25,
                eccentricity_filter_version=1,
            ),
            DetectionResult([], [], 40, 30, channel_index=2),
        ]

        assert read_detection_pickle(_pickled(tmp_path, found)) == found

    def test_numbers_numpy_left_in_a_pickle_become_plain_ones(self, tmp_path: Path) -> None:
        found = DetectionResult(
            boxes=[[np.float32(1), np.float32(2), np.float32(3), np.float32(4)]],
            scores=[np.float32(0.5)],
            image_width=np.int64(40),
            image_height=np.int64(30),
        )

        (read,) = read_detection_pickle(_pickled(tmp_path, [found]))

        assert read == DetectionResult([[1.0, 2.0, 3.0, 4.0]], [0.5], 40, 30)
        assert type(read.image_width) is int and type(read.scores[0]) is float

    def test_detections_that_carry_a_call_are_refused_and_the_call_is_not_made(
        self, tmp_path: Path
    ) -> None:
        found = DetectionResult([[1, 2, 3, 4]], [0.5], 10, 20)
        found.model_name = Carrier()
        RAN.clear()

        with pytest.raises(ForbiddenPickle, match="which is not read"):
            read_detection_pickle(_pickled(tmp_path, [found]))

        assert RAN == []

    @pytest.mark.parametrize(
        "held",
        [
            {"boxes": []},
            [np.zeros((2, 2))],
            [DetectionResult([[1, 2, 3]], [0.5], 10, 20)],
            [DetectionResult([[1, 2, 3, 4]], [], 10, 20)],
            [DetectionResult([[1, 2, 3, 4]], [0.5], "wide", 20)],
        ],
        ids=["a table", "arrays", "three edges", "no score", "width in words"],
    )
    def test_pickle_of_something_else_is_no_detections(self, tmp_path: Path, held: Any) -> None:
        with pytest.raises(ValueError, match=r"held\.pkl"):
            read_detection_pickle(_pickled(tmp_path, held))
