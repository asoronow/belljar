"""The reader of earlier pickles: what it reads, and that it runs nothing a file names."""

from __future__ import annotations

import contextlib
import pickle
import time
import tracemalloc
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest

from belljar.io import restricted_pickle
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
        assert isinstance(read, DetectionResult)
        assert vars(read) == vars(DetectionResult([[1, 2, 3, 4]], [0.5], 10, 20))


PROTOCOLS = range(pickle.HIGHEST_PROTOCOL + 1)
ARRAY_MODULES = ("numpy.core.multiarray", "numpy._core.multiarray")
NUMERIC_MODULES = ("numpy.core.numeric", "numpy._core.numeric")
NONE, TRUE, FALSE, REDUCE, BUILD, STOP = b"N", b"\x88", b"\x89", b"R", b"b", b"."


def _global(module: str, name: str) -> bytes:
    return f"c{module}\n{name}\n".encode()


def _stack_global(module: str, name: str) -> bytes:
    return _text(module) + _text(name) + b"\x93"


def _text(value: str) -> bytes:
    return b"X" + len(value.encode()).to_bytes(4, "little") + value.encode()


def _whole(value: int) -> bytes:
    return f"L{value}L\n".encode()


def _raw(value: bytes) -> bytes:
    return b"B" + len(value).to_bytes(4, "little") + value


def _tuple(*items: bytes) -> bytes:
    return b"(" + b"".join(items) + b"t"


def _stream(protocol: int, body: bytes) -> bytes:
    """A pickle that states the protocol and holds the opcodes of ``body``."""
    if protocol < 2:
        return body
    stated = b"\x80" + bytes([protocol])
    if protocol < 4:
        return stated + body
    return stated + b"\x95" + len(body).to_bytes(8, "little") + body


def _type_of(code: str, state: bytes | None = None, module: str = "numpy") -> bytes:
    """The opcodes by which numpy states the type of an array."""
    plain = _tuple(_whole(3), _text("<"), NONE, NONE, NONE, _whole(-1), _whole(-1), _whole(0))
    made = _global(module, "dtype") + _tuple(_text(code), FALSE, TRUE) + REDUCE
    return made + (plain if state is None else state) + BUILD


def _array(
    shape: tuple[int, ...],
    raw: bytes,
    *,
    code: str = "u4",
    module: str = ARRAY_MODULES[0],
    named: Any = _global,
    kind: bytes | None = None,
) -> bytes:
    """The opcodes by which numpy states an array under the first four protocols."""
    made = named(module, "_reconstruct") + _tuple(
        named("numpy", "ndarray"), _tuple(_whole(0)), _raw(b"b")
    )
    state = _tuple(
        _whole(1),
        _tuple(*(_whole(extent) for extent in shape)),
        _type_of(code) if kind is None else kind,
        FALSE,
        _raw(raw),
    )
    return made + REDUCE + state + BUILD + STOP


def _held(tmp_path: Path, stream: bytes) -> Path:
    path = tmp_path / "held.pkl"
    path.write_bytes(stream)
    return path


class Calls:
    """Pickles as a call of what it is given, with the arguments it is given."""

    def __init__(self, called: Any, *arguments: Any) -> None:
        self._reduced = (called, arguments)

    def __reduce__(self) -> tuple[Any, tuple[Any, ...]]:
        return self._reduced


@pytest.mark.parametrize("protocol", PROTOCOLS)
class TestNamesNumpyWrites:
    """What a pickle can do through the names the reader resolves for arrays."""

    IDS = np.array([[0, 997, 614454277], [4294967295, 1, 2147483648]], dtype="<u4")

    @pytest.mark.parametrize("module", ARRAY_MODULES)
    @pytest.mark.parametrize("named", [_global, _stack_global], ids=["global", "stack_global"])
    def test_array_is_read_under_either_place_numpy_has_kept_its_names(
        self, tmp_path: Path, protocol: int, module: str, named: Any
    ) -> None:
        stream = _stream(protocol, _array((2, 3), self.IDS.tobytes(), module=module, named=named))

        read = load_restricted(_held(tmp_path, stream))

        assert type(read) is np.ndarray and read.dtype == np.uint32
        np.testing.assert_array_equal(read, self.IDS)

    @pytest.mark.parametrize("module", NUMERIC_MODULES)
    def test_array_of_the_fifth_protocol_is_read_under_either_place(
        self, tmp_path: Path, protocol: int, module: str
    ) -> None:
        body = (
            _global(module, "_frombuffer")
            + _tuple(_raw(self.IDS.tobytes()), _type_of("u4"), _tuple(_whole(2), _whole(3)))[:-1]
            + _text("C")
            + b"t"
            + REDUCE
            + STOP
        )

        read = load_restricted(_held(tmp_path, _stream(protocol, body)))

        np.testing.assert_array_equal(read, self.IDS)

    def test_array_of_objects_is_refused_and_what_it_carries_is_not_run(
        self, tmp_path: Path, protocol: int
    ) -> None:
        hidden = np.empty(2, dtype=object)
        hidden[0] = Carrier()
        RAN.clear()

        with pytest.raises(ForbiddenPickle, match="only arrays of numbers are read"):
            load_restricted(_pickled(tmp_path, hidden, protocol))

        assert RAN == []

    def test_number_of_the_object_type_is_refused_and_the_pickle_inside_it_is_not_read(
        self, tmp_path: Path, protocol: int
    ) -> None:
        inner = pickle.dumps(Carrier())
        body = (
            _global(ARRAY_MODULES[0], "scalar")
            + _tuple(
                _global("numpy", "dtype") + _tuple(_text("O8"), FALSE, TRUE) + REDUCE, _raw(inner)
            )
            + REDUCE
            + STOP
        )
        RAN.clear()

        with pytest.raises(ForbiddenPickle, match="only arrays of numbers are read"):
            load_restricted(_held(tmp_path, _stream(protocol, body)))

        assert RAN == []

    @pytest.mark.parametrize(
        "code", ["O", "O8", "V8", "U4", "S4", "M8", "m8", "i4,O", "i3", "u4" * 40, "<u4", "object"]
    )
    def test_type_that_is_not_one_of_plain_numbers_is_refused(
        self, tmp_path: Path, protocol: int, code: str
    ) -> None:
        stream = _stream(protocol, _array((1,), b"\0" * 8, code=code))

        with pytest.raises(ForbiddenPickle, match="only arrays of numbers are read"):
            load_restricted(_held(tmp_path, stream))

    def test_type_that_is_no_text_is_refused(self, tmp_path: Path, protocol: int) -> None:
        fields = b"]" + _tuple(_text("a"), _text("O")) + b"a"
        body = _global("numpy", "dtype") + _tuple(fields, FALSE, TRUE) + REDUCE + STOP

        with pytest.raises(ForbiddenPickle, match="only arrays of numbers are read"):
            load_restricted(_held(tmp_path, _stream(protocol, body)))

    def test_type_given_fields_after_it_is_made_is_refused(
        self, tmp_path: Path, protocol: int
    ) -> None:
        fields = b"}" + _text("a") + _tuple(_type_of("u4"), _whole(0)) + b"s"
        state = _tuple(
            _whole(3), _text("|"), NONE, _tuple(_text("a")), fields, _whole(4), _whole(4), _whole(0)
        )
        stream = _stream(protocol, _array((1,), b"\0" * 4, kind=_type_of("u4", state)))

        with pytest.raises(ForbiddenPickle, match="not of plain numbers"):
            load_restricted(_held(tmp_path, stream))

    @pytest.mark.parametrize("shape", [(1 << 40,), (1 << 20, 1 << 20), (1 << 62, 1 << 62, 4)])
    def test_shape_the_file_holds_no_bytes_for_is_refused_before_anything_is_reserved(
        self, tmp_path: Path, protocol: int, shape: tuple[int, ...]
    ) -> None:
        stream = _stream(protocol, _array(shape, b"\0" * 16))

        with pytest.raises(ForbiddenPickle, match="bytes and holds 16 for it"):
            load_restricted(_held(tmp_path, stream))

    def test_array_of_more_than_four_dimensions_is_refused(
        self, tmp_path: Path, protocol: int
    ) -> None:
        stream = _stream(protocol, _array((1, 1, 1, 1, 1), b"\0" * 4))

        with pytest.raises(ForbiddenPickle, match="at most 4 dimensions"):
            load_restricted(_held(tmp_path, stream))

    def test_empty_arrays_of_many_elements_are_refused_by_their_shape(
        self, tmp_path: Path, protocol: int
    ) -> None:
        stream = _stream(protocol, _array((0, -1), b""))

        with pytest.raises(ForbiddenPickle, match="at most 4 dimensions"):
            load_restricted(_held(tmp_path, stream))

    def test_bytes_held_once_cannot_be_made_into_arrays_of_more_than_the_file_holds(
        self, tmp_path: Path, protocol: int
    ) -> None:
        raw = _raw(b"\0" * 4096) + b"q\x00"
        again = _global(ARRAY_MODULES[0], "_reconstruct") + _tuple(
            _global("numpy", "ndarray"), _tuple(_whole(0)), _raw(b"b")
        )
        state = _tuple(_whole(1), _tuple(_whole(1024)), _type_of("u4"), FALSE, b"h\x00")
        body = raw + b"]" + b"".join(again + REDUCE + state + BUILD + b"a" for _ in range(3)) + STOP

        with pytest.raises(ForbiddenPickle, match="more bytes than the file holds"):
            load_restricted(_held(tmp_path, _stream(protocol, body)))

    @pytest.mark.parametrize(
        "body",
        [
            _global("numpy", "ndarray") + _tuple(_tuple(_whole(1 << 40))) + REDUCE + STOP,
            b"(" + _whole(1 << 40) + b"inumpy\nndarray\n" + STOP,
            b"(" + _global("numpy", "ndarray") + _tuple(_whole(1 << 40)) + b"o" + STOP,
            _global("numpy", "ndarray") + _tuple(_tuple(_whole(1 << 40))) + b"\x81" + STOP,
            _global(ARRAY_MODULES[0], "_reconstruct")
            + _tuple(_global("numpy", "ndarray"), _tuple(_whole(1 << 40)), _raw(b"b"))
            + REDUCE
            + STOP,
            _global(ARRAY_MODULES[0], "_reconstruct")
            + _tuple(_global("numpy", "dtype"), _tuple(_whole(0)), _raw(b"b"))
            + REDUCE
            + STOP,
        ],
        ids=["reduce", "inst", "obj", "newobj", "rebuilt with a shape", "rebuilt of another class"],
    )
    def test_array_made_in_any_other_way_is_refused(
        self, tmp_path: Path, protocol: int, body: bytes
    ) -> None:
        with pytest.raises(ForbiddenPickle, match="in a way arrays are not kept"):
            load_restricted(_held(tmp_path, _stream(protocol, body)))

    @pytest.mark.parametrize(
        "state",
        [
            _tuple(_whole(1), _tuple(_whole(1)), _text("u4"), FALSE, _raw(b"\0" * 4)),
            _tuple(_whole(1), _tuple(_whole(1)), _type_of("u4"), FALSE, b"]" + _whole(1) + b"a"),
            _tuple(_whole(2), _tuple(_whole(1)), _type_of("u4"), FALSE, _raw(b"\0" * 4)),
            b"}" + _text("shape") + _whole(1) + b"s",
        ],
        ids=["type as text", "a list for the bytes", "another version", "a table"],
    )
    def test_array_given_a_state_that_is_not_checked_bytes_is_refused(
        self, tmp_path: Path, protocol: int, state: bytes
    ) -> None:
        body = (
            _global(ARRAY_MODULES[0], "_reconstruct")
            + _tuple(_global("numpy", "ndarray"), _tuple(_whole(0)), _raw(b"b"))
            + REDUCE
            + state
            + BUILD
            + STOP
        )

        with pytest.raises(ForbiddenPickle):
            load_restricted(_held(tmp_path, _stream(protocol, body)))

    def test_text_is_encoded_only_as_the_bytes_of_an_array_are(
        self, tmp_path: Path, protocol: int
    ) -> None:
        body = _global("_codecs", "encode") + _tuple(_text("a"), _text("rot13")) + REDUCE + STOP

        with pytest.raises(ForbiddenPickle, match="in a way arrays are not kept"):
            load_restricted(_held(tmp_path, _stream(protocol, body)))


@pytest.mark.parametrize("protocol", PROTOCOLS)
class TestEveryWayToName:
    """Each opcode that resolves a name, calls one, or sets what one holds."""

    ALLOWED = {("belljar.types", "DetectionResult"): DetectionResult}

    def test_call_is_refused_under_every_protocol_and_is_not_made(
        self, tmp_path: Path, protocol: int
    ) -> None:
        RAN.clear()

        for value in (Carrier(), [Carrier()], Calls(_run, Calls(_run, "inner"))):
            with pytest.raises(ForbiddenPickle, match="which is not read"):
                load_restricted(_pickled(tmp_path, value, protocol), self.ALLOWED)

        assert RAN == []

    @pytest.mark.parametrize(
        ("module", "name"),
        [
            ("builtins", "eval"),
            ("os", "path.join"),
            ("numpy", "ndarray.tofile"),
            ("numpy", "dtype.__call__"),
            ("numpy.core.multiarray", "_reconstruct.__call__"),
            ("belljar.types", "DetectionResult.__init__"),
            ("belljar.types", "DetectionResult.__class__"),
            ("belljar", "types.DetectionResult"),
            ("tests.test_io_restricted_pickle", "_run"),
        ],
    )
    def test_dotted_and_plain_names_on_the_stack_are_refused(
        self, tmp_path: Path, protocol: int, module: str, name: str
    ) -> None:
        body = _stack_global(module, name) + _tuple(_text("ran")) + REDUCE + STOP
        RAN.clear()

        with pytest.raises(ForbiddenPickle, match="which is not read"):
            load_restricted(_held(tmp_path, _stream(protocol, body)), self.ALLOWED)

        assert RAN == []

    @pytest.mark.parametrize(
        "body",
        [
            b"(" + _text("ran") + b"itests.test_io_restricted_pickle\n_run\n" + STOP,
            b"(" + _global("tests.test_io_restricted_pickle", "_run") + _text("ran") + b"o" + STOP,
            _global("tests.test_io_restricted_pickle", "_run")
            + _tuple(_text("ran"))
            + b"\x81"
            + STOP,
            _global("tests.test_io_restricted_pickle", "_run") + b")}\x92" + STOP,
        ],
        ids=["inst", "obj", "newobj", "newobj_ex"],
    )
    def test_instance_of_a_name_that_is_not_read_is_refused(
        self, tmp_path: Path, protocol: int, body: bytes
    ) -> None:
        RAN.clear()

        with pytest.raises(ForbiddenPickle, match="which is not read"):
            load_restricted(_held(tmp_path, _stream(protocol, body)), self.ALLOWED)

        assert RAN == []

    @pytest.mark.parametrize(
        "body", [b"P1\n" + STOP, _whole(1) + b"Q" + STOP], ids=["text", "binary"]
    )
    def test_reference_to_data_outside_the_file_is_refused(
        self, tmp_path: Path, protocol: int, body: bytes
    ) -> None:
        with pytest.raises(ForbiddenPickle, match="refers to data outside itself"):
            load_restricted(_held(tmp_path, _stream(protocol, body)))

    def test_attribute_a_pickle_sets_on_a_class_it_may_name_does_not_reach_the_class(
        self, tmp_path: Path, protocol: int
    ) -> None:
        setting = _tuple(
            NONE, b"}" + _text("count") + _whole(5) + b"s" + _text("set_here") + TRUE + b"s"
        )
        body = _global("belljar.types", "DetectionResult") + setting + BUILD + STOP

        load_restricted(_held(tmp_path, _stream(protocol, body)), self.ALLOWED)

        assert not hasattr(DetectionResult, "set_here")
        assert DetectionResult([], [], 1, 1).count == 0

    @pytest.mark.parametrize(
        ("module", "name"),
        [
            ("numpy", "dtype"),
            ("numpy", "ndarray"),
            ("_codecs", "encode"),
            ("numpy.core.multiarray", "_reconstruct"),
            ("numpy.core.multiarray", "scalar"),
            ("numpy.core.numeric", "_frombuffer"),
        ],
    )
    def test_attribute_a_pickle_sets_on_what_rebuilds_an_array_does_not_outlast_the_file(
        self, tmp_path: Path, protocol: int, module: str, name: str
    ) -> None:
        setting = _tuple(NONE, b"}" + _text("__defaults__") + _tuple(TRUE, TRUE) + b"s")
        body = _global(module, name) + setting + BUILD + STOP
        ids = np.array([4294967295, 614454277], dtype=np.uint32)

        with contextlib.suppress(ForbiddenPickle):
            load_restricted(_held(tmp_path, _stream(protocol, body)))

        for written_as in PROTOCOLS:
            np.testing.assert_array_equal(load_restricted(_pickled(tmp_path, ids, written_as)), ids)
        with pytest.raises(ForbiddenPickle):
            load_restricted(_held(tmp_path, _stream(protocol, _array((1,), b"\0" * 8, code="O"))))

    def test_pickle_nested_deeper_than_python_recurses_is_read_without_recursing(
        self, tmp_path: Path, protocol: int
    ) -> None:
        body = b"(" * 100_000 + b"t" * 100_000 + STOP

        held = load_restricted(_held(tmp_path, _stream(protocol, body)))

        depth = 0
        while held:
            assert isinstance(held, tuple)
            (held,) = held
            depth += 1
        assert depth == 99_999


def _doubling(depth: int) -> bytes:
    """A pickle of x0 = [], x1 = [x0, x0], and so on: ``2 ** depth`` paths to x0."""
    body = b"]q\x00"
    for level in range(1, depth + 1):
        earlier = b"h" + bytes([level - 1])
        body += b"](" + earlier + earlier + b"eq" + bytes([level])
    return body + STOP


class TestWhatAFileMayBuild:
    def test_list_reached_by_a_million_million_paths_is_read_once(self, tmp_path: Path) -> None:
        path = _held(tmp_path, _doubling(40))
        assert path.stat().st_size < 400
        started = time.perf_counter()

        held = load_restricted(path)

        assert time.perf_counter() - started < 0.5
        for _ in range(40):
            assert isinstance(held, list) and len(held) == 2 and held[0] is held[1]
            held = held[0]
        assert held == []

    def test_list_that_holds_itself_is_read(self, tmp_path: Path) -> None:
        held = load_restricted(_held(tmp_path, b"]q\x00h\x00a" + STOP))

        assert isinstance(held, list) and held[0] is held

    @pytest.mark.parametrize(
        ("limit", "value"),
        [
            ("_MAX_CONTAINERS", [[], [], [], []]),
            ("_MAX_CONTAINERS", {"a": (1,), "b": (2,), "c": [3]}),
            ("_MAX_PLACES", [0, 1, 2, 3]),
            ("_MAX_PLACES", {"a": 1, "b": 2}),
            ("_MAX_PLACES", [DetectionResult([], [], 1, 1)]),
        ],
    )
    def test_more_than_a_file_may_build_is_refused(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, limit: str, value: object
    ) -> None:
        monkeypatch.setattr(restricted_pickle, limit, 3)
        allowed = {("belljar.types", "DetectionResult"): DetectionResult}

        with pytest.raises(ForbiddenPickle, match="builds more than"):
            load_restricted(_pickled(tmp_path, value), allowed)

    def test_array_counts_as_one_value_however_large(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(restricted_pickle, "_MAX_PLACES", 3)
        ids = np.arange(10_000, dtype=np.uint32)

        (read,) = load_restricted(_pickled(tmp_path, [ids]))

        np.testing.assert_array_equal(read, ids)

    @pytest.mark.parametrize(
        ("protocol", "opcode", "width"),
        [
            (1, b"T", 4),
            (1, b"X", 4),
            (2, b"\x8b", 4),
            (3, b"B", 4),
            (4, b"\x8d", 8),
            (4, b"\x8e", 8),
            (4, b"\x95", 8),
            (5, b"\x96", 8),
        ],
        ids=[
            "BINSTRING",
            "BINUNICODE",
            "LONG4",
            "BINBYTES",
            "BINUNICODE8",
            "BINBYTES8",
            "FRAME",
            "BYTEARRAY8",
        ],
    )
    @pytest.mark.parametrize("stated", [21, 1 << 30, (1 << 31) - 1, 1 << 40, (1 << 63) - 1])
    def test_length_stated_past_the_end_of_the_file_is_refused_before_it_is_read(
        self, tmp_path: Path, protocol: int, opcode: bytes, width: int, stated: int
    ) -> None:
        if stated >= 1 << (8 * width - 1):
            pytest.skip("the opcode cannot state a length this large")
        header = b"" if protocol < 2 else b"\x80" + bytes([protocol])
        stream = header + opcode + stated.to_bytes(width, "little")
        path = _held(tmp_path, stream + b"\0" * (20 - len(stream)))
        assert path.stat().st_size == 20
        tracemalloc.start()

        with pytest.raises(ForbiddenPickle, match="states more bytes than the file holds"):
            load_restricted(path)

        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        assert peak < 1 << 20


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
