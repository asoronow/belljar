"""Reading the pickles earlier versions wrote, without running what a pickle can hold.

A pickle names functions and classes, and reading one calls them: a file
from someone else can run any code. The reader here resolves no name but the
ones it is told of and those by which numpy puts an array, a data type and a
number back together under each pickle protocol, and it answers those names
with functions of its own, which build nothing but arrays of numbers.
Lists, tuples, dictionaries, numbers, strings and bytes need no name and are
read as they are. Any other name stops the reading with
:class:`ForbiddenPickle` before anything is called.

What an array may be
--------------------
An array holds numbers of a fixed size: booleans, integers, floats or
complex numbers. An array of Python objects is refused, since each of its
elements is a pickle of its own. An array has at most four dimensions and
exactly the bytes its shape and type call for, and the arrays of one file
together hold no more bytes than the file does, so a small file cannot ask
for a large amount of memory.
"""

from __future__ import annotations

import math
import pickle
import re
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path

__all__ = ["ForbiddenPickle", "load_restricted"]

_ARRAY_MODULES = ("numpy.core.multiarray", "numpy._core.multiarray")
_NUMERIC_MODULES = ("numpy.core.numeric", "numpy._core.numeric")

_MAX_DIMENSIONS = 4
# A kind of number and its size in bytes, as numpy writes the type of an array.
_NUMBER_TYPE = re.compile(r"\A(?:b1|[iu][1248]|f(?:2|4|8|16)|c(?:8|16|32))\Z")
_BYTE_ORDERS = ("<", ">", "|", "=")


class ForbiddenPickle(ValueError):
    """A pickle names something the reader does not resolve, or is no pickle at all."""


class _NumberType:
    """The type of the numbers of an array, as a pickle states it."""

    __slots__ = ("dtype",)

    def __init__(self, dtype: np.dtype[Any]) -> None:
        self.dtype = dtype

    def __setstate__(self, state: object) -> None:
        if (
            not isinstance(state, tuple)
            or len(state) != 8
            or state[0] != 3
            or state[1] not in _BYTE_ORDERS
            or state[2:5] != (None, None, None)
            or state[5:] != (-1, -1, 0)
        ):
            raise ForbiddenPickle("a pickle states a type of array that is not of plain numbers")
        self.dtype = self.dtype.newbyteorder(state[1])


def _number_type(code: object, align: object, copy: object) -> _NumberType:
    """What a pickle calls where numpy wrote the type of an array or a number."""
    if (
        not isinstance(code, str)
        or _NUMBER_TYPE.match(code) is None
        or align not in (False, 0)
        or copy not in (True, 1)
    ):
        raise ForbiddenPickle(
            f"a pickle states an array of the type {code!r}; only arrays of numbers are read"
        )
    try:
        return _NumberType(np.dtype(code))
    except TypeError as error:
        raise ForbiddenPickle(f"a pickle states an array of the type {code!r}") from error


def _bytes_of(text: object, encoding: object) -> bytes:
    """What the first pickle protocols call to turn the text they hold bytes as back into bytes."""
    if not isinstance(text, str) or encoding != "latin1":
        raise ForbiddenPickle("a pickle asks for text to be encoded in a way arrays are not kept")
    return text.encode("latin1")


class _Budget:
    """The bytes the arrays of one file may still take."""

    def __init__(self, size: int) -> None:
        self._left = size

    def take(self, shape: object, kind: object, held: int) -> tuple[tuple[int, ...], np.dtype[Any]]:
        """Check an array a pickle states against the bytes it holds for it.

        Args:
            shape: The shape stated.
            kind: The type stated.
            held: The number of bytes the pickle holds for the array.

        Returns:
            The shape and the type.

        Raises:
            ForbiddenPickle: If the array is not one of numbers, has too
                many dimensions, does not hold the bytes its shape calls
                for, or takes more than the file has left.
        """
        if not isinstance(kind, _NumberType):
            raise ForbiddenPickle("a pickle states an array without a type of plain numbers")
        if (
            not isinstance(shape, tuple)
            or len(shape) > _MAX_DIMENSIONS
            or not all(type(extent) is int and extent >= 0 for extent in shape)
        ):
            raise ForbiddenPickle(
                f"a pickle states an array that is not of at most {_MAX_DIMENSIONS} dimensions"
            )
        needed = math.prod(shape) * kind.dtype.itemsize
        if needed != held:
            raise ForbiddenPickle(
                f"a pickle states an array of {needed} bytes and holds {held} for it"
            )
        if needed > self._left:
            raise ForbiddenPickle("a pickle states arrays of more bytes than the file holds")
        self._left -= needed
        return shape, kind.dtype


def _numpy_names(budget: _Budget) -> dict[tuple[str, str], Any]:
    """What the names numpy writes into a pickle resolve to while one file is read.

    A pickle can set attributes on whatever a name resolves to, so each is
    made for the one file and nothing a file sets outlasts its reading.
    """

    class ArrayClass:
        """Stands for ``numpy.ndarray`` where the pickle names it; nothing can be made of it."""

        def __new__(cls, *args: object, **kwargs: object) -> ArrayClass:
            raise ForbiddenPickle("a pickle makes an array in a way arrays are not kept")

    class ReadArray(np.ndarray[Any, Any]):
        """An array a pickle states, which takes its values only after they are checked."""

        def __setstate__(self, state: object, /) -> None:
            if not isinstance(state, tuple) or len(state) != 5 or state[0] != 1:
                raise ForbiddenPickle("a pickle states an array in a way arrays are not kept")
            _, shape, kind, fortran, raw = state
            if not isinstance(raw, bytes) or type(fortran) is not bool:
                raise ForbiddenPickle("a pickle states an array without the bytes of its numbers")
            checked, dtype = budget.take(shape, kind, len(raw))
            super().__setstate__((1, checked, dtype, fortran, raw))

    def rebuild_array(cls: object, shape: object, code: object) -> ReadArray:
        if cls is not ArrayClass or shape != (0,) or code != b"b":
            raise ForbiddenPickle("a pickle makes an array in a way arrays are not kept")
        return np.ndarray.__new__(ReadArray, (0,), np.int8)

    def rebuild_number(kind: object, raw: object) -> Any:
        if not isinstance(raw, bytes):
            raise ForbiddenPickle("a pickle states a number without its bytes")
        _, dtype = budget.take((), kind, len(raw))
        return np.frombuffer(raw, dtype=dtype)[0]

    def array_of(buffer: object, kind: object, shape: object, order: object) -> Any:
        if not isinstance(buffer, (bytes, bytearray)) or order not in ("C", "F"):
            raise ForbiddenPickle("a pickle states an array without the bytes of its numbers")
        checked, dtype = budget.take(shape, kind, len(buffer))
        flat = np.frombuffer(buffer, dtype=dtype)
        return flat.reshape(checked, order="C" if order == "C" else "F")

    def number_type(code: object, align: object = False, copy: object = True) -> _NumberType:
        return _number_type(code, align, copy)

    def bytes_of(text: object, encoding: object) -> bytes:
        return _bytes_of(text, encoding)

    return {
        ("numpy", "ndarray"): ArrayClass,
        ("numpy", "dtype"): number_type,
        ("_codecs", "encode"): bytes_of,
        **{(module, "_reconstruct"): rebuild_array for module in _ARRAY_MODULES},
        **{(module, "scalar"): rebuild_number for module in _ARRAY_MODULES},
        **{(module, "_frombuffer"): array_of for module in _NUMERIC_MODULES},
    }


def _plain(value: Any) -> Any:
    """The value with every array in it as numpy's own array type."""
    if isinstance(value, np.ndarray):
        return value.view(np.ndarray)
    if isinstance(value, list):
        return [_plain(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_plain(item) for item in value)
    if isinstance(value, dict):
        return {key: _plain(item) for key, item in value.items()}
    return value


class _Restricted(pickle.Unpickler):
    def __init__(self, file: Any, allowed: Mapping[tuple[str, str], Any], name: str) -> None:
        super().__init__(file)
        self._allowed = allowed
        self._name = name

    def find_class(self, module: str, name: str) -> Any:
        found = self._allowed.get((module, name))
        if found is None:
            raise ForbiddenPickle(
                f"{self._name} is a pickle that names {module}.{name}, which is not read: "
                "reading it could run code the file carries. Only arrays, numbers, text, "
                "lists and tables are read from a pickle."
            )
        return found

    def persistent_load(self, pid: Any) -> Any:
        raise ForbiddenPickle(f"{self._name} is a pickle that refers to data outside itself")


def load_restricted(path: Path, classes: Mapping[tuple[str, str], type] | None = None) -> Any:
    """Read a pickle of plain values and numpy arrays of numbers.

    Args:
        path: The file.
        classes: Classes the pickle may hold instances of beside the plain
            ones, by module and name as the pickle states them. The file
            decides how an instance is made: with the arguments it states,
            or without ``__init__`` and with the attributes it states. Name
            only a class that runs nothing of its own either way, and check
            what comes back.

    Returns:
        What the file holds. An instance of one of ``classes`` is of a
        subclass made for this reading, since a pickle can set attributes
        on a class it names, and an array among its attributes is of a
        subclass of numpy's array type.

    Raises:
        ForbiddenPickle: If the file names anything else, states an array
            this module does not read, or cannot be read as a pickle.
            Nothing the file names has been called.
        OSError: If the file cannot be read.
    """
    stand_ins = {named: type(cls.__name__, (cls,), {}) for named, cls in (classes or {}).items()}
    allowed = {**_numpy_names(_Budget(path.stat().st_size)), **stand_ins}
    with open(path, "rb") as file:
        try:
            return _plain(_Restricted(file, allowed, path.name).load())
        except ForbiddenPickle:
            raise
        except (Exception, RecursionError) as error:
            raise ForbiddenPickle(
                f"{path.name} could not be read as a pickle of plain values: "
                f"{type(error).__name__}: {error}"
            ) from error
