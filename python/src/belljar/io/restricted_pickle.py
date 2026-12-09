"""Reading the pickles earlier versions wrote, without running what a pickle can hold.

A pickle names functions and classes, and reading one calls them: a file
from someone else can run any code. The reader here resolves no name but the
ones it is told of and those by which numpy puts an array, a data type and a
number back together under each pickle protocol. Lists, tuples, dictionaries, sets, numbers,
strings and bytes need no name and are read as they are. Any other name
stops the reading with :class:`ForbiddenPickle` before anything is called.
"""

from __future__ import annotations

import pickle
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path

__all__ = ["ForbiddenPickle", "load_restricted"]

_ARRAY_MODULES = ("numpy.core.multiarray", "numpy._core.multiarray")
_NUMERIC_MODULES = ("numpy.core.numeric", "numpy._core.numeric")

# What numpy calls to rebuild an array and a number, whatever module this version keeps them in.
_REBUILD_ARRAY = np.zeros(0).__reduce__()[0]
_REBUILD_NUMBER = np.float64(0).__reduce__()[0]



def _bytes_of(text: str, encoding: str) -> bytes:
    """What the first pickle protocols call to turn the text they hold bytes as back into bytes."""
    if not isinstance(text, str) or encoding != "latin1":
        raise ForbiddenPickle("a pickle asks for text to be encoded in a way arrays are not kept")
    return text.encode("latin1")


def _array_of(buffer: Any, dtype: Any, shape: Any, order: Any) -> Any:
    """What the fifth pickle protocol calls to rebuild an array from its bytes."""
    if order not in ("C", "F"):
        raise ForbiddenPickle(f"a pickle states an array laid out in the order {order!r}")
    return np.frombuffer(buffer, dtype=dtype).reshape(shape, order="C" if order == "C" else "F")


_NUMPY: dict[tuple[str, str], Any] = {
    ("numpy", "ndarray"): np.ndarray,
    ("numpy", "dtype"): np.dtype,
    ("_codecs", "encode"): _bytes_of,
    **{(module, "_reconstruct"): _REBUILD_ARRAY for module in _ARRAY_MODULES},
    **{(module, "scalar"): _REBUILD_NUMBER for module in _ARRAY_MODULES},
    **{(module, "_frombuffer"): _array_of for module in _NUMERIC_MODULES},
}


class ForbiddenPickle(ValueError):
    """A pickle names something the reader does not resolve, or is no pickle at all."""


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
    """Read a pickle of plain values and numpy arrays.

    Args:
        path: The file.
        classes: Classes the pickle may hold instances of beside the plain
            ones, by module and name as the pickle states them. An instance
            is made without its ``__init__`` and given the attributes the
            file states, so the caller checks what it gets.

    Returns:
        What the file holds.

    Raises:
        ForbiddenPickle: If the file names anything else, or cannot be read
            as a pickle. Nothing the file names has been called.
        OSError: If the file cannot be read.
    """
    allowed = {**_NUMPY, **(classes or {})}
    with open(path, "rb") as file:
        try:
            return _Restricted(file, allowed, path.name).load()
        except ForbiddenPickle:
            raise
        except Exception as error:
            raise ForbiddenPickle(
                f"{path.name} could not be read as a pickle of plain values: "
                f"{type(error).__name__}: {error}"
            ) from error
