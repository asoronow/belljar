"""Values as strict JSON can hold them.

Results carry NumPy scalars, enumerations and numbers that are not finite,
none of which a strict JSON document holds. :func:`strict` turns a value, or
a nesting of dictionaries and lists of them, into built-in types, with None
for a number JSON has no form for.
"""

from __future__ import annotations

import math
from enum import Enum
from typing import Any

import numpy as np

__all__ = ["strict"]


def strict(value: Any) -> Any:
    """Return a value as strict JSON can hold it.

    Args:
        value: None, a string, a boolean, an integer or a float, built in or
            NumPy's, a member of an enumeration, or a dictionary, list or
            tuple of such values, nested to any depth.

    Returns:
        The same value in built-in types: a member of an enumeration as its
        value, a tuple as a list, the keys of a dictionary as strings, and a
        float that is not finite as None.

    Raises:
        TypeError: If a value is of another type.
    """
    if isinstance(value, dict):
        return {str(key): strict(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [strict(item) for item in value]
    if isinstance(value, Enum):
        return strict(value.value)
    if value is None or isinstance(value, str):
        return value
    if isinstance(value, bool | np.bool_):
        return bool(value)
    if isinstance(value, int | np.integer):
        return int(value)
    if isinstance(value, float | np.floating):
        number = float(value)
        return number if math.isfinite(number) else None
    raise TypeError(f"no JSON form for a value of type {type(value).__name__}")
