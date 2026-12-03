"""Values as strict JSON can hold them."""

from __future__ import annotations

import json
from enum import Enum
from typing import Any

import numpy as np
import pytest

from belljar.io.strict_json import strict


class Colour(str, Enum):
    RED = "red"


class Level(Enum):
    HIGH = np.int64(3)


@pytest.mark.parametrize(
    ("value", "plain"),
    [
        (None, None),
        ("text", "text"),
        (True, True),
        (np.bool_(False), False),
        (7, 7),
        (np.uint32(2**32 - 1), 2**32 - 1),
        (0.25, 0.25),
        (np.float32(0.5), 0.5),
        (float("nan"), None),
        (float("inf"), None),
        (np.float64("-inf"), None),
        (Colour.RED, "red"),
        (Level.HIGH, 3),
    ],
    ids=repr,
)
def test_scalar_becomes_a_built_in_value(value: Any, plain: Any) -> None:
    result = strict(value)

    assert result == plain
    assert type(result) is type(plain)


def test_nesting_is_followed_and_tuples_become_lists() -> None:
    document = {
        "name": Colour.RED,
        7: (np.int16(1), np.float32(1.5), float("nan")),
        "inner": [{"flag": np.bool_(True), "missing": None}],
    }

    result = strict(document)

    assert result == {
        "name": "red",
        "7": [1, 1.5, None],
        "inner": [{"flag": True, "missing": None}],
    }
    assert json.loads(json.dumps(result, allow_nan=False)) == result


@pytest.mark.parametrize("value", [np.zeros(2), {1, 2}, object(), b"bytes"], ids=repr)
def test_value_without_a_json_form_is_refused(value: Any) -> None:
    with pytest.raises(TypeError, match="no JSON form for a value of type"):
        strict({"key": [value]})
