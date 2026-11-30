"""Conversion of result values to what strict JSON can hold."""

from __future__ import annotations

import math
from dataclasses import fields
from typing import Any


def plain_number(value: float | None) -> float | None:
    """Return a built-in float, or None for a missing or non-finite value."""
    if value is None:
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def plain_fields(result: Any) -> dict[str, float | None]:
    """Map every field of a dataclass of optional floats to a JSON-safe value."""
    return {field.name: plain_number(getattr(result, field.name)) for field in fields(result)}
