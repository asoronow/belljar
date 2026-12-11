"""The trend of the positions of some sections of a series, carried on to the others."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Sequence

    from numpy.typing import NDArray

__all__ = ["positions_on_trend"]

_RIDGE_PENALTY = 1.0


def positions_on_trend(
    places: Sequence[int], positions: Sequence[float], wanted: Sequence[int]
) -> list[float]:
    """Return where sections lie by the trend of the positions of others of their series.

    The trend is a curve of the second degree of the place of a section in
    the series, fitted to the known positions by ridge regression on the
    standardized places, with a penalty of 1 and an intercept that is not
    penalized.

    Args:
        places: The place in the series of each section whose position is
            known, counted from 0; at least two different places.
        positions: The position of each of those sections.
        wanted: The places of the sections to position.

    Returns:
        The position of each wanted place, in the order given.
    """
    known = np.asarray(places, dtype=np.float64)
    centre, spread = known.mean(), known.std()

    def terms(of: Sequence[int] | NDArray[np.float64]) -> NDArray[np.float64]:
        standardized = (np.asarray(of, dtype=np.float64) - centre) / spread
        return np.column_stack([standardized, standardized**2])

    fitted = terms(known)
    target = np.asarray(positions, dtype=np.float64)
    offset = fitted - fitted.mean(axis=0)
    weights = np.linalg.solve(
        offset.T @ offset + _RIDGE_PENALTY * np.eye(2), offset.T @ (target - target.mean())
    )
    predicted = (terms(wanted) - fitted.mean(axis=0)) @ weights + target.mean()
    return [float(position) for position in predicted]
