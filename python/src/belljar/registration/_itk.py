"""Settings shared by the ITK fits of the dense registration."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import SimpleITK as sitk

__all__ = ["run_on_threads"]


def run_on_threads(method: sitk.ImageRegistrationMethod, threads: int) -> None:
    """Make one registration run on ``threads`` threads, whatever the process-wide default is.

    A fit sums its measure in as many pieces as it has work units, so that
    number, and not only the number of threads, decides the last bits of the
    sum, and the optimiser carries the difference into the transform. With
    one work unit the sum has a fixed order.

    Args:
        method: Registration about to be executed.
        threads: Number of threads, and of pieces the measure is summed in.
    """
    # SetNumberOfThreads alone leaves the number of work units at the process-wide default.
    method.SetNumberOfThreads(threads)
    method.SetNumberOfWorkUnits(threads)
