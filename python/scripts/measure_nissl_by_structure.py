#!/usr/bin/env python3
"""Measure the mean Nissl intensity of every structure of the adult atlas.

Makes the table ``belljar/atlas/data/allen_ccfv3_2022_nissl_by_structure.json``
from the two volumes it was measured on, the 2022 Allen CCFv3 annotation and
the Blue Brain averaged Nissl reference, as ``belljar atlas fetch`` downloads
them. ``ATLASES.md`` and the text file beside the table say where the volumes
come from and under which terms.

The mean of a structure is the sum of the grey levels of the Nissl volume
over every voxel the annotation labels with the id of that structure, divided
by the number of those voxels, rounded to four decimals. The id of a voxel is
taken as it is: the voxels of a structure's parts do not count towards the
structure. Id 0, outside the brain, has no mean.

Both volumes are decoded whole, which takes about six gigabytes of memory.
Nothing is written but the output file.

Usage:
    python scripts/measure_nissl_by_structure.py \
        --annotation ~/.belljar/nrrd/annotation_10.nrrd \
        --nissl ~/.belljar/nrrd/averaged_nissl_10.nrrd \
        --output nissl_by_structure.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import TYPE_CHECKING

import nrrd
import numpy as np

from belljar.atlas.files import ANNOTATION_2022, AVERAGED_NISSL

if TYPE_CHECKING:
    from numpy.typing import NDArray

    from belljar.atlas.files import AtlasFile

DECIMALS = 4


def mean_by_structure(
    annotation: NDArray[np.integer], nissl: NDArray[np.integer]
) -> dict[int, float]:
    """Compute the mean of ``nissl`` over the voxels of every id of ``annotation`` but 0.

    Args:
        annotation: Structure id of every voxel.
        nissl: Grey level of every voxel, on the same grid.

    Returns:
        The mean of each id, rounded to ``DECIMALS`` decimals, in the order
        of the ids.

    Raises:
        ValueError: If the two volumes are not on the same grid.
    """
    if annotation.shape != nissl.shape:
        raise ValueError(
            f"the annotation has the shape {annotation.shape} and the Nissl volume "
            f"{nissl.shape}; they have to be on the same grid"
        )
    sums: dict[int, float] = {}
    counts: dict[int, int] = {}
    # One plane at a time, so that no array the size of a volume is made beside the volumes.
    for labels, grey in zip(annotation, nissl, strict=True):
        ids, positions = np.unique(labels, return_inverse=True)
        plane_sums = np.bincount(positions.ravel(), weights=grey.ravel().astype(np.float64))
        plane_counts = np.bincount(positions.ravel())
        for structure_id, total, count in zip(
            ids.tolist(), plane_sums.tolist(), plane_counts.tolist(), strict=True
        ):
            sums[structure_id] = sums.get(structure_id, 0.0) + total
            counts[structure_id] = counts.get(structure_id, 0) + count
    return {
        structure_id: round(sums[structure_id] / counts[structure_id], DECIMALS)
        for structure_id in sorted(sums)
        if structure_id != 0
    }


def table_text(means: dict[int, float]) -> str:
    """Format the table as the data file of the package holds it."""
    return json.dumps({str(structure_id): mean for structure_id, mean in means.items()}, indent=0)


def check_registered(path: Path, file: AtlasFile) -> None:
    """Refuse a file that is not the registered one.

    Raises:
        ValueError: If the SHA-256 of the file is not that of ``file``.
    """
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    if digest.hexdigest() != file.sha256:
        raise ValueError(
            f"{path} is not {file.file_name} as it is registered: its SHA-256 is "
            f"{digest.hexdigest()}, not {file.sha256}. Pass --any-file to measure it anyway."
        )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse the command line of the measurement."""
    parser = argparse.ArgumentParser(
        description="Measure the mean Nissl intensity of every structure of the adult atlas."
    )
    parser.add_argument(
        "--annotation", type=Path, required=True, help=f"Path of {ANNOTATION_2022.file_name}."
    )
    parser.add_argument(
        "--nissl", type=Path, required=True, help=f"Path of {AVERAGED_NISSL.file_name}."
    )
    parser.add_argument("--output", type=Path, required=True, help="The JSON file to write.")
    parser.add_argument(
        "--any-file",
        action="store_true",
        help="Measure the two files without checking that they are the registered ones.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Measure the two volumes and write the table.

    Returns:
        The exit code: 1 when a file is refused or cannot be read, or the
        volumes are not on the same grid, otherwise 0.
    """
    args = parse_args(argv)
    try:
        if not args.any_file:
            check_registered(args.annotation, ANNOTATION_2022)
            check_registered(args.nissl, AVERAGED_NISSL)
        annotation, _ = nrrd.read(str(args.annotation))
        nissl, _ = nrrd.read(str(args.nissl))
        means = mean_by_structure(annotation, nissl)
    except (OSError, ValueError, nrrd.NRRDError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    args.output.write_text(table_text(means) + "\n", encoding="utf-8")
    print(f"{len(means)} structures written to {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
