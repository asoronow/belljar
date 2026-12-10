#!/usr/bin/env python3
"""Compare the labels of align runs that load their models with those of runs that reuse them.

Sections of the registration fixtures are aligned in two arms. In arm A every
run has a server process of its own, which loads the models for it. In arm B
all runs are asked of one server, which loads the models for the first and
hands the same ones to the rest. The label maps are kept, and every pair of
runs is compared: within A, within B and across the two. Reuse changes
nothing when the pairs within B and across the arms differ no more than the
pairs within A do.

The registration fits on several threads by default, and their sums then come
in an order that is not fixed, so runs differ a little whatever the models
are. With ``--exact`` both arms are repeated with the fits on one thread,
where runs of one machine are meant to give the same labels.

The servers run under a home in a temporary directory that links to the atlas
files, the decoded volumes and the weight files of the one given, so nothing
is written under that one. Nothing is downloaded. The real models are loaded,
so this is not run where they must not be.

Usage:
    python scripts/compare_model_reuse.py --home HOME --keep FOLDER
    python scripts/compare_model_reuse.py --home HOME --keep FOLDER --exact --runs 3
"""

from __future__ import annotations

import argparse
import dataclasses
import itertools
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from measure_model_reuse import call, linked_home, stop  # noqa: E402
from run_registration_fixtures import (  # noqa: E402
    POLARITY,
    _write_inputs,
    alignment_of,
    default_fixtures_dir,
    read_json,
)

if TYPE_CHECKING:
    from numpy.typing import NDArray

DEFAULT_SECTIONS = ["allen_181"]
DESCRIPTION = "Compare the labels of align runs that load their models with runs that reuse them."


@dataclasses.dataclass(frozen=True)
class Difference:
    """How far the label maps of two runs are apart.

    Attributes:
        of_all: Share of the pixels whose label differs.
        of_labelled: Share of the pixels labelled in either map whose label differs.
        mean_dice: Mean over the regions in either map of the Dice of the region's two areas.
        lowest_dice: The lowest of those.
    """

    of_all: float
    of_labelled: float
    mean_dice: float
    lowest_dice: float


def difference(first: NDArray[Any], second: NDArray[Any]) -> Difference:
    """Compare two label maps of one shape."""
    differing = first != second
    labelled = (first > 0) | (second > 0)
    areas: dict[int, list[int]] = {}
    for column, labels in enumerate((first, second, first[~differing])):
        ids, counts = np.unique(labels, return_counts=True)
        for region, count in zip(ids.tolist(), counts.tolist(), strict=True):
            if region:
                areas.setdefault(region, [0, 0, 0])[column] = count
    dice = [2 * shared / (one + other) for one, other, shared in areas.values()]
    return Difference(
        of_all=float(differing.mean()),
        of_labelled=float(differing.sum() / max(int(labelled.sum()), 1)),
        mean_dice=float(np.mean(dice)) if dice else 1.0,
        lowest_dice=min(dice, default=1.0),
    )


def start(home: Path, exact: bool) -> subprocess.Popen[bytes]:
    """Start a server on the home, with the fits on one thread when ``exact``."""
    server = subprocess.Popen(
        [sys.executable, "-m", "belljar.server"], stdin=subprocess.PIPE, stdout=subprocess.PIPE
    )
    try:
        call(
            server,
            0,
            "config.set",
            {
                "home_dir": str(home),
                "align": {"fetch_weights": False, "classical_fallback": False},
                "dense_registration": {"exact": exact},
            },
        )
    except BaseException:
        stop(server)
        raise
    return server


def align(server: subprocess.Popen[bytes], request_id: int, params: dict[str, Any]) -> None:
    """Run the align step.

    Raises:
        RuntimeError: If the step fails or leaves a section out.
    """
    result = call(server, request_id, "pipeline.align", params)
    if not result["success"]:
        raise RuntimeError("; ".join(result["errors"]))
    if result["metrics"]["sections_processed"] != len(params["alignments"]):
        raise RuntimeError(f"not every section was aligned: {result['metrics']}")


def devices() -> str:
    """The device the loaders of the models pick on this machine, read from torch."""
    import torch

    if torch.backends.mps.is_available():
        return "mps"
    return "cuda" if torch.cuda.is_available() else "cpu"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=DESCRIPTION)
    parser.add_argument("--home", type=Path, required=True, help="Belljar home directory")
    parser.add_argument("--keep", type=Path, required=True, help="Folder the label maps go to")
    parser.add_argument(
        "--fixtures", type=Path, default=default_fixtures_dir(), help="Fixtures directory"
    )
    parser.add_argument(
        "--sections", nargs="+", default=DEFAULT_SECTIONS, help="Keys of the manifest to align"
    )
    parser.add_argument("--runs", type=int, default=3, help="Runs in each arm")
    parser.add_argument(
        "--exact", action="store_true", help="Repeat both arms with the fits on one thread"
    )
    args = parser.parse_args(argv)

    manifest = read_json(args.fixtures / "manifest.json")
    unknown = [key for key in args.sections if key not in manifest["sections"]]
    if unknown:
        print(f"The manifest has no section {', '.join(unknown)}", file=sys.stderr)
        return 2
    keep = args.keep.expanduser().resolve()
    if keep.exists() and any(keep.iterdir()):
        print(f"{keep} is not empty", file=sys.stderr)
        return 2
    keep.mkdir(parents=True, exist_ok=True)
    print(f"The loaders pick the device {devices()} for both models on this machine.")

    with tempfile.TemporaryDirectory(prefix="belljar-model-reuse-") as folder:
        work = Path(folder)
        _write_inputs(args.fixtures, manifest, args.sections, work)
        home = linked_home(args.home.expanduser().resolve(), work)
        params = {
            "input_dir": str(work / "sections"),
            "alignments": [
                dataclasses.asdict(alignment_of(key, manifest["sections"][key]))
                for key in args.sections
            ],
            "polarity": POLARITY,
        }
        for exact in (False, True) if args.exact else (False,):
            threads = "exact" if exact else "default"
            for run in range(1, args.runs + 1):
                server = start(home, exact)
                try:
                    align(server, run, {**params, "output_dir": str(keep / f"{threads}_A{run}")})
                finally:
                    stop(server)
                print(f"{threads} A{run} done", flush=True)
            server = start(home, exact)
            try:
                for run in range(1, args.runs + 1):
                    align(server, run, {**params, "output_dir": str(keep / f"{threads}_B{run}")})
                    print(f"{threads} B{run} done", flush=True)
            finally:
                stop(server)
            report(keep, threads, args.sections, args.runs)
    return 0


def report(keep: Path, threads: str, sections: list[str], runs: int) -> None:
    """Print the difference of every pair of runs of one setting, and the widest of each kind."""
    names = [f"{arm}{run}" for arm in "AB" for run in range(1, runs + 1)]
    for section in sections:
        labels = {
            name: np.load(keep / f"{threads}_{name}" / f"Annotation_{section}.npy")
            for name in names
        }
        print(f"\n{section}, fits {threads}")
        print(f"{'pair':<7}  {'of all':>9}  {'of labelled':>11}  {'mean Dice':>9}  {'lowest':>7}")
        widest: dict[str, list[Difference]] = {}
        for first, second in itertools.combinations(names, 2):
            found = difference(labels[first], labels[second])
            widest.setdefault(f"{first[0]}-{second[0]}", []).append(found)
            print(
                f"{first}-{second:<4}  {found.of_all:>9.6f}  {found.of_labelled:>11.6f}  "
                f"{found.mean_dice:>9.6f}  {found.lowest_dice:>7.4f}"
            )
        for kind, found in widest.items():
            print(
                f"{kind}: differing share of labelled "
                f"{min(row.of_labelled for row in found):.6f} to "
                f"{max(row.of_labelled for row in found):.6f}, "
                f"mean Dice {min(row.mean_dice for row in found):.6f} to "
                f"{max(row.mean_dice for row in found):.6f}"
            )


if __name__ == "__main__":
    sys.exit(main())
