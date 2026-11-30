"""Loader for the registration fixtures that scores are checked against.

The fixtures live outside the repository, under ``~/.belljar/fixtures`` unless
the ``BELLJAR_FIXTURES`` environment variable points elsewhere:

    registration/
        manifest.json               sections, recorded scores, floors, tolerances
        structure_map.json          structure id -> name, acronym, id_path
        allen/<plate>.npz           tissue, atlas, labels, hand_labels
        brains/<brain>/<stem>.npz   tissue, atlas, labels, tissue_mask
        exact/<stem>.npz            labels of a single-threaded reference run
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, fields
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Iterator

    from numpy.typing import NDArray

FIXTURES_ENV = "BELLJAR_FIXTURES"

_REGISTRATION = "registration"
_MANIFEST = "manifest.json"
_STRUCTURE_MAP = "structure_map.json"


@dataclass(frozen=True)
class Floors:
    """Scores a registration run must not fall below.

    "Version 10" is the registration shipped in Belljar 10, whose scores the
    manifest records per section. The "cut" is the automatic atlas cut applied
    to torn sections.

    Attributes:
        allen_mean_dice_min: Lowest acceptable mean Dice over the Allen plates.
        allen_no_plate_below_v10: Whether every Allen plate must score at
            least its version 10 Dice.
        allen_jaggedness_max_px: Highest acceptable jaggedness on the Allen
            plates, in pixels.
        r309_mean_outline_min: Lowest acceptable mean outline Dice over the
            R309 sections.
        r309_damaged_cut_outline_min: Lowest acceptable outline Dice over the
            damaged R309 sections that are cut.
        r309_coverage_min_every_section: Lowest acceptable coverage on any
            single R309 section.
        brains_mean_outline_min: Lowest acceptable mean outline Dice over the
            brain sections.
        brains_outline_not_below_v10: Whether the brain sections' outline Dice
            must reach their version 10 values.
        untouched_plates_cut_on_vs_off_dice_within: Largest Dice change that
            enabling the cut may cause on Allen plates that are not torn.
        cut_fires_on_no_untouched_plate_except: The only Allen plates that
            are not torn on which the cut may fire.
    """

    allen_mean_dice_min: float
    allen_no_plate_below_v10: bool
    allen_jaggedness_max_px: float
    r309_mean_outline_min: float
    r309_damaged_cut_outline_min: float
    r309_coverage_min_every_section: float
    brains_mean_outline_min: float
    brains_outline_not_below_v10: bool
    untouched_plates_cut_on_vs_off_dice_within: float
    cut_fires_on_no_untouched_plate_except: tuple[str, ...]


@dataclass(frozen=True)
class Tolerances:
    """How much two runs of the same section may differ.

    Attributes:
        repeat_run_changed_px_intact_max: Largest share of labelled pixels
            that may change between runs of an intact section.
        repeat_run_changed_px_damaged_max: The same for a damaged section.
        repeat_run_mean_dice_within: Largest change in mean Dice between runs.
    """

    repeat_run_changed_px_intact_max: float
    repeat_run_changed_px_damaged_max: float
    repeat_run_mean_dice_within: float


@dataclass(frozen=True)
class ExactEntry:
    """Scores recorded for one set of exact labels.

    Attributes:
        section: Manifest key of the section the labels belong to.
        scores: Score name -> recorded value for those labels.
    """

    section: str
    scores: dict[str, Any]


@dataclass(frozen=True)
class RegistrationManifest:
    """Contents of ``registration/manifest.json``.

    Attributes:
        sections: Section key (e.g. ``"allen_281"``) -> manifest row with at
            least ``set`` and ``file``, plus the scores recorded for it.
        exact: Stem of a file in ``exact/`` -> the section it belongs to and
            the scores recorded for its labels.
        floors: Scores a run must not fall below.
        tolerances: How much repeated runs may differ.
    """

    sections: dict[str, dict[str, Any]]
    exact: dict[str, ExactEntry]
    floors: Floors
    tolerances: Tolerances

    @property
    def set_names(self) -> tuple[str, ...]:
        """Names of the section sets, in order of first appearance."""
        return tuple(dict.fromkeys(row["set"] for row in self.sections.values()))


@dataclass(frozen=True, eq=False)
class FixtureSection:
    """One section of the fixtures with its arrays.

    Attributes:
        key: Manifest key of the section.
        set_name: Set the section belongs to: ``"allen"`` or a brain name.
        stem: File stem of the section, the name ``exact/`` files go by.
        tissue: 8-bit grayscale section image.
        atlas: 8-bit atlas reference slice chosen for the section.
        labels: Atlas label slice matching ``atlas``.
        hand_labels: Hand-drawn labels in tissue space; Allen plates only.
        tissue_mask: Boolean tissue mask for scoring; brain sections only.
        manifest_row: The section's manifest row.
    """

    key: str
    set_name: str
    stem: str
    tissue: NDArray[np.uint8]
    atlas: NDArray[np.uint8]
    labels: NDArray[np.uint32]
    hand_labels: NDArray[np.uint32] | None
    tissue_mask: NDArray[np.bool_] | None
    manifest_row: dict[str, Any]


def fixtures_dir() -> Path:
    """Return the fixtures root: ``$BELLJAR_FIXTURES`` or ``~/.belljar/fixtures``."""
    override = os.environ.get(FIXTURES_ENV)
    if override:
        return Path(override).expanduser()
    return Path.home() / ".belljar" / "fixtures"


def registration_fixtures_dir() -> Path:
    """Return the registration fixtures folder.

    Raises:
        FileNotFoundError: If the folder does not exist.
    """
    folder = fixtures_dir() / _REGISTRATION
    if not folder.is_dir():
        raise FileNotFoundError(
            f"registration fixtures folder not found: {folder} "
            f"(set {FIXTURES_ENV} to the folder that contains '{_REGISTRATION}')"
        )
    return folder


def load_manifest() -> RegistrationManifest:
    """Load ``registration/manifest.json``.

    Raises:
        FileNotFoundError: If the fixtures folder or the manifest is missing.
        KeyError: If the manifest lacks a floor or tolerance.
    """
    raw = _read_json(_fixture_file(_MANIFEST))
    floors = dict(raw["floors"])
    floors["cut_fires_on_no_untouched_plate_except"] = tuple(
        floors.get("cut_fires_on_no_untouched_plate_except", ())
    )
    return RegistrationManifest(
        sections=raw["sections"],
        exact={
            stem: ExactEntry(section=entry["section"], scores=entry["scores"])
            for stem, entry in raw.get("exact", {}).items()
        },
        floors=Floors(**_known_fields(Floors, floors)),
        tolerances=Tolerances(**_known_fields(Tolerances, raw["tolerances"])),
    )


def load_structure_map() -> dict[int, dict[str, Any]]:
    """Load ``registration/structure_map.json`` with integer structure ids as keys.

    Raises:
        FileNotFoundError: If the fixtures folder or the file is missing.
    """
    raw = _read_json(_fixture_file(_STRUCTURE_MAP))
    return {int(structure_id): entry for structure_id, entry in raw.items()}


def load_section(key: str, manifest: RegistrationManifest | None = None) -> FixtureSection:
    """Load one section's arrays.

    Args:
        key: Manifest key of the section, e.g. ``"allen_281"``.
        manifest: An already loaded manifest; read from disk when omitted.

    Raises:
        FileNotFoundError: If the fixtures folder or the section file is missing.
        KeyError: If the manifest has no such section.
    """
    if manifest is None:
        manifest = load_manifest()
    if key not in manifest.sections:
        raise KeyError(f"no section {key!r} in the registration manifest")
    row = manifest.sections[key]
    path = _fixture_file(row["file"])
    with np.load(path) as arrays:
        return FixtureSection(
            key=key,
            set_name=row["set"],
            stem=path.stem,
            tissue=arrays["tissue"],
            atlas=arrays["atlas"],
            labels=arrays["labels"],
            hand_labels=arrays["hand_labels"] if "hand_labels" in arrays.files else None,
            tissue_mask=arrays["tissue_mask"] if "tissue_mask" in arrays.files else None,
            manifest_row=row,
        )


def iter_sections(set_name: str) -> Iterator[FixtureSection]:
    """Iterate over the sections of one set, in manifest order.

    The manifest is read and the set name checked when this is called; each
    section's arrays are loaded as the iterator reaches it.

    Args:
        set_name: ``"allen"`` or a brain name, as in the manifest rows' ``set``.

    Raises:
        FileNotFoundError: If the fixtures folder is missing.
        ValueError: If no section belongs to ``set_name``.
    """
    manifest = load_manifest()
    keys = [key for key, row in manifest.sections.items() if row["set"] == set_name]
    if not keys:
        known = ", ".join(manifest.set_names)
        raise ValueError(f"no sections in set {set_name!r}; the manifest has: {known}")
    return (load_section(key, manifest) for key in keys)


def load_exact_labels(stem: str) -> NDArray[np.uint32]:
    """Load the labels stored as ``registration/exact/<stem>.npz``.

    Raises:
        FileNotFoundError: If the fixtures folder or the file is missing.
    """
    with np.load(_fixture_file(f"exact/{stem}.npz")) as arrays:
        return arrays["labels"]


def _fixture_file(relative: str) -> Path:
    path = registration_fixtures_dir() / relative
    if not path.is_file():
        raise FileNotFoundError(f"registration fixture file not found: {path}")
    return path


def _read_json(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def _known_fields(kind: type, values: dict[str, Any]) -> dict[str, Any]:
    """Pick the dataclass's fields out of ``values``; a missing one raises ``KeyError``."""
    return {field.name: values[field.name] for field in fields(kind)}
