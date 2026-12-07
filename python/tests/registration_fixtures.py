"""Loader for the registration fixtures that scores are checked against.

The fixtures live outside the repository, under ``~/.belljar/fixtures`` unless
the ``BELLJAR_FIXTURES`` environment variable points elsewhere:

    registration/
        manifest.json               sections, recorded scores, floors, tolerances
        structure_map.json          structure id -> name, acronym, id_path
        allen/<plate>.npz           tissue, atlas, labels, hand_labels
        torn/<plate>.npz            tissue, atlas, labels, hand_labels, true_gap
        brains/<brain>/<stem>.npz   tissue, atlas, labels, tissue_mask

A torn plate is an Allen plate of which a piece was cut out and moved aside,
which leaves an empty channel in the image. Its hand-drawn labels are those
after the tear, and ``true_gap`` marks the pixels that held tissue before it
and hold none after.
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
TORN = "torn"

_REGISTRATION = "registration"
_MANIFEST = "manifest.json"
_STRUCTURE_MAP = "structure_map.json"


@dataclass(frozen=True)
class Floors:
    """The ``floors`` block of the manifest: bounds a registration run is held to.

    Each field is the manifest key of the same name, and the key says what it
    bounds: a ``_min`` field is a lowest acceptable score, a ``_max`` field a
    highest acceptable one, and a ``_within`` field a largest acceptable change.
    A ``_below_v10_max`` field is the most by which a section may score below
    what the previous version scored on it.
    """

    allen_mean_dice_min: float
    allen_plate_dice_below_v10_max: float
    allen_jaggedness_max_px: float
    r309_mean_outline_min: float
    r309_damaged_cut_outline_min: float
    r309_coverage_min_every_section: float
    brains_mean_outline_min: float
    brains_outline_below_v10_max: float
    untouched_plates_cut_on_vs_off_dice_within: float
    cut_fires_on_no_untouched_plate_except: tuple[str, ...]


@dataclass(frozen=True)
class Tolerances:
    """The ``tolerances`` block of the manifest: how much repeated runs may differ.

    Each field is the manifest key of the same name.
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
        floors: The manifest's ``floors`` block.
        tolerances: The manifest's ``tolerances`` block.
    """

    sections: dict[str, dict[str, Any]]
    exact: dict[str, ExactEntry]
    floors: Floors
    tolerances: Tolerances

    @property
    def set_names(self) -> tuple[str, ...]:
        """Names of the section sets, in order of first appearance."""
        return tuple(dict.fromkeys(row["set"] for row in self.sections.values()))


@dataclass(frozen=True)
class Tear:
    """What the manifest row of a torn plate states about its tear.

    Attributes:
        source: Manifest key of the Allen plate that was torn.
        shift_rows: Rows the piece that was cut out was moved down by.
        shift_columns: Columns it was moved to the right by.
        shift_px: Length of that shift in pixels.
        true_gap_px: Number of pixels that held tissue before the tear and
            hold none after it.
        recorded_dice: Mean Dice recorded for the plate when the fixtures
            were made.
        recorded_dice_no_cut: The same with the atlas cut switched off.
        recorded_candidate: The registration the recorded labels were taken
            from: ``"cut"`` or ``"cut_refit"``.
    """

    source: str
    shift_rows: int
    shift_columns: int
    shift_px: int
    true_gap_px: int
    recorded_dice: float
    recorded_dice_no_cut: float
    recorded_candidate: str


@dataclass(frozen=True, eq=False)
class FixtureSection:
    """One section of the fixtures with its arrays.

    Attributes:
        key: Manifest key of the section.
        set_name: Set the section belongs to: ``"allen"``, ``"torn"`` or a
            brain name.
        stem: File stem of the section, the name ``exact/`` files go by.
        tissue: 8-bit grayscale section image.
        atlas: 8-bit atlas reference slice chosen for the section.
        labels: Atlas label slice matching ``atlas``.
        hand_labels: Hand-drawn labels in tissue space; Allen plates and torn
            plates only.
        tissue_mask: Boolean tissue mask for scoring; brain sections only.
        true_gap: The pixels that held tissue before the tear and hold none
            after it, in tissue space; torn plates only.
        tear: What the manifest states about the tear; torn plates only.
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
    true_gap: NDArray[np.bool_] | None
    tear: Tear | None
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
        KeyError: If the manifest has no such section, or the row of a torn
            plate lacks what a :class:`Tear` holds.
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
            true_gap=arrays["true_gap"] if "true_gap" in arrays.files else None,
            tear=_tear(row) if row["set"] == TORN else None,
            manifest_row=row,
        )


def iter_sections(set_name: str) -> Iterator[FixtureSection]:
    """Iterate over the sections of one set, in manifest order.

    The manifest is read and the set name checked when this is called; each
    section's arrays are loaded as the iterator reaches it.

    Args:
        set_name: ``"allen"``, ``"torn"`` or a brain name, as in the manifest
            rows' ``set``.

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


def _tear(row: dict[str, Any]) -> Tear:
    shift, recorded = row["shift"], row["prototype"]
    return Tear(
        source=row["source"],
        shift_rows=shift["dy"],
        shift_columns=shift["dx"],
        shift_px=shift["px"],
        true_gap_px=row["true_gap_px"],
        recorded_dice=recorded["dice"],
        recorded_dice_no_cut=recorded["dice_no_cut"],
        recorded_candidate=recorded["cut_used"],
    )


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
