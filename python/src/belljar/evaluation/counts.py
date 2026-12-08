"""Cells counted per region by the count step, against the same regions counted by hand.

Files
-----
Either side is a CSV file read by :func:`read_region_counts`, in one of three
forms:

a table of the count or the collate step
    The first row names the columns, ``region_id``, ``acronym``, ``channel``
    and ``count`` among them, as in ``count_results.csv`` and
    ``collated_results.csv``. A region has a row per section and channel
    there, and its rows are added up. The count of a region includes the
    regions below it, and a region that a section shows without a cell in it
    is listed with a count of 0. The row of the cells outside the tissue is
    left out. A ``collated_results.csv`` whose ``rollup`` column holds two
    values is refused: its rows count the regions in two ways and are not to
    be added up.
``count_results.csv`` in the layout of earlier versions
    The file holds a row that says ``Totals`` and nothing else. The table
    below that row is read, down to the next empty row: the cells of every
    channel of every section, added up per region.
a table of one row per region
    The first row names the columns. One of them is ``Region Acronym`` or
    ``Region ID``, the acronym or the id of the region in the atlas, and one
    is ``Count`` or ``Total Count``, the number of cells in it. An id may be
    written as a spreadsheet writes a whole number, ``315.0``. The names are
    matched whatever their case, other columns are ignored, and so are empty
    rows. With both region columns the acronym is read. The ``Totals`` table
    and ``collated_results.csv`` of earlier versions are such tables, so
    hand counts can be typed into a copy of either.

A region named by its id is looked up in the structure map of the atlas, which
is asked for only when a file names a region that way, and the two sides are
matched by acronym: first as the acronyms are written, then
whatever their case where that pairs one region of each file and no more, and
a region matched the second way says so. A file without one of the columns, with
a count that is not a number, or, in a table of one row per region, with a
region in two rows, is refused with the name of the file and of what is wrong
in it.

Comparison
----------
A region in both files has its two counts, the absolute error
``|count - hand count|`` and the relative error, the absolute error over the
hand count, which is undefined for a hand count of zero. A region in one file
alone is listed with the count it has and no error: the count step lists only
the regions of the sections it counted, and a hand count seldom covers every
region, so neither absence is a count of zero.

The total adds up regions in both files and is compared the same way. Where
the count of a region includes the regions below it, as in a table of the
count step, a region compared that lies below another region compared is left
out of the total, so that no cell is in it twice: the total is that of the
outermost regions compared. Which region lies below which is read from the
``parent_acronym`` column of the table. In the other forms a region holds its
own cells alone, and every region compared is in the total.
"""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from belljar.io.count_tables import OUTSIDE_ID, CountTableError
from belljar.io.strict_json import strict

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping
    from pathlib import Path

    StructureMap = Mapping[int, Mapping[str, Any]]

__all__ = [
    "COMPARISON_COLUMNS",
    "COUNT_COLUMNS",
    "REGION_COLUMNS",
    "CountComparison",
    "CountTableError",
    "RegionCounts",
    "compare_counts",
    "format_count_comparison",
    "read_region_counts",
    "write_count_comparison",
]

REGION_COLUMNS = ("Region Acronym", "Region ID")
COUNT_COLUMNS = ("Count", "Total Count")
COMPARISON_COLUMNS = (
    "Region Acronym",
    "Region Name",
    "Count",
    "Hand Count",
    "Absolute Error",
    "Relative Error",
    "Present In",
    "Hand Acronym",
)

_TOTALS = "Totals"
_TOTAL = "Total"
_REGION_NAME = "Region Name"
_STEP_TABLE_COLUMNS = ("region_id", "acronym", "channel", "count")


@dataclass(frozen=True)
class RegionCounts:
    """The two counts of one region.

    Attributes:
        acronym: Acronym of the region.
        name: Name of the region in the atlas; None for an acronym the atlas
            does not have.
        counted: Cells the count step counted; None for a region its file
            does not list.
        hand_counted: Cells counted by hand; None for a region the hand
            counts do not list.
        hand_acronym: The acronym as the hand counts write it, for a region
            whose two acronyms differ in their case; None otherwise.
    """

    acronym: str
    name: str | None
    counted: float | None
    hand_counted: float | None
    hand_acronym: str | None = None

    @property
    def present_in(self) -> str:
        """``"both"``, ``"counts"`` or ``"hand counts"``: the files that list the region."""
        if self.hand_counted is None:
            return "counts"
        return "hand counts" if self.counted is None else "both"

    @property
    def absolute_error(self) -> float | None:
        """Distance between the two counts; None for a region in one file alone."""
        if self.counted is None or self.hand_counted is None:
            return None
        return abs(self.counted - self.hand_counted)

    @property
    def relative_error(self) -> float | None:
        """The absolute error over the hand count; None without one, or for a hand count of 0."""
        error = self.absolute_error
        if error is None or not self.hand_counted:
            return None
        return error / self.hand_counted

    def to_dict(self) -> dict[str, Any]:
        """Return the counts and the errors as values strict JSON can hold."""
        return strict(
            {
                "acronym": self.acronym,
                "name": self.name,
                "counted": self.counted,
                "hand_counted": self.hand_counted,
                "absolute_error": self.absolute_error,
                "relative_error": self.relative_error,
                "present_in": self.present_in,
                "hand_acronym": self.hand_acronym,
            }
        )


@dataclass(frozen=True)
class CountComparison:
    """The counts of the count step against the hand counts.

    Attributes:
        regions: Every region of either file: those in both by acronym, then
            those in one file alone by acronym.
        total: The regions in both files added up, under the acronym
            ``Total``; where counts include the regions below, the outermost
            of those regions alone, as the module describes.
    """

    regions: tuple[RegionCounts, ...]
    total: RegionCounts

    @property
    def matched_whatever_their_case(self) -> tuple[RegionCounts, ...]:
        """The regions whose acronyms in the two files differ in their case."""
        return tuple(region for region in self.regions if region.hand_acronym is not None)

    @property
    def only_counted(self) -> tuple[str, ...]:
        """Acronyms of the regions the hand counts do not list."""
        return tuple(region.acronym for region in self.regions if region.present_in == "counts")

    @property
    def only_hand_counted(self) -> tuple[str, ...]:
        """Acronyms of the regions the file of the count step does not list."""
        return tuple(
            region.acronym for region in self.regions if region.present_in == "hand counts"
        )

    def to_dict(self) -> dict[str, Any]:
        """Return the regions, the total and the regions in one file alone, as strict JSON."""
        return {
            "regions": [region.to_dict() for region in self.regions],
            "total": self.total.to_dict(),
            "only_counted": list(self.only_counted),
            "only_hand_counted": list(self.only_hand_counted),
        }


@dataclass(frozen=True)
class _Table:
    """What a file of counts says.

    Attributes:
        counts: Acronym of each region -> its count, in the order of the file.
        names: Acronym -> name, for the regions the file names.
        parents: Acronym -> acronym of the region above it, for the regions
            the file places in the atlas.
        includes_regions_below: Whether the count of a region holds the
            cells of the regions below it.
    """

    counts: dict[str, float]
    names: dict[str, str]
    parents: dict[str, str]
    includes_regions_below: bool


class _Structures:
    """The structure map of the atlas, loaded when it is first asked for and no sooner."""

    def __init__(self, source: StructureMap | Callable[[], StructureMap]) -> None:
        self.loaded: StructureMap | None = None
        if callable(source):
            self._load = source
        else:
            self.loaded = source

    def get(self) -> StructureMap:
        if self.loaded is None:
            self.loaded = self._load()
        return self.loaded


def read_region_counts(
    path: Path, structure_map: StructureMap | Callable[[], StructureMap]
) -> dict[str, float]:
    """Read the count of each region from a file of any form the module describes.

    Args:
        path: The CSV file.
        structure_map: Structure id -> entry with ``acronym``, of the atlas
            the regions are named in, or a function that returns it. It is
            read, and the function called, only for a file that names its
            regions by id.

    Returns:
        Acronym of each region -> its count, in the order of the file.

    Raises:
        OSError: If the file cannot be read.
        CountTableError: If the file has no region column or no count
            column, a count that is not a number of zero or more, an id the
            atlas does not have, or a region in two rows. The message names
            the file and what is wrong.
    """
    return _read_table(path, _Structures(structure_map)).counts


def _read_table(path: Path, structures: _Structures) -> _Table:
    with path.open(newline="", encoding="utf-8-sig") as file:
        rows = [[cell.strip() for cell in row] for row in csv.reader(file)]
    numbered = list(enumerate(rows, start=1))
    first = next((row for row in rows if any(row)), [])
    if set(_STEP_TABLE_COLUMNS) <= {cell.lower() for cell in first}:
        return _read_step_table(path, [(line, row) for line, row in numbered if any(row)])
    totals = [index for index, row in enumerate(rows) if list(filter(None, row)) == [_TOTALS]]
    if totals:
        numbered = numbered[totals[0] + 1 :]
        empty = [index for index, (_, row) in enumerate(numbered) if not any(row)]
        numbered = numbered[: empty[0]] if empty else numbered
    table = [(line, row) for line, row in numbered if any(row)]
    if not table:
        raise CountTableError(f"{path.name} holds no table of counts")

    header = [cell.lower() for cell in table[0][1]]
    region_column = _first_of(REGION_COLUMNS, header)
    count_column = _first_of(COUNT_COLUMNS, header)
    missing = []
    if region_column is None:
        missing.append("no column named " + " or ".join(REGION_COLUMNS))
    if count_column is None:
        missing.append("no column named " + " or ".join(COUNT_COLUMNS))
    if region_column is None or count_column is None:
        raise CountTableError(
            f"{path.name} has {' and '.join(missing)}; its columns are "
            f"{', '.join(cell or '(unnamed)' for cell in table[0][1])}"
        )
    by_id = header[region_column] == REGION_COLUMNS[1].lower()
    name_column = _first_of((_REGION_NAME,), header)

    counts: dict[str, float] = {}
    names: dict[str, str] = {}
    for line, row in table[1:]:
        region = row[region_column] if region_column < len(row) else ""
        stated = row[count_column] if count_column < len(row) else ""
        if not region:
            raise CountTableError(f"{path.name}, line {line}: the row names no region")
        acronym = _acronym_of_id(region, structures.get(), path, line) if by_id else region
        if acronym in counts:
            raise CountTableError(
                f"{path.name}, line {line}: the region {acronym} has a row already"
            )
        counts[acronym] = _count(stated, path, line)
        if name_column is not None and name_column < len(row) and row[name_column]:
            names[acronym] = row[name_column]
    return _Table(counts, names, parents={}, includes_regions_below=False)


def _read_step_table(path: Path, table: list[tuple[int, list[str]]]) -> _Table:
    """The rows of each region of a table of the count or the collate step, added up."""
    header = [cell.lower() for cell in table[0][1]]
    id_column, region_column, _, count_column = (header.index(name) for name in _STEP_TABLE_COLUMNS)
    name_column = _first_of(("name",), header)
    parent_column = _first_of(("parent_acronym",), header)
    rollup_column = _first_of(("rollup",), header)

    counts: dict[str, float] = {}
    names: dict[str, str] = {}
    parents: dict[str, str] = {}
    rollups: set[str] = set()
    for line, row in table[1:]:
        cells = row + [""] * (len(header) - len(row))
        if rollup_column is not None:
            rollups.add(cells[rollup_column])
        if _is_outside(cells[id_column]):
            continue
        acronym = cells[region_column]
        if not acronym:
            raise CountTableError(f"{path.name}, line {line}: the row names no region")
        counts[acronym] = counts.get(acronym, 0) + _count(cells[count_column], path, line)
        if name_column is not None and cells[name_column]:
            names[acronym] = cells[name_column]
        if parent_column is not None and cells[parent_column]:
            parents[acronym] = cells[parent_column]
    if len(rollups) > 1:
        raise CountTableError(
            f"{path.name} mixes counts rolled up in {'two' if len(rollups) == 2 else 'several'} "
            f"ways, {' and '.join(sorted(value or '(none)' for value in rollups))}; collate "
            "the count files of one layout to compare them"
        )
    return _Table(counts, names, parents, includes_regions_below=rollups <= {"full"})


def _is_outside(stated_id: str) -> bool:
    try:
        return float(stated_id) == OUTSIDE_ID
    except ValueError:
        return False


def compare_counts(
    counts_csv: Path,
    hand_counts_csv: Path,
    structure_map: StructureMap | Callable[[], StructureMap],
) -> CountComparison:
    """Compare the counts of the count step with hand counts, region by region.

    The name of a region is the one the atlas gives its acronym when the
    structure map is at hand, and otherwise the one a ``Region Name`` column
    of either file gives it, the file of the count step first.

    Args:
        counts_csv: ``count_results.csv`` of the count step, or a table of
            its counts.
        hand_counts_csv: The hand counts, in any of the forms as well.
        structure_map: Structure id -> entry with ``acronym`` and ``name``,
            of the atlas the regions are named in, or a function that
            returns it. The function is called only when a file names its
            regions by id, so an atlas that has to be fetched is not fetched
            for files that name them by acronym.

    Returns:
        The comparison.

    Raises:
        OSError: If a file cannot be read.
        CountTableError: If a file is refused, as :func:`read_region_counts`
            tells.
    """
    structures = _Structures(structure_map)
    counts_table = _read_table(counts_csv, structures)
    hand_table = _read_table(hand_counts_csv, structures)
    counted, by_hand = counts_table.counts, hand_table.counts
    names = {**hand_table.names, **counts_table.names}
    if structures.loaded is not None:
        names.update(
            {str(entry["acronym"]): str(entry["name"]) for entry in structures.loaded.values()}
        )
    written_by_hand = {acronym: acronym for acronym in counted if acronym in by_hand}
    written_by_hand.update(
        _pairs_whatever_their_case(
            [acronym for acronym in counted if acronym not in by_hand],
            [acronym for acronym in by_hand if acronym not in counted],
        )
    )
    in_both = [
        RegionCounts(
            acronym,
            names.get(acronym),
            counted[acronym],
            by_hand[by_its_hand],
            None if by_its_hand == acronym else by_its_hand,
        )
        for acronym, by_its_hand in sorted(written_by_hand.items())
    ]
    matched_by_hand = set(written_by_hand.values())
    in_one = sorted(
        {acronym for acronym in counted if acronym not in written_by_hand}
        | {acronym for acronym in by_hand if acronym not in matched_by_hand}
    )
    alone = [
        RegionCounts(acronym, names.get(acronym), counted.get(acronym), by_hand.get(acronym))
        for acronym in in_one
    ]
    in_total = in_both
    if counts_table.includes_regions_below or hand_table.includes_regions_below:
        as_counted = {by_its_hand: acronym for acronym, by_its_hand in written_by_hand.items()}
        parents = {
            as_counted.get(acronym, acronym): as_counted.get(parent, parent)
            for acronym, parent in hand_table.parents.items()
        }
        parents.update(counts_table.parents)
        in_total = [
            region
            for region in in_both
            if not any(above in written_by_hand for above in _above(region.acronym, parents))
        ]
    total = RegionCounts(
        acronym=_TOTAL,
        name=None,
        counted=math.fsum(region.counted or 0 for region in in_total),
        hand_counted=math.fsum(region.hand_counted or 0 for region in in_total),
    )
    return CountComparison(regions=(*in_both, *alone), total=total)


def _above(acronym: str, parents: Mapping[str, str]) -> list[str]:
    """The regions above a region, the nearest first, as far as the parents are known."""
    above: list[str] = []
    while acronym in parents and parents[acronym] not in above and parents[acronym] != acronym:
        acronym = parents[acronym]
        above.append(acronym)
    return above


def write_count_comparison(comparison: CountComparison, path: Path) -> None:
    """Write a comparison as a CSV file with the columns of ``COMPARISON_COLUMNS``.

    One row per region, in the order of ``comparison.regions``, then the
    total as the last row. A value a region does not have is an empty cell.

    Args:
        comparison: The comparison.
        path: The file to write; its directory exists.
    """
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(COMPARISON_COLUMNS)
        for region in (*comparison.regions, comparison.total):
            writer.writerow(_cells(region, relative="{!r}"))


def format_count_comparison(comparison: CountComparison) -> str:
    """Lay a comparison out for a terminal.

    Returns:
        A table with a line per region in both files and one for the total,
        then the regions matched whatever the case of their acronyms, and
        the regions in one file alone with the count each has.
    """
    in_both = [region for region in comparison.regions if region.present_in == "both"]
    table = [list(COMPARISON_COLUMNS[:-2])]
    table += [_cells(region, relative="{:.1%}")[:-2] for region in (*in_both, comparison.total)]
    widths = [max(len(row[index]) for row in table) for index in range(len(table[0]))]
    lines = [
        "  ".join(cell.ljust(width) for cell, width in zip(row, widths, strict=True)).rstrip()
        for row in table
    ]
    lines.append("")
    lines.append(f"{len(in_both)} regions in both files")
    folded = comparison.matched_whatever_their_case
    if folded:
        lines.append(
            "matched whatever their case: "
            + ", ".join(f"{region.acronym} ({region.hand_acronym} by hand)" for region in folded)
        )
    for heading, acronyms in (
        ("only in the counts", comparison.only_counted),
        ("only in the hand counts", comparison.only_hand_counted),
    ):
        if acronyms:
            listed = {region.acronym: region for region in comparison.regions}
            counts = (
                f"{acronym} ({_number(listed[acronym].counted, listed[acronym].hand_counted)})"
                for acronym in acronyms
            )
            lines.append(f"{heading}: " + ", ".join(counts))
    return "\n".join(lines)


def _pairs_whatever_their_case(counted: list[str], by_hand: list[str]) -> dict[str, str]:
    """Pair acronyms of the two files that differ in their case alone.

    Returns:
        Acronym of the count step -> acronym of the hand counts, for every
        spelling that one acronym of each list has and no second one.
    """
    spelled: dict[str, tuple[list[str], list[str]]] = {}
    for acronym in counted:
        spelled.setdefault(acronym.lower(), ([], []))[0].append(acronym)
    for acronym in by_hand:
        spelled.setdefault(acronym.lower(), ([], []))[1].append(acronym)
    return {
        ours[0]: theirs[0]
        for ours, theirs in spelled.values()
        if len(ours) == 1 and len(theirs) == 1
    }


def _first_of(names: tuple[str, ...], header: list[str]) -> int | None:
    """Index of the first of the names that the header has, whatever its case."""
    for name in names:
        if name.lower() in header:
            return header.index(name.lower())
    return None


def _acronym_of_id(stated: str, structure_map: StructureMap, path: Path, line: int) -> str:
    # A spreadsheet writes a whole number with a decimal point: 315.0.
    try:
        number = float(stated)
        entry = structure_map[int(number)] if number == int(number) else None
    except (ValueError, OverflowError, KeyError):
        entry = None
    if entry is None:
        raise CountTableError(
            f"{path.name}, line {line}: the atlas has no structure with the id {stated!r}"
        )
    return str(entry["acronym"])


def _count(stated: str, path: Path, line: int) -> float:
    try:
        count = float(stated)
    except ValueError:
        count = math.nan
    if not math.isfinite(count) or count < 0:
        raise CountTableError(
            f"{path.name}, line {line}: the count {stated!r} is not a number of zero or more"
        )
    return count


def _number(*values: float | None) -> str:
    """The first of the values that is there, without a fraction when it has none."""
    for value in values:
        if value is not None:
            return str(int(value)) if value == int(value) else repr(value)
    return ""


def _cells(region: RegionCounts, relative: str) -> list[str]:
    """The row of a region under ``COMPARISON_COLUMNS``; ``relative`` formats its relative error."""
    relative_error = region.relative_error
    return [
        region.acronym,
        region.name or "",
        _number(region.counted),
        _number(region.hand_counted),
        _number(region.absolute_error),
        "" if relative_error is None else relative.format(relative_error),
        region.present_in,
        region.hand_acronym or "",
    ]
