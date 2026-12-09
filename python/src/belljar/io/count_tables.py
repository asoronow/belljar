"""The tables the count and collate steps write, and the count files they read.

Tables
------
Every table is a CSV file whose first row names the columns and whose other
rows each hold one observation. A number is written without a unit, a value
that does not apply as an empty cell, and a truth value as ``true`` or
``false``.

``count_results.csv``, columns ``COUNT_TABLE_COLUMNS``
    One row per section, region and channel. ``channel`` is the position of
    the channel in the prediction file of the section, from 0. ``count`` and
    ``area_px`` of a region include those of every region below it.
    ``area_px`` is in pixels of the image the cells were detected on,
    ``area_um2`` in square micrometres and ``density_per_mm2`` in cells per
    square millimetre, empty for an area of zero. The cells outside the
    tissue of a section have a row of their own per channel, with the region
    id ``OUTSIDE_ID`` and the acronym ``OUTSIDE_ACRONYM``, and its
    ``parent_acronym``, ``depth`` and ``is_leaf`` empty.
``collated_results.csv``, columns ``COLLATED_COLUMNS``
    One row per region, channel and ``rollup``, added up over the sections
    that list the region; ``sections`` says how many did.
``colocalization.csv``, columns ``COLOCALIZATION_COLUMNS``
    One row per section and ordered pair of different channels.

The layout of earlier versions
------------------------------
Earlier versions wrote ``count_results.csv`` in blocks: for each section a
row with its name, a row ``Region Acronym, Region Name, Area (px), Channel
#0, ...`` and a row per region, closed by an empty row; then a ``Totals``
block and a ``Colocalization Matrix (by Section)`` block. A region of such a
file holds its own cells and, when layers were not counted, those of its
layers, but not those of the regions further below it. :func:`read_count_table`
reads the section blocks of such a file and says so in ``rollup``.
"""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    from collections.abc import Iterable
    from pathlib import Path

__all__ = [
    "COLLATED_COLUMNS",
    "COLOCALIZATION_COLUMNS",
    "COUNT_TABLE_COLUMNS",
    "OUTSIDE_ACRONYM",
    "OUTSIDE_ID",
    "OUTSIDE_NAME",
    "CollatedRow",
    "ColocalizationRow",
    "CountRow",
    "CountTable",
    "CountTableError",
    "Rollup",
    "density_per_mm2",
    "read_count_table",
    "write_collated_table",
    "write_colocalization_table",
    "write_count_table",
]

_REGION_COLUMNS = ("region_id", "acronym", "name", "parent_acronym", "depth", "is_leaf")
_MEASURE_COLUMNS = ("count", "area_px", "area_um2", "density_per_mm2")
COUNT_TABLE_COLUMNS = ("section", *_REGION_COLUMNS, "channel", *_MEASURE_COLUMNS)
COLLATED_COLUMNS = (*_REGION_COLUMNS, "channel", "sections", *_MEASURE_COLUMNS, "rollup")
COLOCALIZATION_COLUMNS = (
    "section",
    "channel_a",
    "channel_b",
    "method",
    "threshold",
    "count_a",
    "count_b",
    "colocalized",
    "share_of_a",
    "share_of_b",
)

OUTSIDE_ID = 0
OUTSIDE_ACRONYM = "outside"
OUTSIDE_NAME = "Outside tissue"

Rollup = Literal["full", "one_level"]
"""How far the counts of a region reach down the atlas.

``"full"``: a region includes every region below it. ``"one_level"``: the
layout of earlier versions, where a region includes at most its layers.
"""

_EARLIER_REGION_HEADER = "Region Acronym"
_EARLIER_CLOSING_BLOCKS = ("Totals", "Colocalization Matrix (by Section)")


class CountTableError(ValueError):
    """A file of counts does not hold a table of regions and their counts."""


def density_per_mm2(count: float, area_um2: float | None) -> float | None:
    """Cells per square millimetre; None without an area, or for an area of zero."""
    if not area_um2:
        return None
    return count / (area_um2 / 1e6)


@dataclass(frozen=True)
class CountRow:
    """The cells of one channel in one region of one section.

    Attributes:
        section: Name of the section.
        region_id: Id of the region in the atlas; None in a file that names
            its regions by acronym alone.
        acronym: Acronym of the region.
        name: Name of the region.
        parent_acronym: Acronym of the region above it; empty for a region
            with none, and where the file does not say.
        depth: Level of the region in the atlas, the root being 0; None where
            it does not apply or the file does not say.
        is_leaf: Whether no region below it is reported; None where it does
            not apply or the file does not say.
        channel: Position of the channel in the prediction file, from 0.
        count: Cells of the channel in the region.
        area_px: Pixels of the region in the section; None where the file
            does not say.
        area_um2: The same area in square micrometres; None where the size of
            a pixel is not known.
    """

    section: str
    region_id: int | None
    acronym: str
    name: str
    parent_acronym: str
    depth: int | None
    is_leaf: bool | None
    channel: int
    count: int
    area_px: int | None
    area_um2: float | None

    @property
    def density_per_mm2(self) -> float | None:
        return density_per_mm2(self.count, self.area_um2)


@dataclass(frozen=True)
class CollatedRow:
    """The cells of one channel in one region, added up over sections.

    Attributes:
        region_id: Id of the region in the atlas; None for an acronym the
            atlas does not have.
        acronym: Acronym of the region.
        name: Name of the region.
        parent_acronym: Acronym of the region above it; empty for a region
            with none, and where it is not known.
        depth: Level of the region in the atlas; None where it is not known.
        is_leaf: Whether no region below it is reported; None where it is
            not known.
        channel: Position of the channel in the prediction files, from 0.
        sections: Sections that list the region for the channel.
        count: Cells of the channel in the region, over those sections.
        area_px: Pixels of the region over those sections; None when none of
            them states an area.
        area_um2: The same area in square micrometres; None when a section
            among them does not state it.
        rollup: How far the counts reach down the atlas.
    """

    region_id: int | None
    acronym: str
    name: str
    parent_acronym: str
    depth: int | None
    is_leaf: bool | None
    channel: int
    sections: int
    count: int
    area_px: int | None
    area_um2: float | None
    rollup: Rollup

    @property
    def density_per_mm2(self) -> float | None:
        return density_per_mm2(self.count, self.area_um2)


@dataclass(frozen=True)
class ColocalizationRow:
    """How many cells of one channel have a cell of another channel on them, in one section.

    Attributes:
        section: Name of the section.
        channel_a: The channel whose cells are asked about.
        channel_b: The channel they are matched against.
        method: Name of the rule by which two cells count as one.
        threshold: The threshold of the rule; None for a rule without one.
        count_a: Cells of ``channel_a`` in the section.
        count_b: Cells of ``channel_b`` in the section.
        colocalized: Cells of ``channel_a`` that the rule matches with at
            least one cell of ``channel_b``. Several cells of ``channel_a``
            may be matched with the same cell of ``channel_b``.
    """

    section: str
    channel_a: int
    channel_b: int
    method: str
    threshold: float | None
    count_a: int
    count_b: int
    colocalized: int

    @property
    def share_of_a(self) -> float | None:
        """``colocalized`` over ``count_a``; None when the channel has no cell."""
        return self.colocalized / self.count_a if self.count_a else None

    @property
    def share_of_b(self) -> float | None:
        """``colocalized`` over ``count_b``; None when the channel has no cell.

        Above 1 when more cells of ``channel_a`` are matched than
        ``channel_b`` has cells.
        """
        return self.colocalized / self.count_b if self.count_b else None


@dataclass(frozen=True)
class CountTable:
    """The rows of a count file and how far their counts reach down the atlas."""

    rows: tuple[CountRow, ...]
    rollup: Rollup


def write_count_table(path: Path, rows: Iterable[CountRow]) -> None:
    """Write ``count_results.csv``: the header, then the rows in the order given."""
    _write(
        path,
        COUNT_TABLE_COLUMNS,
        (
            (
                row.section,
                row.region_id,
                row.acronym,
                row.name,
                row.parent_acronym,
                row.depth,
                row.is_leaf,
                row.channel,
                row.count,
                row.area_px,
                row.area_um2,
                row.density_per_mm2,
            )
            for row in rows
        ),
    )


def write_collated_table(path: Path, rows: Iterable[CollatedRow]) -> None:
    """Write ``collated_results.csv``: the header, then the rows in the order given."""
    _write(
        path,
        COLLATED_COLUMNS,
        (
            (
                row.region_id,
                row.acronym,
                row.name,
                row.parent_acronym,
                row.depth,
                row.is_leaf,
                row.channel,
                row.sections,
                row.count,
                row.area_px,
                row.area_um2,
                row.density_per_mm2,
                row.rollup,
            )
            for row in rows
        ),
    )


def write_colocalization_table(path: Path, rows: Iterable[ColocalizationRow]) -> None:
    """Write ``colocalization.csv``: the header, then the rows in the order given."""
    _write(
        path,
        COLOCALIZATION_COLUMNS,
        (
            (
                row.section,
                row.channel_a,
                row.channel_b,
                row.method,
                row.threshold,
                row.count_a,
                row.count_b,
                row.colocalized,
                row.share_of_a,
                row.share_of_b,
            )
            for row in rows
        ),
    )


def read_count_table(path: Path) -> CountTable:
    """Read a count file, as the count step writes it or in the layout of earlier versions.

    A file whose first row names the columns of ``COUNT_TABLE_COLUMNS`` is
    the table of the count step. A file whose first row names a section and
    whose second starts with ``Region Acronym`` is in the layout of earlier
    versions.

    Raises:
        OSError: If the file cannot be read.
        CountTableError: If the file is in neither layout, a cell that has
            to hold a number does not, a row names no region, or two rows
            have the same section, region and channel. The message names the
            file and the line.
    """
    with path.open(newline="", encoding="utf-8-sig") as file:
        rows = [[cell.strip() for cell in row] for row in csv.reader(file)]
    numbered = [(line, row) for line, row in enumerate(rows, start=1) if any(row)]
    if numbered and set(COUNT_TABLE_COLUMNS) <= set(numbered[0][1]):
        return CountTable(_table_rows(path, numbered), "full")
    if (
        len(numbered) > 1
        and len(list(filter(None, numbered[0][1]))) == 1
        and numbered[1][1][0] == _EARLIER_REGION_HEADER
    ):
        return CountTable(_earlier_rows(path, rows), "one_level")
    raise CountTableError(
        f"{path.name} is not a count file: its first row neither names the columns "
        f"{', '.join(COUNT_TABLE_COLUMNS)} nor a section above a row that starts with "
        f"'{_EARLIER_REGION_HEADER}'"
    )


def _table_rows(path: Path, numbered: list[tuple[int, list[str]]]) -> tuple[CountRow, ...]:
    header = numbered[0][1]
    read = _Rows()
    for line, row in numbered[1:]:
        cells = {column: "" for column in COUNT_TABLE_COLUMNS}
        cells.update(zip(header, row, strict=False))
        where = f"{path.name}, line {line}"
        read.add(
            line,
            where,
            CountRow(
                section=cells["section"],
                region_id=_whole(cells["region_id"], where, "region_id"),
                acronym=cells["acronym"],
                name=cells["name"],
                parent_acronym=cells["parent_acronym"],
                depth=_whole(cells["depth"], where, "depth"),
                is_leaf=_truth(cells["is_leaf"], where),
                channel=_from_zero(_whole(cells["channel"], where, "channel"), where, "channel"),
                count=_from_zero(_whole(cells["count"], where, "count"), where, "count"),
                area_px=_whole(cells["area_px"], where, "area_px"),
                area_um2=_number(cells["area_um2"], where, "area_um2"),
            ),
        )
    return tuple(read.rows)


def _earlier_rows(path: Path, rows: list[list[str]]) -> tuple[CountRow, ...]:
    read = _Rows()
    section: str | None = None
    in_regions = False
    for line, row in enumerate(rows, start=1):
        where = f"{path.name}, line {line}"
        if not any(row):
            section, in_regions = None, False
        elif row[0] in _EARLIER_CLOSING_BLOCKS:
            break
        elif row[0] == _EARLIER_REGION_HEADER:
            in_regions = True
        elif not in_regions:
            section = row[0]
        elif section is not None:
            area = _whole(row[2] if len(row) > 2 else "", where, "Area (px)")
            for channel, stated in enumerate(cell for cell in row[3:] if cell):
                column = f"Channel #{channel}"
                read.add(
                    line,
                    where,
                    CountRow(
                        section=section,
                        region_id=None,
                        acronym=row[0],
                        name=row[1] if len(row) > 1 else "",
                        parent_acronym="",
                        depth=None,
                        is_leaf=None,
                        channel=channel,
                        count=_from_zero(_whole(stated, where, column), where, column),
                        area_px=area,
                        area_um2=None,
                    ),
                )
    return tuple(read.rows)


class _Rows:
    """The rows read from one file so far, each of another section, region and channel."""

    def __init__(self) -> None:
        self.rows: list[CountRow] = []
        self._lines: dict[tuple[str, int | str, int], int] = {}

    def add(self, line: int, where: str, row: CountRow) -> None:
        if row.region_id is None and not row.acronym:
            raise CountTableError(f"{where}: the row names no region")
        region = row.acronym if row.region_id is None else row.region_id
        first = self._lines.setdefault((row.section, region, row.channel), line)
        if first != line:
            raise CountTableError(f"{where}: line {first} has the same section, region and channel")
        self.rows.append(row)


def _from_zero(value: int | None, where: str, column: str) -> int:
    """A number every row has to state, and that is zero or more."""
    if value is None:
        raise CountTableError(f"{where}: the row has no {column}")
    if value < 0:
        raise CountTableError(f"{where}: {column} {value} is below zero")
    return value


def _whole(stated: str, where: str, column: str) -> int | None:
    """The whole number of a cell, which a spreadsheet may have written as ``315.0``."""
    number = _number(stated, where, column)
    if number is None:
        return None
    if number != int(number):
        raise CountTableError(f"{where}: {column} {stated!r} is not a whole number")
    return int(number)


def _number(stated: str, where: str, column: str) -> float | None:
    if not stated:
        return None
    try:
        number = float(stated)
    except ValueError:
        number = math.nan
    if not math.isfinite(number):
        raise CountTableError(f"{where}: {column} {stated!r} is not a number")
    return number


def _truth(stated: str, where: str) -> bool | None:
    if not stated:
        return None
    if stated.lower() in ("true", "false"):
        return stated.lower() == "true"
    raise CountTableError(f"{where}: is_leaf {stated!r} is neither true nor false")


def _cell(value: str | bool | int | float | None) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        # Twelve digits drop what binary fractions add to a product such as 10000 * 0.65**2.
        return format(value, ".12g")
    return str(value)


def _write(
    path: Path,
    columns: tuple[str, ...],
    rows: Iterable[tuple[str | bool | int | float | None, ...]],
) -> None:
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(columns)
        writer.writerows([_cell(value) for value in row] for row in rows)
