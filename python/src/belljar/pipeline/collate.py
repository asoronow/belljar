"""Results collation pipeline step.

Adds the counts of a project up over its sections into
``collated_results.csv``, one row per region and channel, which
`belljar.io.count_tables` describes.

`collate_counts` also reads a count file in the layout of earlier versions.
Its regions hold their own cells but not those of the regions below them, so
its rows are kept apart from the others under the ``rollup`` ``one_level``,
they have no area in square micrometres and no density, and their region
columns are looked up in the atlas by acronym.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from belljar.atlas.hierarchy import RegionHierarchy
from belljar.io.atomic import written_whole
from belljar.io.count_tables import (
    OUTSIDE_ID,
    CollatedRow,
    read_count_table,
    write_collated_table,
)
from belljar.pipeline.base import PipelineStep
from belljar.pipeline.params import CollateParams
from belljar.pipeline.progress import StepError
from belljar.types import StepResult

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from pathlib import Path

    from belljar.atlas.hierarchy import Region
    from belljar.io.count_tables import CountRow, Rollup
    from belljar.pipeline.progress import Progress
    from belljar.pipeline.project_run import ProjectRun

logger = logging.getLogger(__name__)

COLLATED_RESULTS_NAME = "collated_results.csv"

_ROLLUPS: tuple[Rollup, ...] = ("full", "one_level")


@dataclass
class _Sum:
    """One row of the collated table while the count rows are added to it."""

    row: CountRow
    region: Region | None
    sections: set[tuple[int, str]] = field(default_factory=set)
    count: int = 0
    areas_px: list[int] = field(default_factory=list)
    areas_um2: list[float | None] = field(default_factory=list)


def collate_counts(
    inputs: Sequence[Path],
    structure_map: Mapping[int, Mapping[str, Any]],
    include_layers: bool = False,
) -> list[CollatedRow]:
    """Add count files up over their sections, per region and channel.

    The region columns of a row are those of the atlas where it has the
    region, by id or, for a file in the layout of earlier versions, by
    acronym; otherwise they are the ones the file gives.

    Args:
        inputs: ``count_results.csv`` files of the count step, in either
            layout. Sections of the same name in two files are two sections.
        structure_map: Structure id -> entry with ``name``, ``acronym`` and
            ``id_path``, of the atlas the regions are named in.
        include_layers: Whether layers keep rows of their own. When False,
            the row of a layer is left out of a table whose regions include
            the regions below them, and in the layout of earlier versions
            its cells, but not its area, are added to the area above it.

    Returns:
        The rows: those of ``rollup`` ``full`` first, the regions of the
        atlas from the root down, then the regions it does not have by
        acronym and the cells outside the tissue.

    Raises:
        OSError: If a file cannot be read.
        ValueError: If a file is given twice, whichever way its path is
            written.
        belljar.io.count_tables.CountTableError: If a file is refused.
    """
    resolved = [path.resolve() for path in inputs]
    twice = sorted({str(path) for path in resolved if resolved.count(path) > 1})
    if twice:
        raise ValueError("A count file is given twice: " + ", ".join(twice))
    hierarchy = RegionHierarchy(structure_map, include_layers)
    sums: dict[tuple[Rollup, int | str, int], _Sum] = {}
    for index, path in enumerate(inputs):
        table = read_count_table(path)
        for row in table.rows:
            folded = False
            if row.region_id == OUTSIDE_ID:
                region = None
            elif row.region_id is not None:
                region = hierarchy.region_of_label(row.region_id)
                if region is not None and region.region_id != row.region_id:
                    continue
            else:
                region = hierarchy.region_of_acronym(row.acronym)
                folded = region is not None and region.acronym != row.acronym
            if region is not None:
                key: int | str = region.region_id
            else:
                key = row.acronym if row.region_id is None else row.region_id
            total = sums.setdefault((table.rollup, key, row.channel), _Sum(row, region))
            total.sections.add((index, row.section))
            total.count += row.count
            if not folded:
                if row.area_px is not None:
                    total.areas_px.append(row.area_px)
                total.areas_um2.append(row.area_um2)

    ordered = sorted(
        sums.items(), key=lambda item: (_ROLLUPS.index(item[0][0]), *_place(item[1]), item[0][2])
    )
    return [_collated(rollup, channel, total) for (rollup, _, channel), total in ordered]


def _place(total: _Sum) -> tuple[int, tuple[int, ...], str]:
    """Tell where a row stands among those of its rollup: atlas regions, other regions, outside."""
    if total.region is not None:
        return (0, total.region.path, "")
    return (2 if total.row.region_id == OUTSIDE_ID else 1, (), total.row.acronym)


def _collated(rollup: Rollup, channel: int, total: _Sum) -> CollatedRow:
    region, row = total.region, total.row
    stated_um2 = [area for area in total.areas_um2 if area is not None]
    return CollatedRow(
        region_id=region.region_id if region else row.region_id,
        acronym=region.acronym if region else row.acronym,
        name=region.name if region else row.name,
        parent_acronym=region.parent_acronym if region else row.parent_acronym,
        depth=region.depth if region else row.depth,
        is_leaf=region.is_leaf if region else row.is_leaf,
        channel=channel,
        sections=len(total.sections),
        count=total.count,
        area_px=sum(total.areas_px) if total.areas_px else None,
        area_um2=(
            sum(stated_um2) if stated_um2 and len(stated_um2) == len(total.areas_um2) else None
        ),
        rollup=rollup,
    )


class CollateStep(PipelineStep[CollateParams]):
    """Collate counting results across sections into a summary."""

    def run_sections(
        self, progress: Progress, params: CollateParams, run: ProjectRun
    ) -> StepResult:
        """Collate the table of the counts of a project into its ``counts`` folder.

        The table is small and is written anew by every run; the project
        keeps no state of it.
        """
        counts = run.project.folder / "counts"
        table = counts / "count_results.csv"
        progress.raise_if_cancelled()
        progress.report(0, 2, "Collating results")
        try:
            rows = collate_counts(
                [table], self.atlas_provider.structure_map, params.include_layers
            )
        except (OSError, ValueError) as error:
            logger.exception("Collation failed")
            raise StepError(str(error)) from error
        if not rows:
            raise StepError(f"No region has a row in {table.name}")
        output_path = counts / COLLATED_RESULTS_NAME
        with written_whole(output_path) as part:
            write_collated_table(part, rows)
        progress.report(2, 2, "Done")

        in_regions = [row for row in rows if row.region_id != OUTSIDE_ID]
        return StepResult(
            success=True,
            output_path=str(output_path),
            sections=[],
            metrics={
                "total_count": sum(
                    row.count
                    for row in in_regions
                    if row.rollup == "one_level" or not row.parent_acronym
                ),
                "regions_with_counts": len(
                    {(row.rollup, row.acronym) for row in in_regions if row.count > 0}
                ),
            },
        )
