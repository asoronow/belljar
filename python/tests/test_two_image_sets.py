"""A project whose sections have an alignment image and a detection image."""

from __future__ import annotations

import dataclasses
import json
from typing import TYPE_CHECKING, Any

import pytest

from belljar.config import BelljarConfig
from belljar.io.project import PROJECT_FILE, Project, ProjectError, ProjectSettings
from belljar.pipeline.progress import NoProgress
from belljar.pipeline.project_run import detection_pixel_size, plan, run_in_project
from belljar.pipeline.steps import project_params_model, step_class
from belljar.viewer.tile_status import detection_tiles_status, tiles_status
from belljar.viewer.tiles import build_tiles
from tests import count_synthetic as synthetic
from tests.project_images import write_png, write_tiff

if TYPE_CHECKING:
    from pathlib import Path

SCALE = 20


@pytest.fixture
def folders(tmp_path: Path) -> tuple[Path, Path]:
    """Two stain images and two stacks of cells, named apart and not in the order written."""
    stains, cells = tmp_path / "dapi", tmp_path / "cells"
    stains.mkdir()
    cells.mkdir()
    for name in ("s10", "s2"):
        write_png(stains / f"{name}.png", synthetic.WIDTH, synthetic.HEIGHT)
    for name in ("cells_b", "cells_a"):
        write_tiff(cells / f"{name}.tif", 64, 48, planes=2)
    return stains, cells


def _params(name: str, folder: Path, **asked: Any) -> Any:
    return project_params_model(name).model_validate({"project": folder, **asked})


def _run(name: str, folder: Path, make: Any = None, **asked: Any) -> Any:
    config = BelljarConfig(home_dir=folder.parent / "home")
    return run_in_project(
        name, config, _params(name, folder, **asked), NoProgress(), make or step_class(name)
    )


def test_detection_images_are_paired_in_natural_order_and_the_pairing_is_kept(
    tmp_path: Path, folders: tuple[Path, Path]
) -> None:
    stains, cells = folders

    Project.create(tmp_path / "brain", stains, detection_images=cells)
    sections = Project.open(tmp_path / "brain").state.sections

    assert [(s.stem, s.detection.source if s.detection else None) for s in sections] == [
        ("s2", str(cells / "cells_a.tif")),
        ("s10", str(cells / "cells_b.tif")),
    ]
    held = sections[0].detection
    assert held is not None
    assert (held.width, held.height, held.bit_depth) == (64, 48, 16)
    assert (sections[0].width, sections[0].height) == (synthetic.WIDTH, synthetic.HEIGHT)


def test_sets_of_different_number_are_refused_and_a_project_of_version_1_is_read(
    tmp_path: Path, folders: tuple[Path, Path]
) -> None:
    stains, cells = folders
    (cells / "cells_b.tif").unlink()

    with pytest.raises(ProjectError, match="2 alignment images and 1 detection images"):
        Project.create(tmp_path / "refused", stains, detection_images=cells)
    Project.create(tmp_path / "old", stains)
    file = tmp_path / "old" / PROJECT_FILE
    written = file.read_text().replace(',"detection":null', "")
    written = written.replace('"detection_pixel_size_um":null,', "")
    file.write_text(written.replace('"schema_version":2', '"schema_version":1'))
    old = Project.open(tmp_path / "old")

    assert not (tmp_path / "refused").exists()
    assert '"schema_version":1' in file.read_text() and "detection" not in file.read_text()
    assert [section.detection for section in old.state.sections] == [None, None]
    old.mark("sharpen", "s2", "done", {})
    assert '"schema_version":2' in file.read_text()


def test_each_step_reads_the_image_it_is_for(tmp_path: Path, folders: tuple[Path, Path]) -> None:
    stains, cells = folders
    folder = tmp_path / "brain"
    project = Project.create(folder, stains, detection_images=cells)
    config = BelljarConfig(home_dir=tmp_path / "home")

    def read(step: str) -> Path:
        return plan(step, project, config, _params(step, folder)).planned[0].inputs["image"]

    before = read("detect")
    projected = _run("max_projection", folder)

    # The stains are PNGs and have no planes; the stacks of cells are projected.
    assert projected.success and not (folder / "max" / "s2.tif").exists()
    assert (folder / "max_detection" / "s2.tif").is_file()
    assert before == cells / "cells_a.tif"
    assert read("detect") == folder / "max_detection" / "s2.tif"
    assert read("sharpen") == read("estimate") == stains / "s2.png"
    assert _run("max_projection", folder, make=_never).success


def _never(config: BelljarConfig) -> Any:
    raise AssertionError("the step was made though no section was left to do")


def test_areas_are_in_micrometres_of_the_detection_image_twenty_times_finer(
    tmp_path: Path,
) -> None:
    stains, cells = tmp_path / "dapi", tmp_path / "cells"
    stains.mkdir()
    cells.mkdir()
    write_png(stains / "s1.png", synthetic.WIDTH, synthetic.HEIGHT)
    write_png(cells / "c1.png", synthetic.WIDTH * SCALE, synthetic.HEIGHT * SCALE)
    folder = tmp_path / "brain"
    project = Project.create(
        folder, stains, detection_images=cells, settings=ProjectSettings(pixel_size_um=10.0)
    )
    fine = [
        dataclasses.replace(
            channel,
            boxes=[[edge * SCALE for edge in box] for box in channel.boxes],
            image_width=synthetic.WIDTH * SCALE,
            image_height=synthetic.HEIGHT * SCALE,
        )
        for channel in synthetic.detections()
    ]
    synthetic.write_labels(folder / "annotations", "s1", synthetic.labels())
    synthetic.write_detections(folder / "detections", "s1", fine)
    project.mark("align", "s1", "done", {})

    result = _run(
        "count",
        folder,
        make=lambda c: step_class("count")(c, atlas_provider=synthetic.atlas()),
        include_layers=True,
    )

    rows = synthetic.read_table(folder / "counts" / "count_results.csv")
    layer = next(
        row for row in rows if row["region_id"] == str(synthetic.LAYER_1) and row["channel"] == "0"
    )
    assert result.success
    assert detection_pixel_size(project, project.state.sections[0]) == 0.5
    # A band 100 by 100 pixels of the labels: a square millimetre, read by 400 times the pixels.
    assert int(layer["area_px"]) == 100 * 100 * SCALE * SCALE
    assert float(layer["area_um2"]) == pytest.approx(1_000_000.0)
    assert int(layer["count"]) == synthetic.CELLS[0][synthetic.LAYER_1]
    stated = project.state.settings.model_copy(update={"detection_pixel_size_um": 0.25})
    project.set_settings(stated)
    assert detection_pixel_size(project, project.state.sections[0]) == 0.25


def test_tiles_are_built_and_told_of_for_both_images(
    tmp_path: Path, folders: tuple[Path, Path]
) -> None:
    stains, cells = folders
    alone = Project.create(tmp_path / "alone", stains)
    project = Project.create(tmp_path / "brain", stains, detection_images=cells)

    before = detection_tiles_status(project, None)
    built = build_tiles(project, ["s2"], NoProgress())
    again = build_tiles(project, ["s2"], NoProgress())

    assert before == {"s2": "none", "s10": "none"}
    assert (built["built"], again["current"]) == (["s2"], ["s2"])
    assert tiles_status(project, ["s2"]) == {"s2": "current"}
    assert detection_tiles_status(project, None) == {"s2": "current", "s10": "none"}
    meta = json.loads((project.folder / "tiles_detection" / "s2" / "meta.json").read_text())
    assert (meta["width"], meta["height"]) == (64, 48)
    assert meta["source"]["path"] == str(cells / "cells_a.tif")
    assert detection_tiles_status(alone, None) == {"s2": None, "s10": None}
