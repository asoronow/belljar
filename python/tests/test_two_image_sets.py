"""A project whose sections have an alignment image and a detection image."""

from __future__ import annotations

import dataclasses
import json
from typing import TYPE_CHECKING, Any

import pytest

from belljar.config import BelljarConfig
from belljar.io.project import PROJECT_FILE, Project, ProjectError, ProjectSettings
from belljar.pipeline.progress import NoProgress, stage
from belljar.pipeline.project_run import detection_pixel_size, plan, run_in_project
from belljar.pipeline.steps import project_params_model, step_class
from belljar.viewer.tile_status import tiles_status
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


def test_the_preview_is_the_sections_create_makes(
    tmp_path: Path, folders: tuple[Path, Path]
) -> None:
    stains, cells = folders

    shown = Project.preview(stains, cells)
    made = Project.create(tmp_path / "brain", stains, detection_images=cells)

    assert shown == made.state.sections
    assert [section.stem for section in shown] == ["s2", "s10"]


def test_a_max_projection_is_for_stacks_only(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    raw.mkdir()
    write_tiff(raw / "flat.tif")
    write_tiff(raw / "stack.tif", planes=2)
    folder = tmp_path / "brain"
    project = Project.create(folder, raw)
    config = BelljarConfig(home_dir=tmp_path / "home")

    counts = project.step_counts()
    projected = _run("max_projection", folder)
    told = {row["section"]: (row["outcome"], row["reason"]) for row in projected.sections}
    estimated = plan("estimate", Project.open(folder), config, _params("estimate", folder))

    assert counts["max_projection"] == {"pending": 1, "done": 0, "failed": 0}
    assert counts["estimate"]["pending"] == 2
    assert counts["sharpen"] == counts["detect"] == {"pending": 0, "done": 0, "failed": 0}
    assert told == {"flat": ("skipped", "not_a_stack"), "stack": ("done", None)}
    assert estimated.remaining == ["flat", "stack"]


def test_sharpen_and_detect_refuse_a_detection_stack_until_it_is_projected(
    tmp_path: Path, folders: tuple[Path, Path]
) -> None:
    stains, cells = folders
    folder = tmp_path / "brain"
    Project.create(folder, stains, detection_images=cells)
    config = BelljarConfig(home_dir=tmp_path / "home")

    refused = {step: _run(step, folder, make=_never) for step in ("sharpen", "detect")}
    _run("max_projection", folder)
    read = {
        step: plan(step, Project.open(folder), config, _params(step, folder)).planned[0].inputs
        for step in ("sharpen", "detect")
    }

    for result in refused.values():
        assert not result.success
        assert [(row["outcome"], row["reason"]) for row in result.sections] == [
            ("failed", "not_projected")
        ] * 2
        assert result.sections[0]["error"] == "Run max projection first: cells_a.tif is a stack"
    assert read["sharpen"] == read["detect"] == {"image": folder / "max_detection" / "s2.tif"}


def test_estimate_is_refused_while_an_alignment_image_is_an_unprojected_stack(
    tmp_path: Path,
) -> None:
    raw = tmp_path / "raw"
    raw.mkdir()
    write_tiff(raw / "flat.tif")
    write_tiff(raw / "stack.tif", planes=2)
    folder = tmp_path / "brain"
    Project.create(folder, raw)

    refused = _run("estimate", folder, make=_never)

    assert not refused.success and refused.reason == "not_projected"
    assert refused.errors == ["Run max projection first: stack.tif is a stack"]


def test_sharpen_writes_the_sharpened_detection_image_and_detect_then_reads_it(
    tmp_path: Path, folders: tuple[Path, Path]
) -> None:
    stains, cells = folders
    folder = tmp_path / "brain"
    Project.create(folder, stains, detection_images=cells)
    config = BelljarConfig(home_dir=tmp_path / "home")

    def read(step: str) -> tuple[Path, str]:
        planned = plan(step, Project.open(folder), config, _params(step, folder)).planned[0]
        return planned.inputs["image"], planned.digest

    _run("max_projection", folder)
    before = {step: read(step) for step in ("estimate", "detect")}
    sharpened = _run("sharpen", folder)
    written = folder / "sharpened_detection" / "s2.tif"

    assert sharpened.success and sharpened.metrics["sections_done"] == 2
    assert written.is_file() and not (folder / "sharpened").exists()
    assert before["detect"][0] == folder / "max_detection" / "s2.tif"
    assert read("detect")[0] == written and read("detect")[1] != before["detect"][1]
    assert read("estimate") == before["estimate"]


def test_estimate_and_align_never_read_a_sharpened_image(
    tmp_path: Path, folders: tuple[Path, Path]
) -> None:
    stains, _ = folders
    folder = tmp_path / "brain"
    project = Project.create(folder, stains, detection_images=stains)
    config = BelljarConfig(home_dir=tmp_path / "home")
    for name in ("sharpened", "sharpened_detection"):
        (folder / name).mkdir(exist_ok=True)
        write_tiff(folder / name / "s2.tif", synthetic.WIDTH, synthetic.HEIGHT)
    project.mark("sharpen", "s2", "done", {})
    alignments = [
        {"section_name": stem, "ap_position": 400.0, "x_angle": 0.0, "y_angle": 0.0}
        for stem in ("s2", "s10")
    ]

    def read(step: str, **asked: Any) -> Path:
        planned = plan(step, project, config, _params(step, folder, **asked)).planned
        return planned[0].inputs["image"]

    assert read("estimate") == read("align", alignments=alignments) == stains / "s2.png"
    assert read("detect") == folder / "sharpened_detection" / "s2.tif"
    assert _alignment_tiles(project) == {"s2": "none", "s10": "none"}
    assert build_tiles(project, None, NoProgress())["built"] == ["s2", "s10"]
    made_of = json.loads((folder / "tiles" / "s2" / "meta.json").read_text())["source"]
    assert made_of["kind"] == "source"


def test_steps_of_detection_are_refused_in_a_project_without_detection_images(
    tmp_path: Path, folders: tuple[Path, Path]
) -> None:
    folder = tmp_path / "brain"
    Project.create(folder, folders[0])

    for step in ("sharpen", "detect", "count", "collate"):
        with pytest.raises(ProjectError, match="no detection images"):
            _run(step, folder, make=_never)


def test_a_stage_of_the_work_is_reported_for_its_section(
    tmp_path: Path, folders: tuple[Path, Path]
) -> None:
    project = Project.create(tmp_path / "brain", folders[0], detection_images=folders[1])
    config = BelljarConfig(home_dir=tmp_path / "home")
    _run("max_projection", project.folder)
    told: list[tuple[int, str, str | None]] = []

    class Recording(NoProgress):
        def report(
            self, current: int, total: int, message: str, *, section: str | None = None
        ) -> None:
            told.append((current, message, section))

    def work(planned: Any) -> dict[str, Any]:
        stage("Refining")
        return {}

    run = plan("sharpen", Project.open(project.folder), config, _params("sharpen", project.folder))
    run.each(Recording(), "Sharpening", work)

    assert told[:2] == [(0, "Sharpening s2", "s2"), (0, "Refining", "s2")]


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
    written = written.replace(',"detection_multichannel":false', "")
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
    Project.create(folder, stains, detection_images=cells)
    config = BelljarConfig(home_dir=tmp_path / "home")

    def read(step: str) -> Path:
        opened = Project.open(folder)
        return plan(step, opened, config, _params(step, folder)).planned[0].inputs["image"]

    projected = _run("max_projection", folder)

    # The stains are PNGs and have no planes; the stacks of cells are projected.
    assert projected.success and not (folder / "max" / "s2.tif").exists()
    assert (folder / "max_detection" / "s2.tif").is_file()
    assert read("detect") == folder / "max_detection" / "s2.tif"
    assert read("sharpen") == read("detect") and read("estimate") == stains / "s2.png"
    assert _run("max_projection", folder, make=_never).success


def _alignment_tiles(project: Project) -> dict[str, Any]:
    return {stem: tiles for stem, (tiles, _) in tiles_status(project, None).items()}


def _detection_tiles(project: Project) -> dict[str, Any]:
    return {stem: tiles for stem, (_, tiles) in tiles_status(project, None).items()}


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

    before = _detection_tiles(project)
    built = build_tiles(project, ["s2"], NoProgress())
    again = build_tiles(project, ["s2"], NoProgress())

    assert before == {"s2": "none", "s10": "none"}
    assert (built["built"], again["current"]) == (["s2"], ["s2"])
    assert tiles_status(project, ["s2"]) == {"s2": ("current", "current")}
    assert _detection_tiles(project) == {"s2": "current", "s10": "none"}
    meta = json.loads((project.folder / "tiles_detection" / "s2" / "meta.json").read_text())
    assert (meta["width"], meta["height"]) == (64, 48)
    assert meta["source"]["path"] == str(cells / "cells_a.tif")
    assert _detection_tiles(alone) == {"s2": None, "s10": None}
