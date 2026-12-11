"""A project edited after it was made: its settings and its detection images."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import pytest
import tifffile

from belljar.config import BelljarConfig
from belljar.detection.detector import detection_planes
from belljar.io.project import Project, ProjectError, ProjectSettings
from belljar.pipeline.progress import NoProgress
from belljar.pipeline.project_run import plan, run_in_project
from belljar.pipeline.sharpen import sharpen_image
from belljar.pipeline.steps import params_model, step_class
from belljar.server import BelljarServer
from tests.project_images import write_png, write_tiff
from tests.server_client import Client

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

    from belljar.io.project import StepName
    from belljar.types import StepResult


@pytest.fixture
def config(tmp_path: Path) -> BelljarConfig:
    return BelljarConfig(home_dir=tmp_path / "home")


@pytest.fixture
def client(config: BelljarConfig) -> Iterator[Client]:
    with Client(BelljarServer(config)) as client:
        yield client


def _images(folder: Path, names: list[str]) -> Path:
    folder.mkdir()
    for name in names:
        if name.endswith(".png"):
            write_png(folder / name)
        else:
            write_tiff(folder / name, planes=2)
    return folder


def _finish(project: Project, config: BelljarConfig, *steps: StepName) -> None:
    """Mark steps done for every section they apply to, as a run of each would have."""
    for step in steps:
        params = params_model(step)(project=project.folder)
        for planned in plan(step, project, config, params).planned:
            planned.output.parent.mkdir(parents=True, exist_ok=True)
            planned.output.touch()
            project.mark(step, planned.stem, "done", {"digest": planned.digest})
            if step == "estimate":
                (planned.output.parent / f"{planned.stem}.json").touch()


def _result(client: Client, method: str, **params: Any) -> Any:
    response = client.call(method, params)
    assert "error" not in response, response
    return response["result"]


def _done(status: dict[str, Any]) -> dict[str, int]:
    """How many sections each step stands for: those done less those to do again."""
    return {
        step: counts["done"] - len(status["due"].get(step, []))
        for step, counts in status["steps"].items()
    }


def test_a_changed_setting_makes_the_steps_that_read_it_due(
    tmp_path: Path, config: BelljarConfig, client: Client
) -> None:
    stains = _images(tmp_path / "dapi", ["s1.png", "s2.png"])
    folder = tmp_path / "brain"
    project = Project.create(folder, stains, detection_images=stains)
    _finish(project, config, "estimate", "align", "detect", "count")
    at = str(folder)

    def redo(**settings: Any) -> list[str]:
        return _result(client, "project.preview_edit", folder=at, settings=settings)["redo"]

    before = _result(client, "project.status", folder=at)
    half, pixel = redo(hemispheres="left"), redo(pixel_size_um=0.5)
    _result(client, "project.set_settings", folder=at, settings={"pixel_size_um": 0.5})
    after = _result(client, "project.status", folder=at)

    assert before["due"] == {} and redo() == []
    assert half == ["estimate", "align", "count"]
    assert pixel == ["count"]
    assert after["due"] == {"count": ["s1", "s2"]}
    assert after["steps"] == before["steps"]


def test_another_name_makes_no_step_due(
    tmp_path: Path, config: BelljarConfig, client: Client
) -> None:
    stains = _images(tmp_path / "dapi", ["s1.png", "s2.png"])
    folder = tmp_path / "brain"
    project = Project.create(folder, stains, detection_images=stains)
    _finish(project, config, "sharpen", "estimate", "align", "detect", "count")
    at = str(folder)
    before = _result(client, "project.status", folder=at)

    _result(client, "project.rename", folder=at, name="Left hemispheres")
    after = _result(client, "project.status", folder=at)

    assert after["name"] == "Left hemispheres"
    assert after["due"] == {} and after["steps"] == before["steps"]
    assert _result(client, "project.preview_edit", folder=at)["redo"] == []


def test_a_changed_step_setting_is_kept_and_makes_that_step_and_the_later_ones_due(
    tmp_path: Path, config: BelljarConfig, client: Client
) -> None:
    stains = _images(tmp_path / "dapi", ["s1.png", "s2.png"])
    folder = tmp_path / "brain"
    project = Project.create(folder, stains, detection_images=stains)
    _finish(project, config, "sharpen", "estimate", "align", "detect", "count")
    at = str(folder)

    def redo(**settings: Any) -> list[str]:
        return _result(client, "project.preview_edit", folder=at, settings=settings)["redo"]

    unchanged = redo()
    sharpen, detect = redo(sharpen={"radius": 5.0}), redo(detect={"model": "nuclei"})
    count = redo(count={"colocalization_method": "iou", "colocalization_threshold": 0.4})
    _result(client, "project.set_settings", folder=at, settings={"detect": {"confidence": 0.3}})
    opened = _result(client, "project.open", folder=at)

    assert unchanged == []
    assert sharpen == ["sharpen", "detect", "count"]
    assert detect == ["detect", "count"]
    assert count == ["count"]
    assert opened["settings"]["detect"]["confidence"] == 0.3
    assert opened["settings"]["detect"]["tile_size"] is None
    in_force = opened["step_settings"]["detect"]
    assert (in_force["confidence"], in_force["tile_size"]) == (0.3, 640)
    due = _result(client, "project.status", folder=at)["due"]
    assert due == {"detect": ["s1", "s2"], "count": ["s1", "s2"]}


def test_detection_images_added_are_paired_and_detection_then_applies(
    tmp_path: Path, client: Client
) -> None:
    stains = _images(tmp_path / "dapi", ["s10.png", "s2.png"])
    cells = _images(tmp_path / "cells", ["b.tif", "a.tif"])
    folder = tmp_path / "brain"
    Project.create(folder, stains)
    asked = {"folder": str(folder), "detection_images": str(cells)}

    shown = _result(client, "project.preview_edit", **asked)
    before = _result(client, "project.status", folder=str(folder))
    saved = _result(client, "project.set_detection_images", **asked)
    after = _result(client, "project.status", folder=str(folder))

    paired = [(section["stem"], section["detection"]["source"]) for section in saved["sections"]]
    assert paired == [("s2", str(cells / "a.tif")), ("s10", str(cells / "b.tif"))]
    previewed = [(section["stem"], section["detection"]["source"]) for section in shown["sections"]]
    assert previewed == paired and shown["redo"] == []
    assert shown["sections"][0]["detection"]["size"] == {"level": "ok", "reason": None}
    assert before["steps"]["detect"]["pending"] == 0
    assert after["steps"]["detect"]["pending"] == 2 and after["steps"]["count"]["pending"] == 2


def test_detection_images_of_another_number_are_refused(tmp_path: Path, client: Client) -> None:
    stains = _images(tmp_path / "dapi", ["s1.png", "s2.png"])
    cells = _images(tmp_path / "cells", ["a.tif"])
    folder = tmp_path / "brain"
    Project.create(folder, stains)
    asked = {"folder": str(folder), "detection_images": str(cells)}

    for method in ("project.preview_edit", "project.set_detection_images"):
        refused = client.call(method, asked)

        assert "2 alignment images and 1 detection images" in refused["error"]["message"]
    assert Project.open(folder).state.sections[0].detection is None


def test_detection_images_replaced_have_their_steps_done_again_and_keep_their_files(
    tmp_path: Path, config: BelljarConfig, client: Client
) -> None:
    stains = _images(tmp_path / "dapi", ["s1.png"])
    cells = _images(tmp_path / "cells", ["a.png"])
    others = _images(tmp_path / "others", ["b.png"])
    folder = tmp_path / "brain"
    project = Project.create(folder, stains, detection_images=cells)
    _finish(project, config, "sharpen", "estimate", "align", "detect", "count")
    asked = {"folder": str(folder), "detection_images": str(others)}

    redo = _result(client, "project.preview_edit", **asked)["redo"]
    _result(client, "project.set_detection_images", **asked)
    after = _result(client, "project.status", folder=str(folder))
    edited = Project.open(folder)
    read = plan("detect", edited, config, params_model("detect")(project=folder))

    assert redo == ["sharpen", "detect", "count"]
    assert _done(after) == {**dict.fromkeys(after["steps"], 0), "estimate": 1, "align": 1}
    # What was sharpened of the image before stays on disk and is not read as the new one.
    assert (folder / "sharpened_detection" / "s1.tif").is_file()
    assert read.planned[0].inputs["image"] == others / "b.png"


def test_detection_images_removed_leave_the_detection_steps_not_used(
    tmp_path: Path, config: BelljarConfig, client: Client
) -> None:
    stains = _images(tmp_path / "dapi", ["s1.png"])
    folder = tmp_path / "brain"
    project = Project.create(folder, stains, detection_images=stains)
    _finish(project, config, "estimate", "align", "detect", "count")
    asked = {"folder": str(folder), "detection_images": None}

    redo = _result(client, "project.preview_edit", **asked)["redo"]
    _result(client, "project.set_detection_images", **asked)
    after = _result(client, "project.status", folder=str(folder))

    unused = {"pending": 0, "done": 0, "failed": 0}
    assert redo == [] and after["due"] == {}
    assert all(after["steps"][step] == unused for step in ("sharpen", "detect", "count"))
    assert after["steps"]["align"]["done"] == 1
    assert (folder / "detections" / "s1.json").is_file()


def test_an_alignment_image_of_several_channels_is_refused_and_a_stack_is_not(
    tmp_path: Path, client: Client
) -> None:
    stains = tmp_path / "dapi"
    stains.mkdir()
    write_tiff(stains / "s1.tif", planes=3)
    tifffile.imwrite(
        stains / "s2.tif", np.zeros((2, 6, 8), np.uint16), metadata={"axes": "CYX"}, ome=True
    )

    shown = _result(client, "project.preview", images=str(stains))

    assert [section["format"] for section in shown["sections"]] == [
        {"ok": True, "reason": None},
        {"ok": False, "reason": "Alignment images need one channel"},
    ]
    with pytest.raises(ProjectError, match=r"s2\.tif: Alignment images need one channel\."):
        Project.create(tmp_path / "brain", stains)


def test_a_detection_tiff_is_taken_with_channels_as_planes_and_refused_as_rgb(
    tmp_path: Path, client: Client
) -> None:
    stains = _images(tmp_path / "dapi", ["s1.png"])
    folder = tmp_path / "brain"
    Project.create(folder, stains)
    planes, rgb = tmp_path / "planes", tmp_path / "rgb"
    planes.mkdir()
    rgb.mkdir()
    channels = np.random.default_rng(0).integers(0, 255, (2, 48, 64), np.uint8)
    tifffile.imwrite(planes / "c1.tif", channels, metadata={"axes": "CYX"}, ome=True)
    tifffile.imwrite(rgb / "c1.tif", np.zeros((6, 8, 3), np.uint8), photometric="rgb")
    edit = {"folder": str(folder)}

    taken = _result(
        client,
        "project.preview_edit",
        **edit,
        detection_images=str(planes),
        settings={"detection_multichannel": True},
    )
    shown = _result(client, "project.preview_edit", **edit, detection_images=str(rgb))
    refused = client.call("project.set_detection_images", {**edit, "detection_images": str(rgb)})

    assert taken["sections"][0]["detection"]["format"] == {"ok": True, "reason": None}
    assert shown["sections"][0]["detection"]["format"]["ok"] is False
    assert refused["error"]["message"].endswith(
        "c1.tif: A detection TIFF keeps each channel as a plane, not as RGB."
    )
    assert sharpen_image(channels, equalize=True).shape == channels.shape


def test_a_multichannel_detection_stack_is_projected_channel_by_channel(
    tmp_path: Path, config: BelljarConfig
) -> None:
    stains = _images(tmp_path / "dapi", ["s1.png"])
    cells = tmp_path / "cells"
    cells.mkdir()
    stack = np.random.default_rng(0).integers(0, 4000, (4, 2, 48, 64), np.uint16)
    tifffile.imwrite(cells / "c1.tif", stack, imagej=True, metadata={"axes": "ZCYX"})
    folder = tmp_path / "brain"
    settings = ProjectSettings(detection_multichannel=True)

    def run(step: str) -> StepResult:
        params = params_model(step)(project=folder)
        return run_in_project(step, config, params, NoProgress(), step_class(step))

    project = Project.create(folder, stains, detection_images=cells, settings=settings)
    read = project.state.sections[0].detection
    projected = run("max_projection")
    flat = folder / "max_detection" / "s1.tif"
    sharpened = run("sharpen")
    params = params_model("detect")(project=folder)
    detect = plan("detect", Project.open(folder), config, params)

    assert read is not None and (read.channels, read.planes) == (2, 4)
    assert projected.success
    assert np.array_equal(tifffile.imread(flat), stack.max(axis=0))
    assert sharpened.success
    assert detect.planned[0].inputs == {"image": folder / "sharpened_detection" / "s1.tif"}
    assert [channel.shape for channel in detection_planes(detect.planned[0].inputs["image"])] == [
        (48, 64),
        (48, 64),
    ]


def test_a_multichannel_detection_tiff_is_refused_until_the_project_says_so(
    tmp_path: Path, config: BelljarConfig, client: Client
) -> None:
    stains = _images(tmp_path / "dapi", ["s1.tif"])
    cells = tmp_path / "cells"
    cells.mkdir()
    tifffile.imwrite(
        cells / "c1.tif", np.zeros((4, 2, 6, 8), np.uint16), imagej=True, metadata={"axes": "ZCYX"}
    )
    asked = {"images": str(stains), "detection_images": str(cells)}

    off = _result(client, "project.preview", **asked)["sections"][0]["detection"]
    on = _result(client, "project.preview", **asked, detection_multichannel=True)
    with pytest.raises(
        ProjectError, match=r"c1\.tif: Tick Multichannel for images with several channels\."
    ):
        Project.create(tmp_path / "refused", stains, detection_images=cells)

    assert off["format"] == {
        "ok": False,
        "reason": "Tick Multichannel for images with several channels",
    }
    assert on["sections"][0]["detection"]["format"] == {"ok": True, "reason": None}


def test_changing_multichannel_makes_max_projection_due(
    tmp_path: Path, config: BelljarConfig, client: Client
) -> None:
    stains = _images(tmp_path / "dapi", ["s1.tif"])
    cells = tmp_path / "cells"
    cells.mkdir()
    planes = np.zeros((2, 6, 8), np.uint16)
    tifffile.imwrite(cells / "c1.tif", planes, imagej=True, metadata={"axes": "ZYX"})
    folder = tmp_path / "brain"
    project = Project.create(folder, stains, detection_images=cells)
    _finish(project, config, "max_projection")
    at = str(folder)
    change = {"detection_multichannel": True}

    redo = _result(client, "project.preview_edit", folder=at, settings=change)["redo"]
    _result(client, "project.set_settings", folder=at, settings=change)

    assert redo == ["max_projection"]
    assert _result(client, "project.status", folder=at)["due"] == {"max_projection": ["s1"]}


def test_a_detection_tiff_without_axes_is_channels_once_the_project_is_multichannel(
    tmp_path: Path, client: Client
) -> None:
    stains = _images(tmp_path / "dapi", ["s1.png"])
    cells = tmp_path / "cells"
    cells.mkdir()
    tifffile.imwrite(cells / "c1.tif", np.zeros((3, 6, 8), np.uint16), photometric="minisblack")
    folder = tmp_path / "brain"
    asked = {"images": str(stains), "detection_images": str(cells)}

    def read(shown: Any) -> tuple[int, int]:
        detection = shown["sections"][0]["detection"]
        assert detection["format"]["ok"]
        return detection["channels"], detection["planes"]

    off = read(_result(client, "project.preview", **asked))
    on = read(_result(client, "project.preview", **asked, detection_multichannel=True))
    project = Project.create(folder, stains, detection_images=cells)
    change = {"folder": str(folder), "settings": {"detection_multichannel": True}}
    edited = read(_result(client, "project.preview_edit", **change))
    _result(client, "project.set_settings", **change)
    kept = Project.open(folder).state.sections[0].detection

    assert project.state.sections[0].has_stack
    assert (off, on, edited) == ((1, 3), (3, 1), (3, 1))
    assert kept is not None and (kept.channels, kept.planes) == (3, 1)
    assert not Project.open(folder).state.sections[0].has_stack
