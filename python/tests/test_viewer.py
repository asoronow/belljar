"""Display tiles and the atlas viewer: the tile builder, and both through the server."""

from __future__ import annotations

import base64
import io
import json
import threading
import time
from typing import TYPE_CHECKING, Any

import cv2
import numpy as np
import pytest
import tifffile
from PIL import Image

from belljar.atlas import factory
from belljar.atlas.section_slice import slice_for_alignment
from belljar.atlas.source import loaded_once
from belljar.config import BelljarConfig
from belljar.io.project import Project
from belljar.pipeline.align import AlignStep
from belljar.pipeline.progress import NoProgress
from belljar.server import BelljarServer
from belljar.types import SliceAlignment, StepResult
from belljar.viewer.tiles import META_FILE, TILE_SIZE, TileSource, build_section, build_tiles
from tests.atlas_source import ArrayAtlas
from tests.server_client import TIME_LIMIT, Client

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

    from numpy.typing import NDArray

INVALID_PARAMS = -32602

STRUCTURES = {
    1: {"name": "Front", "acronym": "FRT", "id_path": "997/1"},
    2: {"name": "Back", "acronym": "BCK", "id_path": "997/2"},
    3: {"name": "Ball", "acronym": "BLL", "id_path": "997/3"},
}


class CountingAtlas(ArrayAtlas):
    """An atlas that counts how often its annotation was loaded, which takes a moment.

    Attributes:
        loads: How often the annotation was loaded.
        loading: Set once a thread is loading it.
        made: The settings the server asked the factory for this atlas under.
    """

    def __init__(self, *args: Any) -> None:
        super().__init__(*args)
        self.loads = 0
        self.loading = threading.Event()
        self.made: list[BelljarConfig] = []

    @loaded_once
    def annotation(self) -> NDArray[Any]:
        self.loads += 1
        self.loading.set()
        time.sleep(0.2)
        return self._annotation


@pytest.fixture
def atlas(
    monkeypatch: pytest.MonkeyPatch, synthetic_atlas: np.ndarray, synthetic_annotation: np.ndarray
) -> CountingAtlas:
    """The atlas the server makes, and how many of them it made in ``made``."""
    atlas = CountingAtlas(synthetic_atlas, synthetic_annotation, STRUCTURES)
    monkeypatch.setattr(
        factory, "create_atlas_provider", lambda config: atlas.made.append(config) or atlas
    )
    return atlas


@pytest.fixture
def server(tmp_path: Path) -> BelljarServer:
    return BelljarServer(BelljarConfig(home_dir=tmp_path / "home"))


@pytest.fixture
def client(server: BelljarServer) -> Iterator[Client]:
    with Client(server) as client:
        yield client


@pytest.fixture
def images(tmp_path: Path) -> Path:
    folder = tmp_path / "raw"
    folder.mkdir()
    rng = np.random.default_rng(0)
    for name in ("s1", "s2", "s3"):
        tifffile.imwrite(folder / f"{name}.tif", rng.integers(1, 4000, (40, 60), dtype=np.uint16))
    return folder


@pytest.fixture
def folder(tmp_path: Path, images: Path) -> Path:
    Project.create(tmp_path / "project", images)
    return tmp_path / "project"


@pytest.fixture
def project(tmp_path: Path, images: Path) -> Project:
    return Project.create(tmp_path / "project", images)


def _pixels(encoded: str) -> NDArray[Any]:
    return np.array(Image.open(io.BytesIO(base64.b64decode(encoded))))


def _textured(height: int, width: int, dtype: type = np.uint8, seed: int = 0) -> NDArray[Any]:
    """An image with no flat tile: a ramp along both axes under a little noise."""
    top = np.iinfo(dtype).max
    rows = np.linspace(0.1, 0.6, height)[:, None]
    columns = np.linspace(0.0, 0.3, width)[None, :]
    noise = np.random.default_rng(seed).random((height, width)) * 0.1
    return ((rows + columns + noise) * top).astype(dtype)


def _tile(folder: Path, channel: int, level: int, column: int, row: int) -> NDArray[np.uint8]:
    path = folder / str(channel) / str(level) / f"{column}_{row}.png"
    tile = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    assert tile is not None, path
    return tile


def _level(folder: Path, channel: int, level: int) -> NDArray[np.uint8]:
    """A level put together from its tiles, which must be exactly the tiles of its grid."""
    meta = json.loads((folder / META_FILE).read_text())
    size = meta["levels"][level]
    columns = -(-size["width"] // TILE_SIZE)
    rows = -(-size["height"] // TILE_SIZE)
    names = sorted(path.name for path in (folder / str(channel) / str(level)).iterdir())
    assert names == sorted(
        f"{column}_{row}.png" for column in range(columns) for row in range(rows)
    )
    whole = np.vstack(
        [
            np.hstack([_tile(folder, channel, level, column, row) for column in range(columns)])
            for row in range(rows)
        ]
    )
    assert whole.shape == (size["height"], size["width"])
    return whole


def _hidden(folder: Path) -> list[str]:
    return sorted(path.name for path in folder.iterdir() if path.name.startswith("."))


class TestTileBuilder:
    def test_levels_halve_down_to_one_tile(self, tmp_path: Path) -> None:
        image = _textured(701, 1027)
        tifffile.imwrite(tmp_path / "image.tif", image)
        folder = tmp_path / "tiles" / "image"

        meta = build_section(folder, TileSource("source", tmp_path / "image.tif"), NoProgress())

        assert meta["levels"] == [
            {"width": 1027, "height": 701},
            {"width": 514, "height": 351},
            {"width": 257, "height": 176},
        ]
        assert sorted(path.name for path in (folder / "0").iterdir()) == ["0", "1", "2"]
        assert _tile(folder, 0, 0, 2, 1).shape == (701 - 512, 1027 - 1024)
        for level, size in enumerate(meta["levels"][1:], start=1):
            halved = cv2.resize(
                _level(folder, 0, level - 1),
                (size["width"], size["height"]),
                interpolation=cv2.INTER_AREA,
            )
            assert np.array_equal(_level(folder, 0, level), halved)

    def test_meta_says_what_the_tiles_were_made_of(self, tmp_path: Path) -> None:
        source = tmp_path / "image.tif"
        tifffile.imwrite(source, _textured(30, 20, np.uint16))
        folder = tmp_path / "project" / "tiles" / "image"

        meta = build_section(folder, TileSource("max", source), NoProgress())

        assert json.loads((folder / META_FILE).read_text()) == meta
        assert meta["source"] == {
            "kind": "max",
            "path": str(source),
            "size_bytes": source.stat().st_size,
            "mtime_ns": source.stat().st_mtime_ns,
        }
        assert (meta["version"], meta["width"], meta["height"], meta["tile_size"]) == (
            1,
            20,
            30,
            512,
        )

    def test_source_that_changed_is_built_again(self, project: Project, images: Path) -> None:
        build_tiles(project, None, NoProgress())
        before = (project.tiles_folder("s2") / "0" / "0" / "0_0.png").read_bytes()
        tifffile.imwrite(images / "s2.tif", _textured(40, 60, np.uint16, seed=9))

        report = build_tiles(project, None, NoProgress())

        assert report == {"built": ["s2"], "current": ["s1", "s3"], "failed": []}
        assert (project.tiles_folder("s2") / "0" / "0" / "0_0.png").read_bytes() != before
        assert _hidden(project.folder / "tiles") == []


class TestTilesThroughTheServer:
    def test_every_section_is_told_of_in_the_order_of_the_project(
        self, client: Client, folder: Path, images: Path
    ) -> None:
        client.call("view.build_tiles", {"folder": str(folder), "sections": ["s1", "s2"]})
        tifffile.imwrite(images / "s2.tif", np.ones((40, 61), dtype=np.uint16))

        answer = client.call("view.tiles_status", {"folder": str(folder)})

        assert answer["result"] == {
            "sections": [
                {"section": "s1", "tiles": "current", "detection_tiles": None},
                {"section": "s2", "tiles": "stale", "detection_tiles": None},
                {"section": "s3", "tiles": "none", "detection_tiles": None},
            ]
        }

    def test_tiles_of_every_section_are_built_with_a_notification_before_each(
        self, client: Client, folder: Path
    ) -> None:
        request_id = client.request("view.build_tiles", {"folder": str(folder)})

        answer = client.response()

        assert answer["result"] == {"built": ["s1", "s2", "s3"], "current": [], "failed": []}
        sent = client.progress(request_id)
        assert [(note["current"], note["total"], note["section"]) for note in sent] == [
            (0, 3, "s1"),
            (1, 3, "s2"),
            (2, 3, "s3"),
            (3, 3, None),
        ]
        for stem in ("s1", "s2", "s3"):
            meta = json.loads((folder / "tiles" / stem / "meta.json").read_text())
            assert (meta["width"], meta["height"], meta["channels"]) == (60, 40, 1)
            assert (folder / "tiles" / stem / "0" / "0" / "0_0.png").is_file()

    def test_sections_named_are_built_and_current_ones_passed_over(
        self, client: Client, folder: Path
    ) -> None:
        first = client.call("view.build_tiles", {"folder": str(folder), "sections": ["s2"]})
        second = client.call("view.build_tiles", {"folder": str(folder)})

        assert first["result"] == {"built": ["s2"], "current": [], "failed": []}
        assert second["result"] == {"built": ["s1", "s3"], "current": ["s2"], "failed": []}

    def test_folder_without_a_project_and_unknown_section_are_refused(
        self, client: Client, folder: Path, tmp_path: Path
    ) -> None:
        nowhere = client.call("view.build_tiles", {"folder": str(tmp_path / "nowhere")})
        unknown = client.call("view.build_tiles", {"folder": str(folder), "sections": ["s9"]})

        assert nowhere["error"]["code"] == INVALID_PARAMS
        assert unknown["error"]["code"] == INVALID_PARAMS
        assert "s9" in unknown["error"]["message"]


class TestAtlasThroughTheServer:
    def test_slice_is_the_one_the_align_step_cuts(
        self, client: Client, atlas: CountingAtlas
    ) -> None:
        answer = client.call("view.atlas_slice", {"ap": 41, "angle_x": 6.5, "angle_y": -4})

        aligned = slice_for_alignment(
            atlas,
            SliceAlignment(section_name="s", ap_position=41, x_angle=6.5, y_angle=-4),
            BelljarConfig().atlas.cerebrum_parent_ids,
        )
        shown = answer["result"]
        assert sorted(shown) == ["height", "outlines_png", "pixel_um", "reference_png", "width"]
        assert (shown["width"], shown["height"], shown["pixel_um"]) == (50, 60, 10.0)
        assert np.array_equal(_pixels(shown["reference_png"]), aligned.reference)

    def test_slice_shows_where_a_painted_mask_erases_it_at_the_size_asked_for(
        self, client: Client, atlas: CountingAtlas
    ) -> None:
        plane = {"ap": 41, "angle_x": 0, "angle_y": 0, "max_size": 30}
        mask = [{"radius_um": 50.0, "points": [[250.0, 300.0]]}]

        shown = client.call("view.atlas_slice", {**plane, "mask": mask})["result"]

        painted = _pixels(shown["mask_png"])
        assert painted.shape == (shown["height"], shown["width"]) == (30, 25)
        assert shown["pixel_um"] == 20.0
        assert painted[15, 12] and not painted[15, 20] and painted.sum() < 40

    def test_region_of_an_atlas_that_does_not_name_the_cerebrum_is_refused(
        self, client: Client, atlas: CountingAtlas
    ) -> None:
        plane = {"ap": 40, "angle_x": 0, "angle_y": 0}

        answer = client.call("view.atlas_slice", {**plane, "region": "C"})

        assert answer["error"]["code"] == INVALID_PARAMS
        assert "does not name the cerebrum" in answer["error"]["message"]

    def test_names_the_structure_under_a_pixel(self, client: Client, atlas: CountingAtlas) -> None:
        plane = {"ap": 40, "angle_x": 0, "angle_y": 0}

        ball = client.call("view.region_at", {**plane, "x": 25, "y": 30})
        front = client.call("view.region_at", {**plane, "x": 2, "y": 2})

        assert ball["result"] == {"id": 3, "acronym": "BLL", "name": "Ball"}
        assert front["result"] == {"id": 1, "acronym": "FRT", "name": "Front"}

    def test_viewer_and_pipeline_job_that_ask_at_once_load_the_atlas_once(
        self, client: Client, atlas: CountingAtlas, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        read: list[Any] = []

        def run(step: AlignStep, progress: object, params: object, run: object) -> StepResult:
            read.append(step.atlas_provider)
            read.append(step.atlas_provider.annotation)
            return StepResult(success=True)

        monkeypatch.setattr(AlignStep, "run", run)
        image = tmp_path / "s1.png"
        Image.fromarray(np.zeros((6, 8), dtype=np.uint8)).save(image)
        Project.create(tmp_path / "brain", [image])
        placed = {"section_name": "s1", "ap_position": 50, "x_angle": 0, "y_angle": 0}

        job = client.request(
            "pipeline.align", {"project": str(tmp_path / "brain"), "alignments": [placed]}
        )
        assert atlas.loading.wait(TIME_LIMIT)
        view = client.request("view.atlas_slice", {"ap": 50, "angle_x": 0, "angle_y": 0})
        answers = {answer["id"]: answer for answer in (client.response(), client.response())}

        assert answers[job]["result"]["success"] is True
        assert answers[view]["result"]["width"] == 50
        assert atlas.loads == 1
        assert len(atlas.made) == 1
        assert read[0] is atlas
