"""Display tiles: the geometry of a pyramid, what it is made of, and how it comes to be there."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

import cv2
import numpy as np
import pytest
import tifffile
from PIL import Image

from belljar.io.project import Project, ProjectError, Section
from belljar.pipeline.progress import NoProgress, StepCancelled
from belljar.viewer import tile_status, tiles
from belljar.viewer.tile_status import tiles_status
from belljar.viewer.tiles import (
    META_FILE,
    TILE_SIZE,
    TileSource,
    best_image,
    build_section,
    build_tiles,
    display_range,
    is_current,
    level_sizes,
    read_channels,
    to_display,
)
from tests.progress_recording import RecordingProgress
from tests.project_images import write_png

if TYPE_CHECKING:
    from numpy.typing import NDArray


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


@pytest.fixture
def images(tmp_path: Path) -> Path:
    folder = tmp_path / "raw"
    folder.mkdir()
    for index, name in enumerate(("s1", "s2", "s3")):
        tifffile.imwrite(folder / f"{name}.tif", _textured(40, 60, np.uint16, seed=index))
    return folder


@pytest.fixture
def project(tmp_path: Path, images: Path) -> Project:
    return Project.create(tmp_path / "project", images)


class TestLevelSizes:
    @pytest.mark.parametrize(
        ("size", "expected"),
        [
            ((1, 1), [(1, 1)]),
            ((512, 512), [(512, 512)]),
            ((513, 100), [(513, 100), (257, 50)]),
            ((1300, 700), [(1300, 700), (650, 350), (325, 175)]),
            ((1025, 2051), [(1025, 2051), (513, 1026), (257, 513), (129, 257)]),
        ],
    )
    def test_each_level_halves_rounding_up_until_one_tile_holds_it(
        self, size: tuple[int, int], expected: list[tuple[int, int]]
    ) -> None:
        assert level_sizes(*size) == expected


class TestDisplayRange:
    def test_bounds_are_the_percentiles_of_the_pixels_that_are_not_zero(self) -> None:
        channel = np.zeros((100, 100), dtype=np.uint16)
        channel[:50] = np.arange(1, 5001, dtype=np.uint16).reshape(50, 100)

        low, high = display_range(channel)

        lit = channel[channel != 0]
        assert (low, high) == pytest.approx(tuple(np.percentile(lit, [0.5, 99.8])))

    def test_large_channel_is_measured_on_every_nth_pixel(self) -> None:
        channel = _textured(3000, 5000, np.uint16)

        low, high = display_range(channel)

        thinned = channel[::3, ::3]
        assert (low, high) == pytest.approx(
            tuple(np.percentile(thinned[thinned != 0], [0.5, 99.8]))
        )

    def test_pixels_that_are_not_finite_count_for_nothing(self) -> None:
        channel = np.zeros((100, 100), dtype=np.float32)
        channel[:50] = np.arange(1, 5001, dtype=np.float32).reshape(50, 100)
        finite = channel[channel != 0]
        channel[60, :10] = np.nan
        channel[61, :10] = np.inf
        channel[62, :10] = -np.inf

        assert display_range(channel) == pytest.approx(tuple(np.percentile(finite, [0.5, 99.8])))

    def test_channel_with_no_finite_pixel_is_black(self) -> None:
        channel = np.full((4, 4), np.nan, dtype=np.float64)
        channel[0, 0] = np.inf

        assert not to_display(channel, *display_range(channel)).any()

    def test_channel_of_zeros_is_black(self) -> None:
        channel = np.zeros((4, 4), dtype=np.uint8)

        assert not to_display(channel, *display_range(channel)).any()

    def test_channel_of_one_value_is_white(self) -> None:
        channel = np.full((4, 4), 900, dtype=np.uint16)

        assert (to_display(channel, *display_range(channel)) == 255).all()


class TestToDisplay:
    @pytest.mark.parametrize("dtype", [np.uint8, np.uint16, np.int16, np.float32])
    def test_values_between_the_bounds_are_spread_over_the_grey_levels(self, dtype: type) -> None:
        channel = np.array([[0, 10, 50, 110, 120]], dtype=dtype)

        shown = to_display(channel, 10.0, 110.0)

        assert shown.dtype == np.uint8
        assert shown.tolist() == [[0, 0, 102, 255, 255]]

    @pytest.mark.parametrize("dtype", [np.float32, np.float64])
    def test_pixels_that_are_not_finite_are_shown_as_0(self, dtype: type) -> None:
        channel = np.array([[np.nan, np.inf, -np.inf, 110, 50]], dtype=dtype)

        assert to_display(channel, 10.0, 110.0).tolist() == [[0, 0, 0, 255, 102]]

    def test_float_image_with_holes_is_built(self, tmp_path: Path) -> None:
        image = _textured(40, 60, np.uint16).astype(np.float32)
        image[:5] = np.nan
        image[5, 0] = np.inf
        tifffile.imwrite(tmp_path / "image.tif", image)
        folder = tmp_path / "tiles" / "image"

        meta = build_section(folder, TileSource("source", tmp_path / "image.tif"), NoProgress())

        (bounds,) = meta["display_range"]
        finite = image[np.isfinite(image)]
        assert bounds == pytest.approx(list(np.percentile(finite, [0.5, 99.8])))
        assert json.loads((folder / META_FILE).read_text())["display_range"] == [bounds]
        shown = _tile(folder, 0, 0, 0, 0)
        assert not shown[:5].any()
        assert shown[5, 0] == 0
        assert shown[6:].any()

    def test_rows_beyond_one_strip_are_converted_too(self) -> None:
        channel = _textured(700, 30, np.uint16)

        shown = to_display(channel, 0.0, 65535.0)

        assert np.array_equal(shown, np.rint(channel / 257.0).astype(np.uint8))


class TestReadChannels:
    def test_plane_is_one_channel_of_the_stored_values(self, tmp_path: Path) -> None:
        image = _textured(9, 7, np.uint16)
        tifffile.imwrite(tmp_path / "plane.tif", image)

        (channel,) = read_channels(tmp_path / "plane.tif")

        assert channel.dtype == np.uint16
        assert np.array_equal(channel, image)

    def test_channel_axis_is_kept_and_planes_are_projected(self, tmp_path: Path) -> None:
        stack = np.random.default_rng(0).integers(0, 4000, (3, 2, 9, 7), dtype=np.uint16)
        tifffile.imwrite(tmp_path / "stack.tif", stack, metadata={"axes": "ZCYX"})

        channels = read_channels(tmp_path / "stack.tif")

        assert len(channels) == 2
        assert np.array_equal(np.stack(channels), stack.max(axis=0))

    def test_samples_of_a_pixel_are_channels(self, tmp_path: Path) -> None:
        colour = np.random.default_rng(0).integers(0, 255, (9, 7, 3), dtype=np.uint8)
        tifffile.imwrite(tmp_path / "colour.tif", colour, photometric="rgb")

        channels = read_channels(tmp_path / "colour.tif")

        assert np.array_equal(np.stack(channels, axis=-1), colour)

    def test_stack_without_axes_is_projected_into_one_channel(self, tmp_path: Path) -> None:
        stack = np.random.default_rng(0).integers(0, 4000, (3, 9, 7), dtype=np.uint16)
        tifffile.imwrite(tmp_path / "stack.tif", stack, photometric="minisblack", metadata=None)

        (channel,) = read_channels(tmp_path / "stack.tif")

        assert np.array_equal(channel, stack.max(axis=0))

    def test_tiff_that_stores_white_as_zero_is_turned_over(self, tmp_path: Path) -> None:
        image = _textured(9, 7, np.uint8)
        tifffile.imwrite(tmp_path / "white.tif", image, photometric="miniswhite")

        (channel,) = read_channels(tmp_path / "white.tif")

        assert np.array_equal(channel, 255 - image)

    def test_colour_png_has_its_channels_red_first(self, tmp_path: Path) -> None:
        colour = np.zeros((5, 4, 4), dtype=np.uint8)
        colour[..., 0], colour[..., 1], colour[..., 2], colour[..., 3] = 10, 20, 30, 255
        cv2.imwrite(str(tmp_path / "colour.png"), colour)

        channels = read_channels(tmp_path / "colour.png")

        assert [int(channel[0, 0]) for channel in channels] == [30, 20, 10]

    def test_tiff_with_a_time_axis_is_refused(self, tmp_path: Path) -> None:
        frames = np.zeros((3, 9, 7), dtype=np.uint16)
        tifffile.imwrite(
            tmp_path / "frames.tif", frames, photometric="minisblack", metadata={"axes": "TYX"}
        )

        with pytest.raises(ValueError, match=r"frames\.tif has the axes 'TYX'"):
            read_channels(tmp_path / "frames.tif")

    def test_tiff_with_an_alpha_sample_is_refused(self, tmp_path: Path) -> None:
        colour = np.full((9, 7, 4), 200, dtype=np.uint8)
        tifffile.imwrite(
            tmp_path / "alpha.tif", colour, photometric="rgb", extrasamples=["unassalpha"]
        )

        with pytest.raises(ValueError, match=r"alpha\.tif has an alpha"):
            read_channels(tmp_path / "alpha.tif")

    def test_alpha_of_a_grey_png_is_no_channel(self, tmp_path: Path) -> None:
        grey = np.full((5, 4, 2), 77, dtype=np.uint8)
        grey[..., 1] = 10
        Image.fromarray(grey, "LA").save(tmp_path / "grey.png")

        channels = read_channels(tmp_path / "grey.png")

        assert all((channel == 77).all() for channel in channels)

    def test_file_that_is_no_image_is_refused(self, tmp_path: Path) -> None:
        (tmp_path / "broken.png").write_bytes(b"not an image")

        with pytest.raises(ValueError, match="broken.png"):
            read_channels(tmp_path / "broken.png")


class TestPyramid:
    @pytest.mark.parametrize("dtype", [np.uint8, np.uint16])
    def test_level_0_is_the_image_at_its_display_range(self, tmp_path: Path, dtype: type) -> None:
        image = _textured(701, 1027, dtype)
        tifffile.imwrite(tmp_path / "image.tif", image)
        folder = tmp_path / "tiles" / "image"

        meta = build_section(folder, TileSource("source", tmp_path / "image.tif"), NoProgress())

        (bounds,) = meta["display_range"]
        assert bounds == pytest.approx(list(np.percentile(image[image != 0], [0.5, 99.8])))
        assert np.array_equal(_level(folder, 0, 0), to_display(image, *bounds))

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

    @pytest.mark.parametrize(
        ("width", "height", "levels"),
        [(512, 512, 1), (513, 512, 2), (512, 513, 2), (513, 513, 2), (1024, 1025, 3)],
    )
    def test_image_a_pixel_over_a_tile_gets_another_tile_and_another_level(
        self, tmp_path: Path, width: int, height: int, levels: int
    ) -> None:
        tifffile.imwrite(tmp_path / "image.tif", _textured(height, width))
        folder = tmp_path / "tiles" / "image"

        meta = build_section(folder, TileSource("source", tmp_path / "image.tif"), NoProgress())

        assert len(meta["levels"]) == levels
        assert sorted(path.name for path in (folder / "0").iterdir()) == [
            str(level) for level in range(levels)
        ]
        assert _level(folder, 0, 0).shape == (height, width)
        last_column, last_row = (width - 1) // 512, (height - 1) // 512
        assert _tile(folder, 0, 0, last_column, last_row).shape == (
            height - 512 * last_row,
            width - 512 * last_column,
        )
        assert [path.name for path in (folder / "0" / str(levels - 1)).iterdir()] == ["0_0.png"]

    def test_image_within_one_tile_has_one_level_of_one_tile(self, tmp_path: Path) -> None:
        tifffile.imwrite(tmp_path / "image.tif", _textured(40, 512))
        folder = tmp_path / "tiles" / "image"

        meta = build_section(folder, TileSource("source", tmp_path / "image.tif"), NoProgress())

        assert meta["levels"] == [{"width": 512, "height": 40}]
        assert [path.name for path in (folder / "0" / "0").iterdir()] == ["0_0.png"]

    def test_every_channel_has_tiles_of_its_own_range(self, tmp_path: Path) -> None:
        channels = np.stack(
            [_textured(600, 300, np.uint16, seed) // (seed + 1) for seed in range(3)]
        )
        tifffile.imwrite(
            tmp_path / "image.tif", channels, photometric="minisblack", metadata={"axes": "CYX"}
        )
        folder = tmp_path / "tiles" / "image"

        meta = build_section(folder, TileSource("source", tmp_path / "image.tif"), NoProgress())

        assert meta["channels"] == 3
        assert meta["dtype"] == "uint16"
        assert sorted(path.name for path in folder.iterdir()) == ["0", "1", "2", META_FILE]
        for number, channel in enumerate(channels):
            bounds = meta["display_range"][number]
            assert bounds == pytest.approx(list(np.percentile(channel[channel != 0], [0.5, 99.8])))
            assert np.array_equal(_level(folder, number, 0), to_display(channel, *bounds))
            assert _level(folder, number, 1).shape == (300, 150)

    def test_tiles_are_8_bit_grey_png(self, tmp_path: Path) -> None:
        tifffile.imwrite(tmp_path / "image.tif", _textured(30, 20, np.uint16))
        folder = tmp_path / "tiles" / "image"

        build_section(folder, TileSource("source", tmp_path / "image.tif"), NoProgress())

        tile = _tile(folder, 0, 0, 0, 0)
        assert tile.dtype == np.uint8
        assert tile.shape == (30, 20)
        assert (folder / "0" / "0" / "0_0.png").read_bytes().startswith(b"\x89PNG")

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


class TestBestImage:
    def test_source_is_shown_until_a_step_has_left_its_image(self, project: Project) -> None:
        section = project.state.sections[0]

        assert best_image(project, section) == TileSource(
            "source", project.folder.parent / "raw" / "s1.tif"
        )

        projected = project.output_path("max_projection", "s1")
        tifffile.imwrite(projected, _textured(4, 4))
        assert best_image(project, section) == TileSource("max", projected)

        sharpened = project.output_path("sharpen", "s1")
        tifffile.imwrite(sharpened, _textured(4, 4))
        assert best_image(project, section) == TileSource("sharpened", sharpened)

    def test_section_with_no_image_left_is_an_error(self, project: Project, images: Path) -> None:
        (images / "s1.tif").unlink()

        with pytest.raises(FileNotFoundError, match="s1"):
            best_image(project, project.state.sections[0])


def _write_tiff_layout(path: Path, layout: str) -> None:
    rng = np.random.default_rng(3)

    def pixels(*shape: int) -> NDArray[np.uint16]:
        return rng.integers(1, 60000, shape, dtype=np.uint16)

    if layout == "plane":
        tifffile.imwrite(path, pixels(20, 30))
    elif layout == "channels as pages":
        tifffile.imwrite(path, pixels(3, 20, 30), metadata={"axes": "CYX"})
    elif layout == "planes of channels":
        tifffile.imwrite(path, pixels(4, 3, 20, 30), imagej=True, metadata={"axes": "ZCYX"})
    elif layout == "ome channels":
        tifffile.imwrite(path, pixels(2, 20, 30), ome=True, metadata={"axes": "CYX"})
    elif layout == "planes":
        tifffile.imwrite(path, pixels(5, 20, 30), metadata={"axes": "ZYX"})
    elif layout == "samples":
        tifffile.imwrite(path, pixels(20, 30, 3), photometric="rgb")
    elif layout == "stack without axes":
        tifffile.imwrite(path, pixels(6, 20, 30), metadata=None)
    elif layout == "pages of their own":
        with tifffile.TiffWriter(path) as writer:
            for _ in range(4):
                writer.write(pixels(20, 30, 3), contiguous=False, photometric="rgb")
    else:
        raise AssertionError(layout)


class TestProjectAgrees:
    @pytest.mark.parametrize(
        ("layout", "channels", "planes"),
        [
            ("plane", 1, 1),
            ("channels as pages", 3, 1),
            ("planes of channels", 3, 4),
            ("ome channels", 2, 1),
            ("planes", 1, 5),
            ("samples", 3, 1),
            ("stack without axes", 1, 6),
            ("pages of their own", 3, 1),
        ],
    )
    def test_section_of_a_tiff_records_the_channels_its_tiles_have(
        self, tmp_path: Path, layout: str, channels: int, planes: int
    ) -> None:
        name = "a.ome.tif" if layout.startswith("ome") else "a.tif"
        _write_tiff_layout(tmp_path / name, layout)

        created = Project.create(tmp_path / "p", [tmp_path / name])
        section = created.state.sections[0]
        build_tiles(created, None, NoProgress())

        assert (section.channels, section.planes) == (channels, planes)
        assert len(read_channels(tmp_path / name)) == channels
        meta = json.loads((created.tiles_folder("a") / META_FILE).read_text("utf-8"))
        assert meta["channels"] == section.channels
        assert (meta["width"], meta["height"]) == (section.width, section.height)

    @pytest.mark.parametrize(
        ("mode", "suffix", "channels"),
        [
            ("L", "png", 1),
            ("LA", "png", 3),
            ("RGB", "png", 3),
            ("RGBA", "png", 3),
            ("P", "png", 3),
            ("I;16", "png", 1),
            ("1", "png", 1),
            ("L", "jpg", 1),
            ("RGB", "jpg", 3),
            ("CMYK", "jpg", 3),
        ],
    )
    def test_section_of_a_png_or_a_jpeg_records_the_channels_its_tiles_have(
        self, tmp_path: Path, mode: str, suffix: str, channels: int
    ) -> None:
        image = tmp_path / f"a.{suffix}"
        Image.new(mode, (30, 20), 1).save(image)

        section = Project.create(tmp_path / "p", [image]).state.sections[0]

        assert (section.channels, section.planes) == (channels, 1)
        assert len(read_channels(image)) == channels

    @pytest.mark.parametrize("layout", ["time", "alpha"])
    def test_tiff_its_tiles_are_not_made_of_is_a_section_by_its_pages(
        self, tmp_path: Path, layout: str
    ) -> None:
        image = tmp_path / "a.tif"
        if layout == "time":
            pixels = np.ones((2, 3, 20, 30), dtype=np.uint16)
            tifffile.imwrite(image, pixels, imagej=True, metadata={"axes": "TCYX"})
        else:
            pixels = np.ones((20, 30, 4), dtype=np.uint8)
            tifffile.imwrite(image, pixels, photometric="rgb", extrasamples=["unassalpha"])

        section = Project.create(tmp_path / "p", [image]).state.sections[0]

        with pytest.raises(ValueError, match=r"axes|alpha"):
            read_channels(image)
        assert (section.channels, section.planes) == ((1, 6) if layout == "time" else (4, 1))


class TestImports:
    def test_importing_the_module_and_building_imports_no_atlas_and_no_torch(
        self, project: Project
    ) -> None:
        script = (
            "import json, sys\n"
            "from pathlib import Path\n"
            "from belljar.viewer import tiles\n"
            "imported = sorted(sys.modules)\n"
            "from belljar.io.project import Project\n"
            "from belljar.pipeline.progress import NoProgress\n"
            "report = tiles.build_tiles(Project.open(Path(sys.argv[1])), None, NoProgress())\n"
            "after = sorted(sys.modules)\n"
            "print(json.dumps({'report': report, 'imported': imported, 'after': after}))\n"
        )
        source = str(Path(tiles.__file__).parents[2])
        inherited = os.environ.get("PYTHONPATH")
        path = source if inherited is None else os.pathsep.join([source, inherited])

        done = subprocess.run(
            [sys.executable, "-c", script, str(project.folder)],
            capture_output=True,
            text=True,
            env={**os.environ, "PYTHONPATH": path},
            timeout=120,
            check=False,
        )

        assert done.returncode == 0, done.stderr
        told = json.loads(done.stdout)
        assert told["report"]["built"] == ["s1", "s2", "s3"]
        for modules in (told["imported"], told["after"]):
            heavy = [
                name
                for name in modules
                if name.split(".")[0] in {"torch", "brainglobe_atlasapi"}
                or name == "belljar.atlas"
                or name.startswith("belljar.atlas.")
            ]
            assert heavy == []


class TestBuildTiles:
    def test_new_project_has_a_tiles_folder(self, project: Project) -> None:
        assert (project.folder / "tiles").is_dir()
        assert project.tiles_folder("s1") == project.folder / "tiles" / "s1"

    def test_every_section_is_built_and_reported(self, project: Project) -> None:
        progress = RecordingProgress()

        report = build_tiles(project, None, progress)

        assert report == {"built": ["s1", "s2", "s3"], "current": [], "failed": []}
        assert progress.sections == ["s1", "s2", "s3", None]
        assert [(sent.current, sent.total) for sent in progress.reports] == [
            (0, 3),
            (1, 3),
            (2, 3),
            (3, 3),
        ]
        assert sorted(path.name for path in (project.folder / "tiles").iterdir()) == [
            "s1",
            "s2",
            "s3",
        ]

    def test_only_the_sections_named_are_built(self, project: Project) -> None:
        report = build_tiles(project, ["s3", "s1"], NoProgress())

        assert report["built"] == ["s3", "s1"]
        assert not project.tiles_folder("s2").exists()

    def test_section_the_project_lacks_is_refused_before_any_is_built(
        self, project: Project
    ) -> None:
        with pytest.raises(ProjectError, match="nowhere"):
            build_tiles(project, ["s1", "nowhere"], NoProgress())

        assert not project.tiles_folder("s1").exists()

    def test_project_without_a_tiles_folder_gets_one_on_the_first_build(
        self, project: Project
    ) -> None:
        (project.folder / "tiles").rmdir()
        opened = Project.open(project.folder)

        report = build_tiles(opened, ["s1"], NoProgress())

        assert report["built"] == ["s1"]
        assert (opened.tiles_folder("s1") / META_FILE).is_file()

    def test_section_whose_tiles_are_current_is_passed_over(
        self, project: Project, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        build_tiles(project, None, NoProgress())
        read: list[Path] = []
        monkeypatch.setattr(tiles, "read_channels", lambda path: read.append(path) or [])

        report = build_tiles(project, None, NoProgress())

        assert report == {"built": [], "current": ["s1", "s2", "s3"], "failed": []}
        assert read == []

    def test_source_that_changed_is_built_again(self, project: Project, images: Path) -> None:
        build_tiles(project, None, NoProgress())
        before = (project.tiles_folder("s2") / "0" / "0" / "0_0.png").read_bytes()
        tifffile.imwrite(images / "s2.tif", _textured(40, 60, np.uint16, seed=9))

        report = build_tiles(project, None, NoProgress())

        assert report == {"built": ["s2"], "current": ["s1", "s3"], "failed": []}
        assert (project.tiles_folder("s2") / "0" / "0" / "0_0.png").read_bytes() != before
        assert _hidden(project.folder / "tiles") == []

    def test_source_touched_without_a_change_of_size_is_built_again(
        self, project: Project, images: Path
    ) -> None:
        build_tiles(project, None, NoProgress())
        stat = (images / "s1.tif").stat()
        os.utime(images / "s1.tif", ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000_000))

        assert build_tiles(project, None, NoProgress())["built"] == ["s1"]

    def test_better_image_that_appears_is_built_from(self, project: Project) -> None:
        build_tiles(project, ["s1"], NoProgress())
        sharpened = project.output_path("sharpen", "s1")
        tifffile.imwrite(sharpened, _textured(50, 70))

        report = build_tiles(project, ["s1"], NoProgress())

        meta = json.loads((project.tiles_folder("s1") / META_FILE).read_text())
        assert report["built"] == ["s1"]
        assert meta["source"]["kind"] == "sharpened"
        assert (meta["width"], meta["height"]) == (70, 50)

    def test_tiles_without_a_readable_meta_are_not_current(self, project: Project) -> None:
        build_tiles(project, ["s1"], NoProgress())
        source = best_image(project, project.state.sections[0])
        assert is_current(project.tiles_folder("s1"), source)

        (project.tiles_folder("s1") / META_FILE).write_text("{")

        assert not is_current(project.tiles_folder("s1"), source)

    def test_source_inside_the_project_is_named_from_its_folder(self, project: Project) -> None:
        projected = project.output_path("max_projection", "s1")
        tifffile.imwrite(projected, _textured(30, 20))

        build_tiles(project, ["s1", "s2"], NoProgress())

        inside = json.loads((project.tiles_folder("s1") / META_FILE).read_text())
        outside = json.loads((project.tiles_folder("s2") / META_FILE).read_text())
        assert inside["source"]["path"] == "max/s1.tif"
        assert outside["source"]["path"] == str(project.folder.parent / "raw" / "s2.tif")

    def test_project_that_is_moved_keeps_its_tiles(self, project: Project, tmp_path: Path) -> None:
        tifffile.imwrite(project.output_path("max_projection", "s1"), _textured(30, 20))
        build_tiles(project, None, NoProgress())

        shutil.move(project.folder, tmp_path / "elsewhere")
        moved = Project.open(tmp_path / "elsewhere")

        report = build_tiles(moved, None, NoProgress())

        assert report == {"built": [], "current": ["s1", "s2", "s3"], "failed": []}

    def test_tiles_that_lack_the_first_tile_of_a_channel_are_built_again(
        self, tmp_path: Path, images: Path
    ) -> None:
        colour = np.stack([_textured(40, 60, np.uint16, seed) for seed in range(2)])
        tifffile.imwrite(
            images / "s1.tif", colour, photometric="minisblack", metadata={"axes": "CYX"}
        )
        project = Project.create(tmp_path / "two", images)
        build_tiles(project, ["s1"], NoProgress())
        source = best_image(project, project.state.sections[0])
        first_of_second = project.tiles_folder("s1") / "1" / "0" / "0_0.png"
        assert is_current(project.tiles_folder("s1"), source)

        first_of_second.unlink()

        assert not is_current(project.tiles_folder("s1"), source)
        assert build_tiles(project, ["s1"], NoProgress())["built"] == ["s1"]
        assert first_of_second.is_file()

    def test_section_with_an_alpha_sample_is_reported_by_name(
        self, project: Project, images: Path
    ) -> None:
        colour = np.full((40, 60, 4), 200, dtype=np.uint8)
        tifffile.imwrite(images / "s2.tif", colour, photometric="rgb", extrasamples=["unassalpha"])

        report = build_tiles(project, None, NoProgress())

        assert report["built"] == ["s1", "s3"]
        (failure,) = report["failed"]
        assert failure["section"] == "s2"
        assert "alpha" in failure["error"]

    def test_section_that_cannot_be_read_is_reported_and_the_rest_built(
        self, project: Project, images: Path
    ) -> None:
        (images / "s2.tif").write_bytes(b"II*\x00 cut short")

        report = build_tiles(project, None, NoProgress())

        assert report["built"] == ["s1", "s3"]
        assert [failure["section"] for failure in report["failed"]] == ["s2"]
        assert report["failed"][0]["error"]
        assert sorted(path.name for path in (project.folder / "tiles").iterdir()) == ["s1", "s3"]


class TestAppearsWhole:
    def test_cancel_between_sections_keeps_the_sections_built(self, project: Project) -> None:
        with pytest.raises(StepCancelled):
            build_tiles(project, None, RecordingProgress(cancel_at="s2"))

        assert sorted(path.name for path in (project.folder / "tiles").iterdir()) == ["s1"]
        assert (project.tiles_folder("s1") / META_FILE).is_file()

    def test_cancel_within_a_section_leaves_nothing_of_it(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        tifffile.imwrite(tmp_path / "image.tif", _textured(600, 600))
        folder = tmp_path / "tiles" / "image"
        progress = RecordingProgress()
        write_level = tiles._write_level

        def write_then_cancel(*args: Any) -> None:
            write_level(*args)
            progress.report(0, 1, "", section="image")

        progress.cancel_at = "image"
        monkeypatch.setattr(tiles, "_write_level", write_then_cancel)

        with pytest.raises(StepCancelled):
            build_section(folder, TileSource("source", tmp_path / "image.tif"), progress)

        assert list((tmp_path / "tiles").iterdir()) == []

    def test_cancel_within_a_section_keeps_the_tiles_it_had(
        self, project: Project, images: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        build_tiles(project, ["s1"], NoProgress())
        kept = {
            path.relative_to(project.folder): path.read_bytes()
            for path in project.tiles_folder("s1").rglob("*")
            if path.is_file()
        }
        tifffile.imwrite(images / "s1.tif", _textured(40, 60, np.uint16, seed=5))

        def cancelled(*args: Any) -> None:
            raise StepCancelled

        monkeypatch.setattr(tiles, "_write_level", cancelled)
        with pytest.raises(StepCancelled):
            build_tiles(project, ["s1"], NoProgress())

        assert {
            path.relative_to(project.folder): path.read_bytes()
            for path in project.tiles_folder("s1").rglob("*")
            if path.is_file()
        } == kept
        assert _hidden(project.folder / "tiles") == []

    def test_failure_while_writing_leaves_no_folder_and_is_reported(
        self, project: Project, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        write_level = tiles._write_level
        written: list[Path] = []

        def fail_on_second(folder: Path, level: Any) -> None:
            written.append(folder)
            if len(written) == 2:
                raise OSError("the disk is full")
            write_level(folder, level)

        monkeypatch.setattr(tiles, "_write_level", fail_on_second)

        report = build_tiles(project, None, NoProgress())

        assert report["built"] == ["s1", "s3"]
        assert report["failed"] == [{"section": "s2", "error": "the disk is full"}]
        assert sorted(path.name for path in (project.folder / "tiles").iterdir()) == ["s1", "s3"]

    def test_meta_is_the_last_file_written(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        tifffile.imwrite(tmp_path / "image.tif", _textured(30, 20))
        seen: list[bool] = []
        write_level = tiles._write_level

        def look(folder: Path, level: Any) -> None:
            seen.append((folder.parent.parent / META_FILE).exists())
            assert folder.parent.parent.name.startswith(".image.")
            write_level(folder, level)

        monkeypatch.setattr(tiles, "_write_level", look)

        build_section(
            tmp_path / "tiles" / "image", TileSource("source", tmp_path / "image.tif"), NoProgress()
        )

        assert seen == [False]

    def test_meta_is_flushed_to_the_disk(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        tifffile.imwrite(tmp_path / "image.tif", _textured(30, 20))
        flushed: list[int] = []
        monkeypatch.setattr(os, "fsync", lambda fd: flushed.append(os.fstat(fd).st_ino))
        folder = tmp_path / "tiles" / "image"

        build_section(folder, TileSource("source", tmp_path / "image.tif"), NoProgress())

        assert flushed == [(folder / META_FILE).stat().st_ino]

    def test_what_a_killed_build_left_is_removed_by_the_next(self, project: Project) -> None:
        for name in (".s1.building", ".s1.replaced", ".s2.building"):
            left = project.folder / "tiles" / name
            (left / "0" / "0").mkdir(parents=True)
            (left / "0" / "0" / "0_0.png").write_bytes(b"half")

        build_tiles(project, ["s1"], NoProgress())

        assert _hidden(project.folder / "tiles") == [".s2.building"]
        assert (project.tiles_folder("s1") / META_FILE).is_file()

    def test_no_folder_is_listed_for_a_build(
        self, project: Project, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        build_tiles(project, ["s1"], NoProgress())
        tifffile.imwrite(project.output_path("max_projection", "s1"), _textured(30, 20))
        listed: list[str] = []
        scandir = os.scandir

        def recording(path: Any = ".") -> Any:
            # Removing a folder lists it, by its descriptor where the platform can.
            if not isinstance(path, int):
                listed.append(os.fspath(path))
            return scandir(path)

        monkeypatch.setattr(os, "scandir", recording)
        tiles_folder = str(project.folder / "tiles")

        assert build_tiles(project, ["s1", "s2"], NoProgress())["built"] == ["s1", "s2"]

        # Removing what the build replaced lists that folder alone.
        assert [
            path for path in listed if not path.startswith(tiles_folder + os.sep + ".s1.")
        ] == []


def _bare_tiles(project: Project, stem: str, source: Path, channels: int = 1) -> None:
    """Tiles that say they were made of ``source`` as it stands, with only their first tiles."""
    folder = project.tiles_folder(stem)
    stat = source.stat()
    for channel in range(channels):
        (folder / str(channel) / "0").mkdir(parents=True)
        (folder / str(channel) / "0" / "0_0.png").write_bytes(b"")
    meta = {
        "version": 1,
        "source": {
            "kind": "source",
            "path": tile_status.recorded_path(source, folder),
            "size_bytes": stat.st_size,
            "mtime_ns": stat.st_mtime_ns,
        },
        "width": 1,
        "height": 1,
        "channels": channels,
        "dtype": "uint16",
        "tile_size": TILE_SIZE,
        "levels": [{"width": 1, "height": 1}],
        "display_range": [[0.0, 1.0]] * channels,
    }
    (folder / META_FILE).write_text(json.dumps(meta), encoding="utf-8")


class TestTilesStatus:
    def test_section_without_tiles_has_none_and_one_built_has_current_ones(
        self, project: Project
    ) -> None:
        build_tiles(project, ["s2"], NoProgress())

        assert tiles_status(project, None) == {"s1": "none", "s2": "current", "s3": "none"}

    def test_sections_named_are_told_of_in_the_order_asked_for(self, project: Project) -> None:
        assert list(tiles_status(project, ["s3", "s1"])) == ["s3", "s1"]

    def test_section_the_project_lacks_is_refused(self, project: Project) -> None:
        with pytest.raises(ProjectError, match="nowhere"):
            tiles_status(project, ["s1", "nowhere"])

    def test_tiles_of_an_image_that_changed_outside_the_project_are_stale(
        self, project: Project, images: Path
    ) -> None:
        build_tiles(project, None, NoProgress())
        assert project.folder not in (images / "s1.tif").parents
        tifffile.imwrite(images / "s1.tif", _textured(40, 61, np.uint16))

        assert tiles_status(project, None) == {"s1": "stale", "s2": "current", "s3": "current"}

    def test_tiles_are_stale_once_a_step_has_left_a_better_image(self, project: Project) -> None:
        build_tiles(project, None, NoProgress())
        projected = project.output_path("max_projection", "s1")
        projected.parent.mkdir(parents=True, exist_ok=True)
        tifffile.imwrite(projected, _textured(40, 60, np.uint16))

        assert tiles_status(project, ["s1"]) == {"s1": "stale"}

    def test_tiles_that_lost_their_first_tile_are_stale(self, project: Project) -> None:
        build_tiles(project, ["s1"], NoProgress())
        (project.tiles_folder("s1") / "0" / "0" / "0_0.png").unlink()

        assert tiles_status(project, ["s1"]) == {"s1": "stale"}

    def test_tiles_of_a_section_with_no_image_left_are_stale(
        self, project: Project, images: Path
    ) -> None:
        build_tiles(project, ["s1"], NoProgress())
        (images / "s1.tif").unlink()

        assert tiles_status(project, ["s1"]) == {"s1": "stale"}

    @pytest.mark.parametrize(
        "written",
        [b"{", b"[]", b"{}", b'{"version": 1}', b"\xff\xfe", b'{"source": null}'],
    )
    def test_tiles_whose_meta_does_not_say_what_they_are_of_are_unreadable(
        self, project: Project, written: bytes
    ) -> None:
        build_tiles(project, ["s1"], NoProgress())
        (project.tiles_folder("s1") / META_FILE).write_bytes(written)

        assert tiles_status(project, ["s1"]) == {"s1": "unreadable"}
        assert not is_current(project.tiles_folder("s1"), best_image(project, _first(project)))

    def test_meta_that_is_a_folder_is_unreadable(self, project: Project) -> None:
        (project.tiles_folder("s1") / META_FILE).mkdir(parents=True)

        assert tiles_status(project, ["s1"]) == {"s1": "unreadable"}

    def test_state_is_that_by_which_a_build_passes_a_section_over(
        self, project: Project, images: Path
    ) -> None:
        build_tiles(project, None, NoProgress())
        tifffile.imwrite(images / "s2.tif", _textured(40, 61, np.uint16))
        (project.tiles_folder("s3") / META_FILE).write_text("{", encoding="utf-8")
        status = tiles_status(project, None)

        report = build_tiles(project, None, NoProgress())

        assert report["current"] == [stem for stem, tiles in status.items() if tiles == "current"]
        assert report["built"] == ["s2", "s3"]
        assert set(tiles_status(project, None).values()) == {"current"}

    def test_2000_sections_are_told_of_with_a_few_lookups_each_and_no_image_opened(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        sections = 2000
        raw = tmp_path / "raw"
        raw.mkdir()
        sources = [raw / f"s{index:04d}.png" for index in range(sections)]
        for source in sources:
            write_png(source)
        project = Project.create(tmp_path / "project", sources)
        stems = [section.stem for section in project.state.sections]
        for stem, source in zip(stems[: sections // 2], sources, strict=False):
            _bare_tiles(project, stem, source)
        reads: list[Path] = []
        lookups: list[Path] = []
        read_text, stat = Path.read_text, Path.stat

        def counting_read(path: Path, *args: Any, **options: Any) -> str:
            reads.append(path)
            return read_text(path, *args, **options)

        def counting_stat(path: Path, *args: Any, **options: Any) -> os.stat_result:
            lookups.append(path)
            return stat(path, *args, **options)

        def opened(*args: object, **options: object) -> None:
            raise AssertionError("an image was opened")

        monkeypatch.setattr(Path, "read_text", counting_read)
        monkeypatch.setattr(Path, "stat", counting_stat)
        monkeypatch.setattr(tifffile, "TiffFile", opened)
        monkeypatch.setattr(cv2, "imdecode", opened)

        started = time.perf_counter()
        status = tiles_status(project, None)
        taken = time.perf_counter() - started

        assert list(status.values()) == ["current"] * (sections // 2) + ["none"] * (sections // 2)
        assert len(reads) == sections
        assert all(path.name == META_FILE for path in reads)
        assert len(lookups) <= 5 * (sections // 2)
        assert taken < 1.0


def _first(project: Project) -> Section:
    return project.state.sections[0]
