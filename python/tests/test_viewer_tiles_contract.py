"""The ``meta.json`` of display tiles as the desktop shell reads it.

What the tile builder writes for a few small images, and the levels it gives
images of a few sizes, are kept in a file that the tests of the shell read
too, with what the server answers of the tiles of a project whose sections
have tiles in every state. A change to what the builder writes, or to that
answer, fails here until the file is written again, and the shell is then
tested against the new one. Write it again by running this test with
``BELLJAR_WRITE_FIXTURES=1``.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import tifffile

from belljar.config import BelljarConfig
from belljar.io.project import Project
from belljar.pipeline.progress import NoProgress
from belljar.server import BelljarServer
from belljar.viewer.tiles import (
    META_FILE,
    TILE_SIZE,
    TileSource,
    build_section,
    build_tiles,
    level_sizes,
)
from tests.server_client import Client

FIXTURE = Path(__file__).parents[2] / "shell" / "__tests__" / "fixtures" / "tiles-contract.json"

# Width, height and channels of the images that are built whole.
BUILT = ((1, 1, 1), (512, 512, 1), (513, 513, 2), (700, 300, 3))
# Sizes whose levels alone are kept: the largest are not built in a test.
SIZES = ((1, 1), (512, 512), (513, 513), (513, 1), (3000, 2200), (30000, 20000))


def _meta(project: Path, width: int, height: int, channels: int) -> dict[str, Any]:
    stem = f"s{width}x{height}"
    source = project / "raw" / f"{stem}.tif"
    source.parent.mkdir(parents=True, exist_ok=True)
    ramp = np.linspace(1, 60000, width * height * channels).astype(np.uint16)
    image = ramp.reshape(channels, height, width)
    tifffile.imwrite(source, image, photometric="minisblack", metadata={"axes": "CYX"})
    folder = project / "tiles" / stem
    build_section(folder, TileSource("source", source), NoProgress())
    meta = json.loads((folder / META_FILE).read_text(encoding="utf-8"))
    # The size and the moment of the file are those of this run.
    meta["source"]["size_bytes"] = 0
    meta["source"]["mtime_ns"] = 0
    return meta


def _tiles_status(tmp_path: Path) -> dict[str, Any]:
    """What ``view.tiles_status`` answers of sections whose tiles stand in every way."""
    raw = tmp_path / "status" / "raw"
    raw.mkdir(parents=True)
    stems = ("s_current", "s_none", "s_stale", "s_unreadable")
    for stem in stems:
        tifffile.imwrite(raw / f"{stem}.tif", np.full((4, 4), 7, dtype=np.uint16))
    project = Project.create(tmp_path / "status" / "brain", raw)
    build_tiles(project, ["s_current", "s_stale", "s_unreadable"], NoProgress())
    tifffile.imwrite(raw / "s_stale.tif", np.full((4, 5), 7, dtype=np.uint16))
    (project.tiles_folder("s_unreadable") / META_FILE).write_text("{", encoding="utf-8")
    with Client(BelljarServer(BelljarConfig(home_dir=tmp_path / "home"))) as client:
        answer = client.call("view.tiles_status", {"folder": str(project.folder)})
    result: dict[str, Any] = answer["result"]
    return result


def _contract(tmp_path: Path) -> dict[str, Any]:
    project = tmp_path / "brain"
    return {
        "tile_size": TILE_SIZE,
        "tiles_status": _tiles_status(tmp_path),
        "metas": [_meta(project, *shape) for shape in BUILT],
        "levels": [
            {
                "width": width,
                "height": height,
                "levels": [{"width": w, "height": h} for w, h in level_sizes(width, height)],
            }
            for width, height in SIZES
        ],
    }


def test_metas_the_shell_reads_are_those_of_the_fixture(tmp_path: Path) -> None:
    contract = _contract(tmp_path)

    if os.environ.get("BELLJAR_WRITE_FIXTURES") == "1":
        FIXTURE.parent.mkdir(parents=True, exist_ok=True)
        FIXTURE.write_text(json.dumps(contract, indent=2) + "\n", encoding="utf-8")

    assert FIXTURE.is_file(), f"{FIXTURE} is missing; run with BELLJAR_WRITE_FIXTURES=1"
    assert json.loads(FIXTURE.read_text(encoding="utf-8")) == contract


def test_a_source_inside_the_project_is_named_from_its_folder(tmp_path: Path) -> None:
    meta = _meta(tmp_path / "brain", 1, 1, 1)

    assert meta["source"]["path"] == "raw/s1x1.tif"
