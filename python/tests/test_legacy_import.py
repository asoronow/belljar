"""A project made of the folders the desktop app kept its outputs in."""

from __future__ import annotations

import json
import os
import pickle
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from belljar.config import BelljarConfig
from belljar.io.count_tables import read_count_table
from belljar.io.detection_files import read_detections
from belljar.io.label_files import read_label_description, read_labels
from belljar.io.project import Project, ProjectSettings
from belljar.pipeline.legacy_import import REPORT_FILE, LegacySources, import_legacy
from belljar.pipeline.progress import NoProgress
from belljar.pipeline.project_run import plan
from belljar.pipeline.steps import project_params_model
from tests.project_images import write_png, write_tiff

WIDTH, HEIGHT = 40, 32

COUNTS = """Predictions_s1.pkl
Region Acronym,Region Name,Area (px),Channel #0
CTX,Cerebral cortex,400,3
TH,Thalamus,200,1
"""


class AtlasSlice:
    """A slice as the desktop app pickled one from its script."""

    def __init__(self, section_name: str, ap_position: int, x_angle: float, y_angle: float) -> None:
        self.section_name = section_name
        self.ap_position = ap_position
        self.x_angle = x_angle
        self.y_angle = y_angle
        self.linked = True
        self.region = "A"
        self.hemisphere = "L"
        self.image = None


class DetectionResult:
    """The cells of a channel as the desktop app pickled them from its script."""

    def __init__(self, boxes: list[list[float]], scores: list[float]) -> None:
        self.boxes = boxes
        self.scores = scores
        # The desktop app kept the height first.
        self.image_dimensions = (HEIGHT, WIDTH)


def _pickled_from_a_script(path: Path, held: object, monkeypatch: pytest.MonkeyPatch) -> None:
    """Pickle instances of the classes above under the names a script run directly gives them."""
    for cls in (AtlasSlice, DetectionResult):
        monkeypatch.setattr(cls, "__module__", "__main__")
        monkeypatch.setattr(sys.modules["__main__"], cls.__name__, cls, raising=False)
    path.write_bytes(pickle.dumps(held, protocol=4))


@pytest.fixture
def old(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> LegacySources:
    """The folders of two sections, of which the desktop app finished the first."""
    folders = {
        name: tmp_path / "old" / name
        for name in ("images", "max", "sharpened", "alignment", "detections", "counts")
    }
    for folder in folders.values():
        folder.mkdir(parents=True)
    for stem in ("s1", "s2"):
        write_png(folders["images"] / f"{stem}.png", WIDTH, HEIGHT)
    write_tiff(folders["max"] / "s1.tif", WIDTH, HEIGHT)
    write_tiff(folders["sharpened"] / "s1.tif", WIDTH, HEIGHT)
    labels = np.full((HEIGHT // 2, WIDTH // 2), 315, dtype=np.uint32)
    _pickled_from_a_script(folders["alignment"] / "Annotation_s1.pkl", labels, monkeypatch)
    np.save(folders["alignment"] / "Annotation_s2.npy", np.zeros((30, 30), dtype=np.uint32))
    _pickled_from_a_script(folders["alignment"] / "Annotation_other.pkl", labels, monkeypatch)
    _pickled_from_a_script(
        folders["images"] / "alignment.pkl",
        {"s1.png": AtlasSlice("s1.png", 713, -0.05, 1.5)},
        monkeypatch,
    )
    cells = [DetectionResult([[2.0, 3.0, 6.0, 8.0]], [np.float32(0.9)])]  # type: ignore[list-item]
    _pickled_from_a_script(folders["detections"] / "Predictions_s1.pkl", cells, monkeypatch)
    (folders["detections"] / "Predictions_s2.pkl").write_bytes(b"not a pickle")
    (folders["counts"] / "count_results.csv").write_text(COUNTS)
    return LegacySources(**folders, detection_images=folders["images"])


def _kept(sources: LegacySources) -> dict[str, tuple[int, int]]:
    """Every file of the folders of the desktop app, with its size and its time of change."""
    kept = {}
    for folder in filter(None, vars(sources).values()):
        for entry in os.scandir(folder):
            stat = entry.stat()
            kept[entry.path] = (stat.st_size, stat.st_mtime_ns)
    return kept


def _import(tmp_path: Path, sources: LegacySources, progress: Any = None) -> tuple[Project, Any]:
    settings = ProjectSettings(pixel_size_um=0.65)
    return import_legacy(
        tmp_path / "brain", sources, BelljarConfig(), progress or NoProgress(), settings=settings
    )


def _planned(project: Project, step: str) -> list[str]:
    params = project_params_model(step).model_validate({"project": project.folder})
    return [planned.stem for planned in plan(step, project, BelljarConfig(), params).planned]


class TestImport:
    def test_outputs_of_a_section_are_brought_in_as_this_version_writes_them(
        self, tmp_path: Path, old: LegacySources
    ) -> None:
        before = _kept(old)

        project, report = _import(tmp_path, old)

        folder = project.folder
        assert _kept(old) == before
        assert [Path(section.source) for section in project.state.sections] == [
            old.images / "s1.png",
            old.images / "s2.png",
        ]
        assert (folder / "max" / "s1.tif").read_bytes() == (old.max / "s1.tif").read_bytes()
        assert (folder / "sharpened_detection" / "s1.tif").is_file()
        labels = folder / "annotations" / "Annotation_s1.tif"
        assert (read_labels(labels) == 315).all() and read_labels(labels).shape == (16, 20)
        described = read_label_description(labels)
        assert described is not None
        assert (described.source_width, described.source_height) == (WIDTH, HEIGHT)
        assert described.hemisphere == "L"
        (cells,) = read_detections(folder / "detections" / "s1.json")
        assert (cells.image_width, cells.image_height) == (WIDTH, HEIGHT)
        assert cells.boxes == [[2.0, 3.0, 6.0, 8.0]]
        placed = json.loads((folder / "estimates" / "s1.json").read_text())["alignment"]
        assert (placed["section_name"], placed["ap_position"]) == ("s1", 713.0)
        assert (placed["tilt_model"], placed["hemisphere"]) == ("linear", "L")
        counted = read_count_table(folder / "counts" / "count_results.csv").rows
        assert {(row.section, row.acronym, row.count) for row in counted} == {
            ("s1", "CTX", 3),
            ("s1", "TH", 1),
        }
        assert report["imported"] == {
            "max_projection": 1,
            "sharpen": 1,
            "estimate": 1,
            "align": 1,
            "detect": 1,
            "count": 1,
        }
        assert json.loads((folder / "logs" / REPORT_FILE).read_text()) == report


class TestResume:
    def test_run_leaves_what_was_brought_in_until_the_image_of_the_section_changes(
        self, tmp_path: Path, old: LegacySources
    ) -> None:
        project, _ = _import(tmp_path, old)

        assert _planned(project, "detect") == ["s2"]
        assert _planned(project, "align") == []

        write_png(old.images / "s1.png", WIDTH, HEIGHT + 2)

        assert _planned(project, "detect") == ["s1", "s2"]
