"""A three-level atlas and one section of it, with counts and areas that can be added by hand.

The atlas has a root, two areas under it, and two layers under the first
area. The section is 300 pixels wide and 100 high, in vertical bands::

    columns   0-99   layer 1 of area A      10000 px
    columns 100-149  layer 2 of area A       5000 px
    columns 150-199  area A itself           5000 px
    columns 200-249  area B                  5000 px
    columns 250-299  label 0, no tissue      5000 px

Channel 0 has 3 cells in layer 1, 2 in layer 2, 1 on area A itself, 4 in area
B and 2 outside the tissue. Channel 1 has 1 cell in layer 1, 1 in area B and
1 outside the tissue.
"""

from __future__ import annotations

import csv
import shutil
from typing import TYPE_CHECKING, Any

import numpy as np

from belljar.config import BelljarConfig
from belljar.io.detection_files import encode_detections
from belljar.io.label_files import LabelDescription, encode_label_file
from belljar.io.project import Project
from belljar.pipeline.count import CountStep
from belljar.pipeline.params import CountParams
from belljar.pipeline.progress import NoProgress
from belljar.pipeline.project_run import run_in_project
from belljar.types import DetectionResult, StepResult
from tests.atlas_source import ArrayAtlas
from tests.project_images import write_png

if TYPE_CHECKING:
    from pathlib import Path

ROOT, AREA_A, LAYER_1, LAYER_2, AREA_B = 997, 10, 11, 12, 20
STRUCTURES: dict[int, dict[str, Any]] = {
    ROOT: {"name": "root", "acronym": "root", "id_path": "997"},
    AREA_A: {"name": "Area A", "acronym": "A", "id_path": "997/10"},
    LAYER_1: {"name": "Area A, layer 1", "acronym": "A1", "id_path": "997/10/11"},
    LAYER_2: {"name": "Area A, layer 2", "acronym": "A2", "id_path": "997/10/12"},
    AREA_B: {"name": "Area B", "acronym": "B", "id_path": "997/20"},
}
WIDTH, HEIGHT = 300, 100
PIXEL_SIZE_UM = 0.65

_BANDS = {LAYER_1: 50, LAYER_2: 125, AREA_A: 175, AREA_B: 225, 0: 275}
"""Label -> a column in the middle of its band."""

CELLS: tuple[dict[int, int], ...] = (
    {LAYER_1: 3, LAYER_2: 2, AREA_A: 1, AREA_B: 4, 0: 2},
    {LAYER_1: 1, AREA_B: 1, 0: 1},
)
"""Per channel, label -> cells on it."""


def atlas() -> ArrayAtlas:
    volume = np.zeros((2, HEIGHT, WIDTH), dtype=np.uint32)
    return ArrayAtlas(volume.astype(np.uint8), volume, STRUCTURES)


def labels() -> np.ndarray:
    image = np.zeros((HEIGHT, WIDTH), dtype=np.uint32)
    image[:, :100] = LAYER_1
    image[:, 100:150] = LAYER_2
    image[:, 150:200] = AREA_A
    image[:, 200:250] = AREA_B
    return image


def box(x: float, y: float, half: float = 2.0) -> list[float]:
    return [x - half, y - half, x + half, y + half]


def detections(cells: tuple[dict[int, int], ...] = CELLS) -> list[DetectionResult]:
    """One result per channel, with the cells of each label 10 pixels apart down its band."""
    results = []
    for channel, per_label in enumerate(cells):
        boxes = [
            box(_BANDS[label], 10.0 + 10.0 * index)
            for label, number in per_label.items()
            for index in range(number)
        ]
        results.append(
            DetectionResult(
                boxes=boxes,
                scores=[0.9] * len(boxes),
                image_width=WIDTH,
                image_height=HEIGHT,
                channel_index=channel,
            )
        )
    return results


def write_section(
    root: Path,
    name: str,
    results: list[DetectionResult] | None = None,
    image: np.ndarray | None = None,
) -> tuple[Path, Path]:
    """Write the prediction and annotation files of a section; returns their directories."""
    predictions, annotations = root / "detections", root / "aligned"
    predictions.mkdir(exist_ok=True)
    annotations.mkdir(exist_ok=True)
    write_detections(predictions, name, detections() if results is None else results)
    write_labels(annotations, name, labels() if image is None else image)
    return predictions, annotations


def write_detections(directory: Path, name: str, results: list[DetectionResult]) -> Path:
    """Write the detections of a section as the detect step does."""
    path = directory / f"{name}.json"
    path.write_bytes(encode_detections(results))
    return path


def write_labels(
    directory: Path, name: str, image: np.ndarray, sides: np.ndarray | None = None
) -> Path:
    """Write the labels of a section as the align step does, with the sides if any are given."""
    height, width = image.shape
    described = LabelDescription("synthetic_atlas", None, width, height, "W")
    path = directory / f"Annotation_{name}.tif"
    path.write_bytes(encode_label_file(image, described, sides))
    return path


def count_in_project(
    root: Path, of_atlas: ArrayAtlas | None = None, progress: Any = None, **asked: Any
) -> StepResult:
    """Count the sections written under ``root`` in a project made of them at ``root/project``.

    The tables are in ``root/project/counts``.
    """
    folder = root / "project"
    stems = sorted(path.stem for path in (root / "detections").glob("*.json"))
    if not (folder / "project.json").exists():
        raw = root / "raw"
        raw.mkdir(exist_ok=True)
        images = [write_png(raw / f"{stem}.png") for stem in stems]
        Project.create(folder, images, detection_images=images)
    for source, target in (("detections", "detections"), ("aligned", "annotations")):
        shutil.copytree(root / source, folder / target, dirs_exist_ok=True)
    of_atlas = of_atlas or atlas()
    return run_in_project(
        "count",
        BelljarConfig(home_dir=root / "home"),
        CountParams.model_validate(
            {"project": folder, "pixel_size_um": PIXEL_SIZE_UM, **asked}
        ),
        progress or NoProgress(),
        lambda config: CountStep(config, atlas_provider=of_atlas),
    )


def read_table(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def header(path: Path) -> list[str]:
    with path.open(newline="", encoding="utf-8") as file:
        return next(csv.reader(file))


EARLIER_LAYOUT = (
    "s1\n"
    "Region Acronym,Region Name,Area (px),Channel #0,Channel #1\n"
    "A,Area A,5000,1,0\n"
    'A1,"Area A, layer 1",10000,3,1\n'
    "B,Area B,5000,4,1\n"
    "\n"
    "s2\n"
    "Region Acronym,Region Name,Area (px),Channel #0,Channel #1\n"
    "B,Area B,4000,2,0\n"
    "OLD,Gone from the atlas,70,5,0\n"
    "\n"
    "Totals\n"
    "Region Acronym,Region Name,Count\n"
    "A,Area A,1\n"
    'A1,"Area A, layer 1",4\n'
    "B,Area B,7\n"
    "OLD,Gone from the atlas,5\n"
    "\n"
    "Colocalization Matrix (by Section)\n"
    "s1,Channel #0,Channel #1\n"
    "Channel #0,100.0,25.0\n"
    "Channel #1,50.0,100.0\n"
)
"""A count file in the layout of earlier versions, counted with layers, over two sections."""
