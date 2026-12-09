"""Everything the package imports is required by ``pyproject.toml``."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from tests.package_imports import every_module

PYPROJECT = Path(__file__).resolve().parents[1] / "pyproject.toml"

DISTRIBUTIONS = {
    "PIL": "pillow",
    "brainglobe_atlasapi": "brainglobe-atlasapi",
    "cv2": "opencv-python",
    "nrrd": "pynrrd",
    "segment_anything": "segment-anything-py",
    "skimage": "scikit-image",
    "sklearn": "scikit-learn",
}
"""The distribution that provides an import, where it is not named as the import is."""

OF_AN_EXTRA = {"wandb": "train"}
"""Imports that only an optional feature makes, and the extra that feature installs."""


def _declared() -> tuple[set[str], dict[str, set[str]]]:
    """The distributions ``pyproject.toml`` requires: always, and under each extra."""
    tomllib = pytest.importorskip("tomllib")
    project = tomllib.loads(PYPROJECT.read_text(encoding="utf-8"))["project"]

    def names(requirements: list[str]) -> set[str]:
        return {
            re.split(r"[<>=!~\[; ]", requirement, maxsplit=1)[0].lower().replace("_", "-")
            for requirement in requirements
        }

    extras = {
        extra: names(requirements)
        for extra, requirements in project["optional-dependencies"].items()
    }
    return names(project["dependencies"]), extras


class TestDeclared:
    def test_every_import_of_the_package_is_required_by_pyproject(self) -> None:
        base, extras = _declared()
        missing: list[str] = []
        for module in every_module().values():
            for imported in sorted(module.third_party):
                distribution = DISTRIBUTIONS.get(imported, imported.lower().replace("_", "-"))
                extra = OF_AN_EXTRA.get(imported)
                required = base if extra is None else extras[extra]
                if distribution not in required:
                    where = "the dependencies" if extra is None else f"the extra {extra}"
                    missing.append(
                        f"{module.name} imports {imported}: {distribution} is not in {where}"
                    )

        assert missing == []

    def test_nothing_that_opens_a_window_is_required_to_run_the_package(self) -> None:
        base, _ = _declared()

        assert base & {"pyqt5", "pyqt6", "pyside2", "pyside6", "qtpy", "napari"} == set()
