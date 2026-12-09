"""Everything the package imports is required by ``pyproject.toml``."""

from __future__ import annotations

import importlib.metadata
import re
from pathlib import Path

from tests.package_imports import every_module

try:
    import tomllib
except ModuleNotFoundError:
    # Python 3.10 has no tomllib; pytest brings tomli with it there.
    import tomli as tomllib  # type: ignore[no-redef]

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
"""The distribution that provides an import, where it is not named as the import is.

Asked only about an import that is not installed: the distributions installed
say themselves what they provide.
"""

OF_AN_EXTRA = {"wandb": "train"}
"""Imports that only an optional feature makes, and the extra that feature installs."""


def _declared() -> tuple[set[str], dict[str, set[str]]]:
    """The distributions ``pyproject.toml`` requires: always, and under each extra."""
    project = tomllib.loads(PYPROJECT.read_text(encoding="utf-8"))["project"]

    def names(requirements: list[str]) -> set[str]:
        return {
            _normal(re.split(r"[<>=!~\[; ]", requirement, maxsplit=1)[0])
            for requirement in requirements
        }

    extras = {
        extra: names(requirements)
        for extra, requirements in project["optional-dependencies"].items()
    }
    return names(project["dependencies"]), extras


def _normal(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def _providers(imported: str, installed: dict[str, list[str]]) -> set[str]:
    """The distributions any of which provides an import, by their normal names."""
    provided = installed.get(imported) or [DISTRIBUTIONS.get(imported, imported)]
    return {_normal(name) for name in provided}


class TestDeclared:
    def test_every_import_of_the_package_is_required_by_pyproject(self) -> None:
        base, extras = _declared()
        installed = dict(importlib.metadata.packages_distributions())
        missing: list[str] = []
        for module in every_module().values():
            for imported in sorted(module.third_party):
                providers = _providers(imported, installed)
                extra = OF_AN_EXTRA.get(imported)
                required = base if extra is None else extras[extra]
                if not providers & required:
                    where = "the dependencies" if extra is None else f"the extra {extra}"
                    missing.append(
                        f"{module.name} imports {imported}: "
                        f"{' or '.join(sorted(providers))} is not in {where}"
                    )

        assert missing == []

    def test_import_is_traced_to_the_distribution_that_is_installed_for_it(self) -> None:
        installed = {"cv2": ["opencv-python-headless", "opencv_python"], "yaml": ["PyYAML"]}

        assert _providers("cv2", installed) == {"opencv-python-headless", "opencv-python"}
        assert _providers("yaml", installed) == {"pyyaml"}

    def test_import_that_is_not_installed_is_traced_by_the_table_or_its_own_name(self) -> None:
        assert _providers("skimage", {}) == {"scikit-image"}
        assert _providers("Some_Thing", {}) == {"some-thing"}

    def test_every_import_the_table_names_is_traced_to_the_same_by_what_is_installed(
        self,
    ) -> None:
        installed = importlib.metadata.packages_distributions()

        differing = {
            imported: installed[imported]
            for imported, distribution in DISTRIBUTIONS.items()
            if imported in installed
            and _normal(distribution) not in {_normal(name) for name in installed[imported]}
        }

        assert differing == {}

    def test_nothing_that_opens_a_window_is_required_to_run_the_package(self) -> None:
        base, _ = _declared()

        assert base & {"pyqt5", "pyqt6", "pyside2", "pyside6", "qtpy", "napari"} == set()
