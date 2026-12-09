"""Nothing the server or the command line can reach opens a window."""

from __future__ import annotations

from tests.package_imports import (
    ModuleImports,
    every_module,
    reachable,
    read_source,
)

ENTRY_POINTS = ["belljar.server", "belljar.cli"]

WINDOW_PACKAGES = ("PyQt5", "PyQt6", "PySide2", "PySide6", "qtpy", "napari", "tkinter")
WINDOW_MODULES = ("matplotlib.pyplot", "matplotlib.pylab", "pylab")
WINDOW_CALLS = (
    "plt.show",
    "pyplot.show",
    "matplotlib.pyplot.show",
    "cv2.imshow",
    "cv2.waitKey",
    "cv2.namedWindow",
)

COMPUTED_IMPORTS = {
    # The steps are imported by the names the same module registers them under, which are
    # constants there and are followed as such.
    ("belljar.pipeline.steps", "registered.module"),
}
"""The imports of a name that is not a constant, each known to stay inside the package."""

FOLLOWED_STARTS = ("belljar.",)
"""What a name put together has to start with: every module under the start is followed."""


def _imports_the_unknown(module: ModuleImports) -> list[str]:
    """The imports of a module by a name that cannot be told from its source."""
    return [
        f"{module.name} imports {computed}"
        for computed in sorted(module.computed)
        if (module.name, computed) not in COMPUTED_IMPORTS
        and not (computed.endswith("*") and computed.startswith(FOLLOWED_STARTS))
    ]


def _opens_a_window(module: ModuleImports) -> list[str]:
    """What a module imports or calls that can open a window, each named with the module."""
    found = [
        f"{module.name} imports {imported}"
        for imported in sorted(module.external)
        if any(
            imported == banned or imported.startswith(f"{banned}.")
            for banned in (*WINDOW_PACKAGES, *WINDOW_MODULES)
        )
    ]
    found += [
        f"{module.name} calls {called}" for called in sorted(module.calls) if called in WINDOW_CALLS
    ]
    return found


class TestReader:
    def test_imports_are_found_wherever_they_stand(self) -> None:
        text = (
            "import os\n"
            "import numpy as np\n"
            "from matplotlib import pyplot as plt\n"
            "def late():\n"
            "    import napari.viewer\n"
            "    from qtpy.QtWidgets import QApplication\n"
            "    plt.show()\n"
            "    cv2.imshow('window', None)\n"
            "    return np.zeros(1).sum()\n"
        )

        found = read_source("belljar.made_up", text, "belljar")

        assert {"os", "numpy", "matplotlib.pyplot", "napari.viewer", "qtpy.QtWidgets"} <= (
            found.external
        )
        assert found.third_party == {"numpy", "matplotlib", "napari", "qtpy"}
        assert {"plt.show", "matplotlib.pyplot.show", "cv2.imshow"} <= found.calls
        assert _opens_a_window(found) == [
            "belljar.made_up imports matplotlib.pyplot",
            "belljar.made_up imports napari.viewer",
            "belljar.made_up imports qtpy.QtWidgets",
            "belljar.made_up imports qtpy.QtWidgets.QApplication",
            "belljar.made_up calls cv2.imshow",
            "belljar.made_up calls matplotlib.pyplot.show",
            "belljar.made_up calls plt.show",
        ]

    def test_call_is_found_under_whatever_name_the_module_gave_what_it_imported(self) -> None:
        text = (
            "import cv2 as cv\n"
            "from cv2 import imshow, waitKey as wait\n"
            "from matplotlib.pyplot import show\n"
            "import matplotlib.pyplot as drawing\n"
            "def late():\n"
            "    from cv2 import namedWindow\n"
            "    namedWindow('window')\n"
            "    imshow('window', None)\n"
            "    wait(0)\n"
            "    cv.imshow('window', None)\n"
            "    show()\n"
            "    drawing.show()\n"
            "    print(len('not imported'))\n"
        )

        found = read_source("belljar.made_up", text, "belljar")

        assert [problem for problem in _opens_a_window(found) if " calls " in problem] == [
            "belljar.made_up calls cv2.imshow",
            "belljar.made_up calls cv2.namedWindow",
            "belljar.made_up calls cv2.waitKey",
            "belljar.made_up calls matplotlib.pyplot.show",
        ]

    def test_import_by_a_constant_name_is_an_import_like_any_other(self) -> None:
        text = (
            "import importlib\n"
            "from importlib import import_module as load\n"
            "importlib.import_module('napari')\n"
            "load(name='matplotlib.pyplot')\n"
            "__import__('belljar.viewer.tiles')\n"
            "importlib.import_module('belljar.config')\n"
        )

        found = read_source("belljar.made_up", text, "belljar")

        assert {"napari", "matplotlib.pyplot"} <= found.external
        assert found.internal == {"belljar.viewer.tiles", "belljar.config"}
        assert found.computed == set()
        assert _imports_the_unknown(found) == []
        assert _opens_a_window(found) == [
            "belljar.made_up imports matplotlib.pyplot",
            "belljar.made_up imports napari",
        ]

    def test_import_by_a_name_put_together_is_followed_under_its_start_or_flagged(self) -> None:
        text = (
            "import importlib\n"
            "def load(step, name):\n"
            "    importlib.import_module(f'belljar.viewer.{step}')\n"
            "    importlib.import_module('belljar.io.' + step)\n"
            "    importlib.import_module(f'matplotlib.{step}')\n"
            "    importlib.import_module(name)\n"
            "    __import__(name.lower())\n"
        )

        found = read_source("belljar.made_up", text, "belljar")

        assert {"belljar.viewer.tiles", "belljar.viewer.atlas_view", "belljar.io.project"} <= (
            found.internal
        )
        assert "belljar.config" not in found.internal
        assert _imports_the_unknown(found) == [
            "belljar.made_up imports f'matplotlib.{step}'",
            "belljar.made_up imports name",
            "belljar.made_up imports name.lower()",
        ]

    def test_modules_of_the_package_are_followed_however_they_are_named(self) -> None:
        text = (
            "from belljar.io import project\n"
            "from belljar.config import BelljarConfig\n"
            "from . import formats\n"
            "from .atomic import written_whole\n"
            "from ..pipeline import steps\n"
            "STEP = 'belljar.pipeline.align'\n"
            "NOT_A_MODULE = 'belljar.no_such_module'\n"
            "def late():\n"
            "    import belljar.viewer.tiles\n"
        )

        found = read_source("belljar.io.made_up", text, "belljar.io")

        assert found.internal == {
            "belljar.io",
            "belljar.io.project",
            "belljar.config",
            "belljar.io.formats",
            "belljar.io.atomic",
            "belljar.pipeline",
            "belljar.pipeline.steps",
            "belljar.pipeline.align",
            "belljar.viewer.tiles",
        }
        assert found.external == set()

    def test_what_the_entry_points_reach_includes_what_they_import_late(self) -> None:
        modules = reachable(ENTRY_POINTS)

        assert {
            "belljar.pipeline.align",
            "belljar.pipeline.count",
            "belljar.viewer.tiles",
            "belljar.viewer.atlas_view",
            "belljar.registration.dense",
            "belljar.detection.detector",
            "belljar.atlas.provider",
            "belljar.io.user_settings",
        } <= set(modules)
        assert set(modules) <= set(every_module())


class TestHeadless:
    def test_nothing_in_the_package_imports_by_a_name_that_cannot_be_followed(self) -> None:
        modules = every_module()
        found = [problem for module in modules.values() for problem in _imports_the_unknown(module)]
        known = {
            (module.name, computed) for module in modules.values() for computed in module.computed
        }

        assert found == []
        assert known >= COMPUTED_IMPORTS

    def test_nothing_the_server_or_the_command_line_reaches_can_open_a_window(self) -> None:
        found = [
            problem
            for module in reachable(ENTRY_POINTS).values()
            for problem in _opens_a_window(module)
        ]

        assert found == []
