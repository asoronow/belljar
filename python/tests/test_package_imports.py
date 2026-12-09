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
        assert {"plt.show", "cv2.imshow"} <= found.calls
        assert _opens_a_window(found) == [
            "belljar.made_up imports matplotlib.pyplot",
            "belljar.made_up imports napari.viewer",
            "belljar.made_up imports qtpy.QtWidgets",
            "belljar.made_up imports qtpy.QtWidgets.QApplication",
            "belljar.made_up calls cv2.imshow",
            "belljar.made_up calls plt.show",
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
    def test_nothing_the_server_or_the_command_line_reaches_can_open_a_window(self) -> None:
        found = [
            problem
            for module in reachable(ENTRY_POINTS).values()
            for problem in _opens_a_window(module)
        ]

        assert found == []
