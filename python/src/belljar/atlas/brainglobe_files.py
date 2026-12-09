"""Where BrainGlobe keeps the atlases it has downloaded, told without loading BrainGlobe.

BrainGlobe downloads an atlas into the directory its own configuration file
names, as a folder called after the atlas and its version. This module reads
that file and looks for the folder; it downloads nothing and writes nothing.
"""

from __future__ import annotations

import configparser
import os
from pathlib import Path

__all__ = ["atlas_directory", "brainglobe_directory"]

_CONFIG_DIR_VARIABLE = "BRAINGLOBE_CONFIG_DIR"
_CONFIG_FILE = "bg_config.conf"


def brainglobe_directory() -> Path:
    """The directory BrainGlobe keeps its atlases in.

    It is the ``brainglobe_dir`` of BrainGlobe's configuration file, which
    lies in ``~/.config/brainglobe`` or in the directory the environment
    variable ``BRAINGLOBE_CONFIG_DIR`` names, and ``~/.brainglobe`` when
    there is no such file or it does not say.
    """
    config_dir = os.environ.get(_CONFIG_DIR_VARIABLE)
    config_file = (
        Path.home() / ".config" / "brainglobe" if config_dir is None else Path(config_dir)
    ) / _CONFIG_FILE
    settings = configparser.ConfigParser()
    try:
        settings.read(config_file, encoding="utf-8")
    except (OSError, configparser.Error):
        return Path.home() / ".brainglobe"
    directory = settings.get("default_dirs", "brainglobe_dir", fallback=None)
    return Path.home() / ".brainglobe" if directory is None else Path(directory)


def atlas_directory(atlas_name: str) -> Path | None:
    """The folder of a BrainGlobe atlas on this machine, of whichever version; None without one."""
    try:
        folders = sorted(
            path for path in brainglobe_directory().glob(f"{atlas_name}_v*") if path.is_dir()
        )
    except OSError:
        return None
    return folders[0] if folders else None
