"""Where BrainGlobe keeps the atlases it has downloaded, told without loading BrainGlobe.

BrainGlobe downloads an atlas into the directory its own configuration file
names, as a folder called after the atlas and its version. This module reads
that file and looks at the folder; it downloads nothing and writes nothing.

It tells of a folder what BrainGlobe would make of it. BrainGlobe takes every
entry of its directory named ``<atlas>_v*`` for a version of the atlas and
loads none when there are several. It reads ``metadata.json`` and
``structures.json`` when it loads the atlas, and deletes the folder to
download it again when either is missing or is not JSON. The annotation is
read from ``annotation.tiff`` when it is first asked for.
"""

from __future__ import annotations

import configparser
import json
import os
from pathlib import Path
from typing import NamedTuple

__all__ = ["REQUIRED_FILES", "LocalAtlas", "brainglobe_directory", "local_atlas"]

_CONFIG_DIR_VARIABLE = "BRAINGLOBE_CONFIG_DIR"
_CONFIG_FILE = "bg_config.conf"

_JSON_FILES = ("metadata.json", "structures.json")
REQUIRED_FILES = (*_JSON_FILES, "annotation.tiff")
"""The files of an atlas folder without which the atlas cannot be read."""


class LocalAtlas(NamedTuple):
    """What BrainGlobe's directory holds of one atlas.

    Attributes:
        folders: Every entry BrainGlobe takes for a version of the atlas, in
            the order of their names.
        missing: What the folder lacks of ``REQUIRED_FILES``, when there is
            one folder; a file that is there and cannot be read as it has to
            be is named with the reason.
    """

    folders: tuple[Path, ...]
    missing: tuple[str, ...]

    @property
    def ready(self) -> bool:
        """Whether BrainGlobe can load the atlas from what is there: one folder, complete."""
        return len(self.folders) == 1 and not self.missing


def brainglobe_directory() -> Path:
    """Return the directory BrainGlobe keeps its atlases in.

    It is the ``brainglobe_dir`` of BrainGlobe's configuration file, which
    lies in ``~/.config/brainglobe`` or in the directory the environment
    variable ``BRAINGLOBE_CONFIG_DIR`` names, and ``~/.brainglobe`` when
    there is no such file, it cannot be read as a configuration file, or it
    does not say.
    """
    config_dir = os.environ.get(_CONFIG_DIR_VARIABLE)
    config_file = (
        Path.home() / ".config" / "brainglobe" if config_dir is None else Path(config_dir)
    ) / _CONFIG_FILE
    settings = configparser.ConfigParser()
    try:
        settings.read(config_file, encoding="utf-8")
        directory = settings.get("default_dirs", "brainglobe_dir", fallback=None)
    except (OSError, ValueError, configparser.Error):
        directory = None
    return Path.home() / ".brainglobe" if not directory else Path(directory)


def local_atlas(atlas_name: str) -> LocalAtlas:
    """Tell what BrainGlobe's directory holds of an atlas, reading nothing but its small files."""
    try:
        folders = tuple(sorted(brainglobe_directory().glob(f"{atlas_name}_v*")))
    except OSError:
        folders = ()
    missing = _missing(folders[0]) if len(folders) == 1 else ()
    return LocalAtlas(folders, missing)


def _missing(folder: Path) -> tuple[str, ...]:
    missing: list[str] = []
    for name in REQUIRED_FILES:
        path = folder / name
        try:
            if not path.is_file():
                missing.append(name)
            elif name in _JSON_FILES:
                json.loads(path.read_bytes())
        except OSError:
            missing.append(f"{name} (it cannot be read)")
        except ValueError:
            missing.append(f"{name} (it is not JSON)")
    return tuple(missing)
