"""The settings a user changed, kept in the Belljar home from one run to the next.

The file is ``settings.json`` in the home, beside the recent projects::

    {"schema_version": 1,
     "values": {"align": {"torch_threads": 2}, "detection": {"tile_size": 512}}}

``values`` holds only what the user set, nested as the configuration is, and
is laid over the defaults when the server starts: a setting the user never
touched follows the default of the version that runs, whatever it was when
the file was written.

The settings kept are those of the app: of the alignment (``registration``,
``dense_registration``, ``atlas_cut``, ``refinement``, ``align``), of the
detection, of the atlas and of the estimate of where a section lies.
``home_dir`` is not one: it says where the file is. Neither is what
configures the training of a model or the generation of its training data,
which name an experiment tracker and cloud storage and are given to the
scripts that do those, by a configuration file.

The settings of a project (pixel size, age, image type, hemispheres) are not
kept here. They are in its ``project.json`` and are the ones that count for
that project.

The file is written whole, flushed to the disk and moved into place, as
``project.json`` is. A problem in reading it never keeps the server from
starting: the defaults are used and :attr:`UserSettings.status` says what
was found.

    ok             The file was read and every value in it is in force.
    missing        There is no file: nothing was ever set.
    unreadable     The file is there and cannot be read.
    malformed      The file is not JSON, or not a settings file.
    newer_version  The file was written under a schema this version does not know.
    invalid        The file was read, and some of its values are not settings of
                   this version or not values they take; the others are in force.

A file that could not be made sense of is written over by the next change;
what it held is not kept. Each change reads the file again and is laid over
what it holds then.
"""

from __future__ import annotations

import copy
import json
import logging
from typing import TYPE_CHECKING, Any, Literal

from pydantic import ValidationError

from belljar.config import BelljarConfig
from belljar.io.atomic import write_whole

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

__all__ = [
    "SCHEMA_VERSION",
    "SETTINGS_FILE",
    "NotASetting",
    "SettingsError",
    "UserSettings",
    "validation_problems",
]

logger = logging.getLogger(__name__)

SETTINGS_FILE = "settings.json"
SCHEMA_VERSION = 1

SECTIONS = frozenset(
    {
        "registration",
        "dense_registration",
        "atlas_cut",
        "refinement",
        "align",
        "detection",
        "atlas",
        "estimation",
    }
)
"""The sections of the configuration whose settings are kept in the file.

A section added to the configuration is kept only once it is named here.
"""

NOT_KEPT = (("estimation", "data_generation"),)
"""What lies inside a section that is kept and is not kept itself."""

Status = Literal["ok", "missing", "unreadable", "malformed", "newer_version", "invalid"]


class SettingsError(OSError):
    """The settings cannot be written; the message is fit to show a user."""


class NotASetting(ValueError):
    """A name that is no setting, or a value a setting does not take.

    Attributes:
        problems: One line per problem, each starting with the name of the
            setting, its fields joined by dots.
    """

    def __init__(self, problems: list[str]) -> None:
        super().__init__("; ".join(problems))
        self.problems = problems


class UserSettings:
    """The settings file of one home, read once and written on every change.

    Args:
        home_dir: The Belljar home.
        base: The configuration without any setting of the user: its
            defaults.

    Attributes:
        path: The file.
        values: What the user set, as the file nests it.
        status: What was found when the file was read.
        problem: What is wrong with the file, fit to show a user; None under
            the statuses ``ok`` and ``missing``.
    """

    def __init__(self, home_dir: Path, base: BelljarConfig) -> None:
        self.path = home_dir / SETTINGS_FILE
        self._base = _dump(base)
        self.values: dict[str, Any] = {}
        self.status: Status = "missing"
        self.problem: str | None = None
        self._read()

    @property
    def defaults(self) -> dict[str, Any]:
        """Every setting at its default."""
        return copy.deepcopy(self._base)

    def applied(self, config: BelljarConfig) -> BelljarConfig:
        """``config`` with the values of the user laid over it."""
        if not self.values:
            return config
        merged = merge(config.model_dump(mode="json"), self.values)
        return BelljarConfig.model_validate(merged)

    def set(self, values: dict[str, Any]) -> None:
        """Lay values over those kept, and write the file.

        Raises:
            NotASetting: If a name is no setting or a value is not one its
                setting takes; nothing is changed.
            SettingsError: If the file cannot be written; nothing is changed.
        """

        def change(kept: dict[str, Any]) -> dict[str, Any]:
            merged = merge(kept, values)
            problems = _problems(self._base, merged)
            if problems:
                raise NotASetting(problems)
            return merged

        self._change(change)

    def reset(
        self, keys: list[str] | None = None, check: Callable[[list[str]], None] | None = None
    ) -> list[str]:
        """Take settings out of the file, so that they follow their defaults again.

        Args:
            keys: The settings, each named by its fields joined by dots; a
                name that ends above a single setting takes every setting
                under it. None takes all of them.
            check: Called with the names before anything is written; what it raises
                keeps the file as it is.

        Returns:
            The names that were taken out or were not in the file, as given;
            every setting that was in the file when ``keys`` is None.

        Raises:
            NotASetting: If a name is no setting, or the settings left do not go with
                the defaults the others return to; nothing is changed.
            SettingsError: If the file cannot be written; nothing is changed.
        """
        taken: list[str] = []

        def change(kept: dict[str, Any]) -> dict[str, Any]:
            names = list(kept) if keys is None else keys
            unknown = [f"{key}: no such setting" for key in names if not self._is_setting(key)]
            if unknown:
                raise NotASetting(unknown)
            remaining = copy.deepcopy(kept)
            for key in names:
                _remove(remaining, key.split("."))
            problems = _problems(self._base, remaining)
            if problems:
                raise NotASetting(problems)
            if check is not None:
                check(names)
            taken[:] = names
            return remaining

        self._change(change)
        return taken

    def default_of(self, key: str) -> Any:
        """The default of a setting, or of every setting under a name."""
        found: Any = self._base
        for field in key.split("."):
            found = found[field]
        return copy.deepcopy(found)

    def _is_setting(self, key: str) -> bool:
        found: Any = self._base
        for field in key.split("."):
            if not isinstance(found, dict) or field not in found:
                return False
            found = found[field]
        return True

    def _read(self) -> None:
        self.values = {}
        self.status = "missing"
        self.problem = None
        try:
            raw = self.path.read_bytes()
        except FileNotFoundError:
            return
        except OSError as error:
            self._found("unreadable", f"The settings file cannot be read ({error})")
            return
        try:
            content = json.loads(raw)
        except (ValueError, RecursionError) as error:
            self._found("malformed", f"The settings file is not JSON ({error})")
            return
        version = content.get("schema_version") if isinstance(content, dict) else None
        values = content.get("values") if isinstance(content, dict) else None
        if type(version) is not int or version < 1 or not isinstance(values, dict):
            self._found("malformed", "The settings file does not hold settings")
            return
        if version > SCHEMA_VERSION:
            self._found(
                "newer_version",
                f"The settings file was written by a newer version of Belljar (schema {version}, "
                f"and this version reads schema {SCHEMA_VERSION})",
            )
            return
        self.values, dropped = _valid(self._base, values)
        if dropped:
            self._found(
                "invalid",
                "The settings file holds settings this version does not take, which are left "
                "out: " + "; ".join(dropped),
            )
        else:
            self.status = "ok"

    def _found(self, status: Status, problem: str) -> None:
        self.status = status
        self.problem = f"{problem}. The defaults are used in their place."
        logger.warning("%s: %s", self.path, self.problem)

    def _change(self, change: Callable[[dict[str, Any]], dict[str, Any]]) -> None:
        """Write what ``change`` makes of the values the file holds now."""
        self._read()
        values = change(self.values)
        content = {"schema_version": SCHEMA_VERSION, "values": values}
        encoded = (json.dumps(content, indent=2, allow_nan=False) + "\n").encode()
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            write_whole(self.path, encoded, durable=True)
        except OSError as error:
            logger.warning("The settings cannot be written (%s)", error)
            raise SettingsError(f"The settings cannot be written ({error})") from error
        self.values = values
        self.status = "ok"
        self.problem = None


def merge(base: dict[str, Any], updates: dict[str, Any]) -> dict[str, Any]:
    """``base`` with ``updates`` laid over it, objects field by field; neither is changed."""
    merged = copy.deepcopy(base)
    for key, value in updates.items():
        current = merged.get(key)
        if isinstance(current, dict) and isinstance(value, dict):
            merged[key] = merge(current, value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def _dump(config: BelljarConfig) -> dict[str, Any]:
    kept = config.model_dump(mode="json", include=set(SECTIONS))
    for fields in NOT_KEPT:
        _remove(kept, list(fields))
    return kept


def _not_kept(values: dict[str, Any]) -> list[tuple[list[str], str]]:
    """The fields of the configuration among the values that the file does not keep."""
    what = (
        "is not kept as a user setting; the settings kept are those of "
        + ", ".join(sorted(SECTIONS))
        + " (without "
        + ", ".join(".".join(fields) for fields in NOT_KEPT)
        + ")"
    )
    found = [
        ([name], what)
        for name in values
        if name in BelljarConfig.model_fields and name not in SECTIONS
    ]
    for fields in NOT_KEPT:
        inside: Any = values
        for field in fields:
            inside = inside.get(field, _ABSENT) if isinstance(inside, dict) else _ABSENT
        if inside is not _ABSENT:
            found.append((list(fields), what))
    return found


_ABSENT = object()


def _errors(base: dict[str, Any], values: dict[str, Any]) -> list[tuple[list[str], str]]:
    """What keeps values from being settings: the fields each problem is at, and what it is."""
    found = _not_kept(values)
    try:
        BelljarConfig.model_validate(merge(base, values))
    except ValidationError as error:
        found.extend(_located(error))
    return found


def _located(error: ValidationError) -> list[tuple[list[str], str]]:
    found: list[tuple[list[str], str]] = []
    for problem in error.errors():
        fields: list[str] = []
        for part in problem["loc"]:
            if not isinstance(part, str):
                break
            fields.append(part)
        # A check of several fields together ends its message as a sentence, and the
        # message is set inside one here.
        found.append((fields, problem["msg"].rstrip(".")))
    return found


def _lines(errors: list[tuple[list[str], str]]) -> list[str]:
    return [f"{'.'.join(fields) or 'settings'}: {what}" for fields, what in errors]


def validation_problems(error: ValidationError) -> list[str]:
    """One line per problem of a configuration, each starting with the name of its setting."""
    return _lines(_located(error))


def _problems(base: dict[str, Any], values: dict[str, Any]) -> list[str]:
    return _lines(_errors(base, values))


def _valid(base: dict[str, Any], values: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    """The values that are settings, and one line for each that was left out."""
    kept = copy.deepcopy(values)
    dropped: list[str] = []
    while errors := _errors(base, kept):
        removed = False
        for fields, what in errors:
            # A problem of several fields together is named by the object that holds them,
            # which may lie above what the file set.
            while fields and not _remove(kept, fields):
                fields = fields[:-1]
            if fields:
                removed = True
                dropped.append(f"{'.'.join(fields)}: {what}")
        if not removed:
            return {}, [*dropped, "settings: " + errors[0][1]]
    return kept, dropped


def _remove(values: dict[str, Any], fields: list[str]) -> bool:
    """Take a value out, and the objects left empty above it; tell whether it was there."""
    first, rest = fields[0], fields[1:]
    if first not in values:
        return False
    if not rest:
        del values[first]
        return True
    below = values[first]
    if not isinstance(below, dict) or not _remove(below, rest):
        return False
    if not below:
        del values[first]
    return True
