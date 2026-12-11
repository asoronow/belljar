"""A project: one folder that holds everything Belljar knows and makes of a set of sections.

The raw images stay where they are and the project records their paths.
What the steps produce goes into fixed folders of the project::

    project.json     the state: name, settings, sections in order, status of each step
    history.jsonl    one JSON line per change, appended and never rewritten
    max/  sharpened_detection/  detections/  estimates/  annotations/  review/  counts/  logs/
    tiles/           what the window shows of each section, in a folder named by its stem

``project.json`` is replaced whole on every change: the new content is
written to a file of its own beside it, named ``.project.json.<process>.<random>.tmp``,
flushed to the disk, and moved into place, and the folder is flushed after
it where the platform can, so a reader finds the state before the change or
after it, and so does a restart after a power cut. It holds one section per line. A process that is
killed while it writes can leave such a file behind, which nothing reads.

The state is written first and its line of the history after it, flushed to
the disk before the change is reported as made. A process that is killed
between the two leaves a state whose last change the history lacks: the
history can lag the state by one entry, and the state is the one to trust.
Killed while it appends, it leaves a last line that is cut short. Whoever
reads the history skips a line that is not JSON; the next line appended
starts on a line of its own.

Both files are UTF-8 with ``\\n`` at the end of a line on every platform.

No file of the project is indexed. An output has a fixed name made from the
stem of its section, so it is found by its path, and what an image is (its
size, its channels) is read once, when the project is created. Opening a
project reads ``project.json`` and nothing else. :meth:`Project.check` alone
lists folders, each of them once.

This module imports none of the libraries that read images until a project
is created, so that the server can open a project without loading them.
"""

from __future__ import annotations

import contextlib
import json
import logging
import os
import re
import threading
import unicodedata
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any, BinaryIO, Literal, TypedDict

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    TypeAdapter,
    ValidationError,
    field_validator,
    model_validator,
)

from belljar.config import AgeRange
from belljar.io.atomic import file_token, write_durably
from belljar.pipeline.params import PolaritySetting
from belljar.pipeline.progress import NoProgress
from belljar.types import SliceAlignment

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence

    from belljar.io.atomic import FileToken
    from belljar.pipeline.progress import Progress

__all__ = [
    "FOLDERS",
    "applies",
    "HISTORY_FILE",
    "PROJECT_FILE",
    "SCHEMA_VERSION",
    "SLICE_OF_SETTING",
    "STEPS",
    "AgeRange",
    "DetectionImage",
    "ImageFormat",
    "Mismatch",
    "Project",
    "ProjectError",
    "ProjectFile",
    "ProjectSettings",
    "Section",
    "StepState",
    "image_format",
    "migrate_pickle_alignment",
    "natural_key",
    "project_lock",
]

logger = logging.getLogger(__name__)

SCHEMA_VERSION = 2
PROJECT_FILE = "project.json"
HISTORY_FILE = "history.jsonl"
FOLDERS = (
    "max",
    "sharpened_detection",
    "detections",
    "estimates",
    "annotations",
    "review",
    "counts",
    "logs",
    "tiles",
)

StepName = Literal["max_projection", "sharpen", "estimate", "align", "detect", "count"]
StepStatus = Literal["pending", "done", "failed"]
SummaryValue = int | float | str | bool | None


@dataclass(frozen=True)
class _Output:
    """Where a step leaves its output for a section.

    Attributes:
        folder: The folder of the project it is in.
        name: The name of the file, with ``{stem}`` for the stem of the
            section.
        per_section: Whether each section has a file of its own. A step
            without one writes a single file for all its sections.
        earlier: The names earlier versions gave the file. A section that
            has one of them, and not the file of this version, still has its
            output.
    """

    folder: str
    name: str
    per_section: bool = True
    earlier: tuple[str, ...] = ()

    def names(self, stem: str) -> tuple[str, ...]:
        """Every name the output of a section may have, that of this version first."""
        return tuple(name.format(stem=stem) for name in (self.name, *self.earlier))


_OUTPUTS: dict[str, _Output] = {
    "max_projection": _Output("max", "{stem}.tif"),
    "sharpen": _Output("sharpened_detection", "{stem}.tif"),
    "estimate": _Output("estimates", "estimates.json", per_section=False),
    "align": _Output("annotations", "Annotation_{stem}.tif", earlier=("Annotation_{stem}.npy",)),
    "detect": _Output("detections", "{stem}.json", earlier=("{stem}.pkl",)),
    "count": _Output("counts", "count_results.csv", per_section=False),
}

STEPS: tuple[StepName, ...] = (
    "max_projection",
    "sharpen",
    "estimate",
    "align",
    "detect",
    "count",
)
"""The steps a project keeps a status of, in the order they run."""


def applies(step: str, section: Section) -> bool:
    """Whether a step is run for a section: the one rule the runs and the counts go by.

    A max projection is for a section that has a stack; sharpening,
    detection and counting are for one that has a detection image.
    """
    if step == "max_projection":
        return section.has_stack
    if step in ("sharpen", "detect", "count"):
        return section.detection is not None
    return True


class ProjectError(ValueError):
    """A folder is not a project that can be opened, or a change does not fit the project."""


_EARLIER_HEMISPHERES = {"both": "whole", "one": "left"}


class _DesktopSlice:
    """What the desktop app pickled the alignment of a section as; it takes any attribute."""


_PICKLED_ALIGNMENT = TypeAdapter(SliceAlignment)
_MAX_SECTIONS_PICKLED = 100_000

SLICE_OF_SETTING = {"whole": "W", "left": "L", "right": "R"}
"""What an alignment names for each value of ``ProjectSettings.hemispheres``."""


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class ProjectSettings(_Model):
    """What the user says of the sections of a project as a whole.

    Attributes:
        pixel_size_um: Width of a pixel of the alignment images in
            micrometres; None while it has not been given.
        detection_pixel_size_um: Width of a pixel of the detection images
            in micrometres. None when it has not been given: it is then
            that of the alignment images, scaled by how much wider the
            detection image of a section is.
        age: The age range of the animals.
        image_type: How the images show their tissue; ``"auto"`` decides
            image by image.
        hemispheres: What of a brain an image shows, by the side of the
            image it is on: ``"whole"`` for a whole section, ``"left"`` for
            the half that lies on the left of the image of a whole section,
            ``"right"`` for the half on its right. Which is the left of the
            animal depends on how the section was mounted, which the image
            does not tell. ``"both"`` and ``"one"``, as a project made
            before the halves were told apart states them, are read as
            ``"whole"`` and ``"left"``.
        detection_multichannel: Whether the detection images have several
            channels, each counted on its own. A max projection then keeps
            the channels of a stack apart; without it a detection TIFF of
            several channels is refused.
    """

    pixel_size_um: float | None = Field(default=None, gt=0)
    detection_pixel_size_um: float | None = Field(default=None, gt=0)
    age: AgeRange = "adult"
    image_type: PolaritySetting = "auto"
    hemispheres: Literal["whole", "left", "right"] = "whole"
    detection_multichannel: bool = False

    @field_validator("hemispheres", mode="before")
    @classmethod
    def _as_now_named(cls, stated: object) -> object:
        return _EARLIER_HEMISPHERES.get(stated, stated) if isinstance(stated, str) else stated


class StepState(_Model):
    """How a step stands for one section, once it has been run.

    Attributes:
        status: ``"done"`` or ``"failed"``. A step that has not been run has
            no state.
        summary: A few numbers or words of the run, by name.
    """

    status: Literal["done", "failed"]
    summary: dict[str, SummaryValue] = Field(default_factory=dict)


class DetectionImage(_Model):
    """The image of a section that its cells are detected in, as read when it was paired.

    Its fields are those :class:`Section` holds of the alignment image.
    """

    source: str
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    channels: int = Field(gt=0)
    bit_depth: int | None = Field(gt=0)
    planes: int = Field(gt=0)
    size_bytes: int = Field(ge=0)


class Section(_Model):
    """One section and what was read of its images when the project was created.

    A section has the image it is aligned by, a background stain, and may
    have a second one its cells are detected in, of the same section at any
    resolution. The two were paired when the project was made, and the
    pairing is kept here and not worked out again.

    Attributes:
        stem: The name of the alignment image up to its first dot, which
            every output of the section is named by.
        source: The absolute path of the alignment image.
        detection: The detection image; None for a section no cells are
            detected in.
        width: Width of the image in pixels.
        height: Height of the image in pixels.
        channels: Channels of the image, as the display tiles show them
            (:mod:`belljar.viewer.tiles`): those of the channel axis of a
            TIFF, whether they are kept as pages or not, or without one the
            samples of a pixel; one for a grey PNG or JPEG, and three for
            any other, its alpha left out.
        bit_depth: Bits per sample; None when the format does not tell.
        planes: Planes of each channel, which are shown and processed as
            their maximum: 1 for a PNG or a JPEG. For a TIFF whose layout
            the tiles are not made of (a time axis, an alpha sample, pages
            that are no stack), ``channels`` is the samples of a pixel and
            ``planes`` the number of pages. So are both in a project made
            before the two were read this way.
        size_bytes: Size of the file.
        steps: The state of each step that has been run.
    """

    # An output is named by the stem, so the stem may not lead out of the folder of the output.
    stem: str = Field(pattern=r"^[^./\\\x00]+$")
    source: str
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    channels: int = Field(gt=0)
    bit_depth: int | None = Field(gt=0)
    planes: int = Field(gt=0)
    size_bytes: int = Field(ge=0)
    detection: DetectionImage | None = None
    steps: dict[StepName, StepState] = Field(default_factory=dict)

    @property
    def has_stack(self) -> bool:
        """Whether an image of the section has planes for a max projection to flatten."""
        return self.planes > 1 or (self.detection is not None and self.detection.planes > 1)


class ProjectFile(_Model):
    """The content of ``project.json``.

    Attributes:
        schema_version: The version of this layout. Version 1 had no
            detection images; a project of it is read as it is and written
            as version 2.
        name: The name of the project.
        created: When it was created, in UTC, as ISO 8601.
        settings: The settings of the project.
        sections: The sections, in their order through the brain.
    """

    schema_version: Literal[1, 2] = SCHEMA_VERSION
    name: str = Field(min_length=1)
    created: str
    settings: ProjectSettings = Field(default_factory=ProjectSettings)
    sections: list[Section]

    @model_validator(mode="after")
    def _stems_are_unique(self) -> ProjectFile:
        self.schema_version = SCHEMA_VERSION
        seen: dict[str, str] = {}
        for section in self.sections:
            key = _stem_key(section.stem)
            if key in seen:
                raise ValueError(
                    f"the sections {seen[key]!r} and {section.stem!r} would share their outputs"
                    if seen[key] != section.stem
                    else f"two sections have the stem {section.stem!r}"
                )
            seen[key] = section.stem
        return self


@dataclass(frozen=True)
class Mismatch:
    """One place where the project file and the files on disk disagree.

    Attributes:
        kind: ``"source_missing"``: the raw image is not where the project
            recorded it. ``"output_missing"``: the step is marked done and
            its output is not there. ``"output_unrecorded"``: the output of
            the section is there and the step is not marked done.
        section: The stem of the section; None for an output that all the
            sections of a step share, which is reported once however many
            of them are marked done.
        step: The step, or None for a raw image.
        path: The file in question.
    """

    kind: Literal["source_missing", "output_missing", "output_unrecorded"]
    section: str | None
    step: StepName | None
    path: Path


def _stem_key(stem: str) -> str:
    """What two stems share when their outputs would be one file on some filesystem.

    macOS and Windows keep one file for two names that differ in case, and
    macOS for two that spell an accented letter differently.
    """
    return unicodedata.normalize("NFC", unicodedata.normalize("NFC", stem).casefold())


def natural_key(name: str) -> tuple[tuple[str | int, ...], str]:
    """Sort key that orders names as a person reads them: ``s2`` before ``s10``.

    Runs of digits compare as numbers and the rest without regard to case.
    Names that differ only in case, or in leading zeros, fall back to plain
    order.
    """
    parts = re.split(r"(\d+)", name.casefold())
    # The split alternates text and digits, so a position holds the same type in every key.
    return tuple(int(part) if index % 2 else part for index, part in enumerate(parts)), name


_LOCKS: dict[str, threading.RLock] = {}
_LOCKS_GUARD = threading.Lock()


def project_lock(folder: Path) -> threading.RLock:
    """The lock of a project folder: one for the folder, however it is spelled, in this process.

    Whoever reads a project in order to change it holds the lock from the
    reading to the writing. The methods of :class:`Project` that change the
    state take it themselves; a thread that holds it may take it again.
    """
    key = os.path.realpath(folder)
    with _LOCKS_GUARD:
        lock = _LOCKS.get(key)
        if lock is None:
            lock = _LOCKS[key] = threading.RLock()
        return lock


class Project:
    """A project folder and its state, as read from or just written to ``project.json``.

    Every method that changes the state writes ``project.json`` and appends
    to the history before it returns; when the writing fails, the object holds
    the state as it was before the change. Any number of objects, on any thread of
    the process, may hold one folder and change it. A change is made under
    :func:`project_lock`, and starts by looking whether ``project.json`` is
    still the file this object last read or wrote; when another object has
    written it meanwhile, the state is read again and the change is made to
    that, so no object writes over what another one changed. An object that
    only reads sees the state as of its own last reading or change. Another
    process that writes the folder is not kept out by the lock: its changes
    are taken in the same way, and one made between the look and the write is
    lost.

    Attributes:
        folder: The folder of the project.
        state: The content of ``project.json``, to be read. It is changed
            through the methods only: a section changed in place is written
            as it was. A change may replace the object with one read anew.
    """

    def __init__(
        self,
        folder: Path,
        state: ProjectFile,
        token: FileToken | None = None,
        lines: dict[str, str] | None = None,
    ) -> None:
        self.folder = folder
        self.state = state
        self._by_stem = {section.stem: section for section in state.sections}
        # The line of each section as project.json holds it, kept so that a save encodes only
        # the sections that changed since the last one.
        self._lines: dict[str, str] = {} if lines is None else lines
        self._token = token
        self._lock = project_lock(folder)

    @classmethod
    def preview(
        cls,
        images: Path | Sequence[Path],
        detection_images: Path | Sequence[Path] | None = None,
        progress: Progress | None = None,
        multichannel: bool = False,
    ) -> list[Section]:
        """The sections :meth:`create` would make of the images given, and nothing made.

        ``multichannel`` is the setting ``detection_multichannel`` the
        detection images are read by.

        Raises:
            ProjectError: If there is no image, one cannot be read, or two
                share a stem, or the detection images are not as many as the
                others.
            StepCancelled: If the progress cancelled the reading.
        """
        from belljar.io.formats import section_stem

        if progress is None:
            progress = NoProgress()
        sources = _sources(images)
        paired = _paired(len(sources), detection_images)
        sections: list[Section] = []
        for index, (source, detection) in enumerate(zip(sources, paired, strict=True)):
            progress.raise_if_cancelled()
            progress.report(
                index, len(sources), f"Reading {source.name}", section=section_stem(source)
            )
            section = _read_section(source)
            section.detection = _read_detection(detection, multichannel)
            sections.append(section)
        return sections

    @classmethod
    def create(
        cls,
        folder: Path,
        images: Path | Sequence[Path],
        *,
        detection_images: Path | Sequence[Path] | None = None,
        name: str | None = None,
        settings: ProjectSettings | None = None,
        progress: Progress | None = None,
    ) -> Project:
        """Make a project in ``folder`` of the images given, reading each image's header once.

        The sections are put in the natural order of the names of their
        images. Detection images are paired with them one to one in the
        natural order of their own names, whatever those are. Nothing is
        made in ``folder`` until every image has been read, and a creation
        that does not finish removes the folders and the files it made
        itself, and nothing else. ``project.json`` and the
        history are made only where there is none: a file of either name
        that is there, or turns up while the images are read, is left as it
        is and the creation refused.

        Args:
            folder: Where the project goes; made if it is not there.
            images: A folder, whose supported images are taken, or the
                images themselves.
            detection_images: A folder or the images the cells are detected
                in, one for each of ``images``; None when the cells are
                detected in ``images`` themselves.
            name: Name of the project; the name of the folder when None.
            settings: Settings of the project; the defaults when None.
            progress: Told of each image before it is read, and asked
                before each whether to go on.

        Raises:
            ProjectError: If the folder holds a project or the history of
                one already, there is no image, one cannot be read, or two
                share a stem, or the detection images are not as many as the
                others.
            StepCancelled: If the progress cancelled the creation.
        """
        if progress is None:
            progress = NoProgress()
        _refuse_project(folder)
        if settings is None:
            settings = ProjectSettings()
        multichannel = settings.detection_multichannel
        sections = cls.preview(images, detection_images, progress, multichannel)
        _refuse_formats(sections, alignment=True, multichannel=multichannel)
        progress.raise_if_cancelled()
        try:
            state = ProjectFile(
                name=name if name is not None else folder.absolute().name,
                created=_now(),
                settings=settings,
                sections=sections,
            )
        except ValidationError as error:
            raise ProjectError("; ".join(_messages(error))) from error
        project = cls(folder, state)
        folders_made: list[Path] = []
        files_made: list[Path] = []
        with project._lock:
            _refuse_project(folder)
            try:
                for wanted in (*_missing(folder), *(folder / name for name in FOLDERS)):
                    if _make_folder(wanted):
                        folders_made.append(wanted)
                project._token = write_durably(folder / PROJECT_FILE, project._content(), new=True)
                files_made.append(folder / PROJECT_FILE)
                with open(folder / HISTORY_FILE, "xb") as history:
                    files_made.append(folder / HISTORY_FILE)
                    line = _history_line("created", name=state.name, sections=len(sections))
                    _append(history, line)
            except BaseException as error:
                for file_made in files_made:
                    with contextlib.suppress(OSError):
                        file_made.unlink()
                for folder_made in reversed(folders_made):
                    with contextlib.suppress(OSError):
                        folder_made.rmdir()
                if isinstance(error, FileExistsError):
                    raise ProjectError(
                        f"{folder} came to hold a project while this one was made"
                    ) from error
                raise
        # The project is made: a report that fails takes nothing back.
        try:
            progress.report(len(sections), len(sections), "Project created")
        except Exception:
            logger.exception("The creation of the project %s could not be reported", folder)
        logger.info("Created the project %s with %d sections", folder, len(state.sections))
        return project

    @classmethod
    def open(cls, folder: Path) -> Project:
        """Read the project of a folder; no other file than ``project.json`` is looked at.

        Raises:
            ProjectError: If the folder holds no project, or one this code
                cannot read: a file the system refuses to read, one written
                under a newer schema, holding a field it does not know, or
                not fitting the schema otherwise.
        """
        return cls(folder, *_load(folder))

    def output_path(self, step: StepName, stem: str) -> Path:
        """Where ``step`` leaves its output for the section ``stem``.

        A section whose output an earlier version wrote may have it under
        another name beside this one; :meth:`is_done` and :meth:`check`
        take either.
        """
        output = _output(step)
        return self.folder / output.folder / output.name.format(stem=stem)

    def detection_max_path(self, stem: str) -> Path:
        """Where the max projection of the detection image of the section ``stem`` is kept."""
        return self.folder / "max_detection" / f"{stem}.tif"

    def detection_tiles_folder(self, stem: str) -> Path:
        """Where the display tiles of the detection image of the section ``stem`` are kept."""
        return self.folder / "tiles_detection" / stem

    def tiles_folder(self, stem: str) -> Path:
        """Where the display tiles of the section ``stem`` are kept.

        A project made before it kept tiles has no ``tiles`` folder until
        the first tiles are built.
        """
        return self.folder / "tiles" / stem

    def is_done(self, step: StepName, stem: str) -> bool:
        """Whether a step need not be run again for a section.

        It need not when its status says done and its output is in place,
        which is looked up by its path, and for an output an earlier version
        wrote by the path it had then.

        Raises:
            ProjectError: If there is no such step or section.
        """
        state = self._section(stem).steps.get(step)
        if state is None or state.status != "done":
            return False
        output = _output(step)
        folder = self.folder / output.folder
        return any((folder / name).is_file() for name in output.names(stem))

    def remaining(self, step: StepName, stems: Iterable[str] | None = None) -> list[str]:
        """The sections among ``stems`` a step has yet to be run for, in the order given.

        Args:
            step: The step.
            stems: The sections asked about; all of them, in the order of
                the project, when None. One file is looked up per section,
                and one more where it has the output of an earlier version.

        Raises:
            ProjectError: If there is no such step or section.
        """
        asked = [section.stem for section in self.state.sections] if stems is None else stems
        return [stem for stem in asked if not self.is_done(step, stem)]

    def mark(
        self,
        step: StepName,
        stem: str,
        status: StepStatus,
        summary: dict[str, Any] | None = None,
    ) -> None:
        """Record how a step stands for a section.

        Args:
            step: The step.
            stem: The section.
            status: ``"pending"`` forgets the state of the step.
            summary: A few numbers or words of the run, built in or NumPy's;
                a number that is not finite is kept as None.

        Raises:
            ProjectError: If there is no such step or section, or the
                summary holds a value of another kind.
        """
        _output(step)
        kept: dict[str, Any] = {}
        if summary:
            from belljar.io.strict_json import strict

            try:
                kept = strict(summary)
            except TypeError as error:
                raise ProjectError(f"summary: {error}") from error
        state: StepState | None = None
        if status != "pending":
            try:
                state = StepState(status=status, summary=kept)
            except ValidationError as error:
                raise ProjectError("; ".join(_messages(error))) from error
        with self._lock:
            self._refresh()
            section = self._section(stem)
            steps, line = section.steps, self._lines.pop(stem, None)
            section.steps = {name: held for name, held in steps.items() if name != step}
            if state is not None:
                section.steps[step] = state
            try:
                self._save()
            except BaseException:
                section.steps = steps
                if line is None:
                    self._lines.pop(stem, None)
                else:
                    self._lines[stem] = line
                raise
            self._record("step", step=step, section=stem, status=status, summary=kept)

    def mark_many(
        self,
        step: StepName,
        marks: dict[str, tuple[Literal["done", "failed"], dict[str, Any]]],
    ) -> None:
        """Record how a step stands for several sections, writing ``project.json`` once.

        Args:
            step: The step.
            marks: The status and the summary of each section, by its stem.

        Raises:
            ProjectError: As :meth:`mark` raises it; nothing is recorded then.
        """
        from belljar.io.strict_json import strict

        _output(step)
        states: dict[str, StepState] = {}
        for stem, (status, summary) in marks.items():
            try:
                states[stem] = StepState(status=status, summary=strict(summary))
            except TypeError as error:
                raise ProjectError(f"summary: {error}") from error
            except ValidationError as error:
                raise ProjectError("; ".join(_messages(error))) from error
        with self._lock:
            self._refresh()
            sections = {stem: self._section(stem) for stem in states}
            before = {
                stem: (section.steps, self._lines.pop(stem, None))
                for stem, section in sections.items()
            }
            for stem, section in sections.items():
                section.steps = {**section.steps, step: states[stem]}
            try:
                self._save()
            except BaseException:
                for stem, (steps, line) in before.items():
                    sections[stem].steps = steps
                    if line is None:
                        self._lines.pop(stem, None)
                    else:
                        self._lines[stem] = line
                raise
            self._record(
                "steps",
                step=step,
                sections={stem: state.status for stem, state in states.items()},
            )

    def set_order(self, stems: Sequence[str]) -> None:
        """Put the sections in the order given.

        Raises:
            ProjectError: If ``stems`` is not every section of the project,
                each once.
        """
        order = list(stems)
        given = set(order)
        with self._lock:
            self._refresh()
            problems: list[str] = []
            if len(given) != len(order):
                problems.append("a section is named more than once")
            unknown = sorted(given - self._by_stem.keys(), key=natural_key)
            if unknown:
                problems.append("not in the project: " + _listed(unknown))
            missing = [stem for stem in self._by_stem if stem not in given]
            if missing:
                problems.append("left out: " + _listed(missing))
            if problems:
                raise ProjectError("order: " + "; ".join(problems))
            if order == [section.stem for section in self.state.sections]:
                return
            sections = self.state.sections
            self.state.sections = [self._by_stem[stem] for stem in order]
            try:
                self._save()
            except BaseException:
                self.state.sections = sections
                raise
            self._record("order", order=order)

    def set_settings(self, settings: ProjectSettings) -> None:
        """Replace the settings; the history takes the fields that changed.

        The detection images are read again when ``detection_multichannel``
        changes, as :meth:`with_multichannel` reads them.
        """
        after = settings.model_dump(mode="json")
        with self._lock:
            self._refresh()
            before = self.state.settings.model_dump(mode="json")
            changed = {
                field: {"from": before[field], "to": value}
                for field, value in after.items()
                if before[field] != value
            }
            if not changed:
                return
            kept, sections, lines = self.state.settings, self.state.sections, dict(self._lines)
            if "detection_multichannel" in changed:
                self.state.sections = self.with_multichannel(settings.detection_multichannel)
                self._by_stem = {section.stem: section for section in self.state.sections}
                self._lines.clear()
            self.state.settings = settings
            try:
                self._save()
            except BaseException:
                self.state.settings, self.state.sections = kept, sections
                self._by_stem = {section.stem: section for section in sections}
                self._lines.update(lines)
                raise
            self._record("settings", changed=changed)

    def with_multichannel(self, multichannel: bool) -> list[Section]:
        """The sections with their detection images read as the setting has them; nothing is made.

        A TIFF without axes is read as other channels and planes when the
        setting changes. What sharpening and the max projection made of such
        an image is not of it as it is read now, so both steps are forgotten
        for its section. An image that is not there any more stays as it
        was read.

        Raises:
            ProjectError: If a detection image cannot be read.
        """
        sections: list[Section] = []
        for section in self.state.sections:
            source = None if section.detection is None else Path(section.detection.source)
            read = _read_detection(source, multichannel) if source and source.is_file() else None
            if read is not None and read != section.detection:
                steps = {
                    step: state
                    for step, state in section.steps.items()
                    if step not in ("max_projection", "sharpen")
                }
                section = section.model_copy(update={"detection": read, "steps": steps})
            sections.append(section)
        return sections

    def with_detection_images(
        self, detection_images: Path | Sequence[Path] | None, multichannel: bool | None = None
    ) -> list[Section]:
        """The sections as they would be with other detection images, or none; nothing is made.

        The images are paired with the sections as :meth:`create` pairs them,
        and read by ``multichannel``, or when it is None by the setting of
        the project.
        What sharpening and the max projection made of the images before is
        not theirs, so both steps are forgotten for every section.

        Raises:
            ProjectError: As :meth:`preview` raises it of detection images.
        """
        if multichannel is None:
            multichannel = self.state.settings.detection_multichannel
        paired = _paired(len(self.state.sections), detection_images)
        return [
            section.model_copy(
                update={
                    "detection": _read_detection(detection, multichannel),
                    "steps": {
                        step: state
                        for step, state in section.steps.items()
                        if step not in ("max_projection", "sharpen")
                    },
                }
            )
            for section, detection in zip(self.state.sections, paired, strict=True)
        ]

    def set_detection_images(self, detection_images: Path | Sequence[Path] | None) -> None:
        """Give the sections other detection images, or none, writing ``project.json`` once.

        The sections become those of :meth:`with_detection_images`. No file
        is removed.

        Raises:
            ProjectError: As :meth:`preview` raises it of detection images.
        """
        with self._lock:
            self._refresh()
            kept, lines = self.state.sections, dict(self._lines)
            sections = self.with_detection_images(detection_images)
            _refuse_formats(
                sections,
                alignment=False,
                multichannel=self.state.settings.detection_multichannel,
            )
            self.state.sections = sections
            self._by_stem = {section.stem: section for section in sections}
            self._lines.clear()
            try:
                self._save()
            except BaseException:
                self.state.sections = kept
                self._by_stem = {section.stem: section for section in kept}
                self._lines.update(lines)
                raise
            self._record(
                "detection_images",
                images=[
                    None if section.detection is None else section.detection.source
                    for section in sections
                ],
            )

    def detection_max(self, stem: str) -> Path | None:
        """The max projection of the detection image a section has now; None when none was made.

        The file alone does not tell: one made of an image the section had
        before stays where it was.
        """
        state = self._section(stem).steps.get("max_projection")
        path = self.detection_max_path(stem)
        return path if state is not None and state.status == "done" and path.is_file() else None

    def step_counts(self) -> dict[StepName, dict[StepStatus, int]]:
        """How many sections each step is pending, done and failed for, by the status alone.

        Only the sections a step applies to are counted, as :func:`applies` tells.
        """
        counts: dict[StepName, dict[StepStatus, int]] = {
            step: {"pending": 0, "done": 0, "failed": 0} for step in STEPS
        }
        for section in self.state.sections:
            for step in STEPS:
                if applies(step, section):
                    state = section.steps.get(step)
                    counts[step]["pending" if state is None else state.status] += 1
        return counts

    def check(self) -> list[Mismatch]:
        """Compare the project file with the files on disk, changing neither.

        Each folder of outputs, and each folder that holds raw images, is
        listed once. A folder that is not there, or cannot be listed, counts
        as empty: what the project expects in it is reported missing. An
        output that every section of a step shares is reported once when it
        is missing, and never as unrecorded: its being there says nothing of
        any one section. An output an earlier version wrote under another
        name counts as the output of its section: it is not reported
        missing, and when its step is not marked done it is the file
        reported as unrecorded.

        Returns:
            The mismatches, section by section in the order of the project;
            a shared output stands where the first section marked done does.
        """
        listings: dict[str, frozenset[str]] = {}

        def present(path: Path) -> bool:
            parent = str(path.parent)
            names = listings.get(parent)
            if names is None:
                names = listings[parent] = _names(parent)
            return path.name in names

        found: list[Mismatch] = []
        shared_reported: set[StepName] = set()
        for section in self.state.sections:
            source = Path(section.source)
            if not present(source):
                found.append(Mismatch("source_missing", section.stem, None, source))
            for step in STEPS:
                state = section.steps.get(step)
                done = state is not None and state.status == "done"
                path = self.output_path(step, section.stem)
                if not _OUTPUTS[step].per_section:
                    if done and step not in shared_reported and not present(path):
                        shared_reported.add(step)
                        found.append(Mismatch("output_missing", None, step, path))
                    continue
                there = [
                    path.with_name(name)
                    for name in _OUTPUTS[step].names(section.stem)
                    if present(path.with_name(name))
                ]
                if done and not there:
                    found.append(Mismatch("output_missing", section.stem, step, path))
                elif not done and there:
                    found.append(Mismatch("output_unrecorded", section.stem, step, there[0]))
        return found

    def _section(self, stem: str) -> Section:
        section = self._by_stem.get(stem)
        if section is None:
            raise ProjectError(f"the project has no section {stem!r}")
        return section

    def _refresh(self) -> None:
        """Take in the state another writer left, if ``project.json`` is not the file last seen."""
        try:
            current = file_token(os.stat(self.folder / PROJECT_FILE))
        except OSError:
            current = None
        if current is None or current != self._token:
            self.state, self._token, self._lines = _load(self.folder)
            self._by_stem = {section.stem: section for section in self.state.sections}

    def _content(self) -> bytes:
        """The state as ``project.json`` holds it."""
        lines = self._lines
        for section in self.state.sections:
            if section.stem not in lines:
                lines[section.stem] = section.model_dump_json()
        head = self.state.model_dump_json(exclude={"sections"})
        sections = ",\n".join([lines[section.stem] for section in self.state.sections])
        return f'{head[:-1]},"sections":[\n{sections}\n]}}\n'.encode()

    def note(self, event: str, **details: Any) -> None:
        """Add a line to the history for a change to a file of the project other than its state.

        Args:
            event: What happened, in a word.
            details: What the line says of it, as JSON takes it.
        """
        with self._lock:
            self._record(event, **details)

    def _save(self) -> None:
        self._token = write_durably(self.folder / PROJECT_FILE, self._content())

    def record(self, event: str, **details: Any) -> None:
        """Add a line to the history of the project, for a change kept beside ``project.json``."""
        with self._lock:
            self._record(event, **details)

    def _record(self, event: str, **details: Any) -> None:
        line = _history_line(event, **details)
        with open(self.folder / HISTORY_FILE, "ab+") as history:
            # A line cut short by a process that was killed is closed, so that this one does
            # not run on from it.
            if history.seek(0, os.SEEK_END) > 0:
                history.seek(-1, os.SEEK_END)
                if history.read(1) != b"\n":
                    line = b"\n" + line
            _append(history, line)


def _history_line(event: str, **details: Any) -> bytes:
    line = json.dumps({"time": _now(), "event": event, **details}, allow_nan=False)
    return f"{line}\n".encode()


def _append(history: BinaryIO, line: bytes) -> None:
    history.write(line)
    history.flush()
    os.fsync(history.fileno())


def _refuse_project(folder: Path) -> None:
    """Refuse a folder in which a new project would meet the files of another."""
    if os.path.lexists(folder) and not folder.is_dir():
        raise ProjectError(f"{folder} is not a folder")
    if os.path.lexists(folder / PROJECT_FILE):
        raise ProjectError(f"{folder} already holds a project")
    if os.path.lexists(folder / HISTORY_FILE):
        raise ProjectError(
            f"{folder} already holds the history of a project, {HISTORY_FILE}, and no "
            f"{PROJECT_FILE}"
        )


def _make_folder(folder: Path) -> bool:
    """Make a folder unless it is there; tell whether this call made it."""
    try:
        folder.mkdir()
    except FileExistsError:
        if folder.is_dir():
            return False
        raise ProjectError(f"{folder} is not a folder") from None
    except NotADirectoryError:
        raise ProjectError(f"{folder.parent} is not a folder") from None
    return True


def _load(folder: Path) -> tuple[ProjectFile, FileToken, dict[str, str]]:
    """Read the ``project.json`` of a folder.

    Returns:
        The state, what tells the file from the next one written, and the
        lines of the sections as :func:`_section_lines` finds them.
    """
    path = folder / PROJECT_FILE
    try:
        with open(path, "rb") as file:
            content = file.read()
            token = file_token(os.fstat(file.fileno()))
    except (FileNotFoundError, NotADirectoryError):
        raise ProjectError(f"{folder} holds no project: there is no {PROJECT_FILE}") from None
    except OSError as error:
        raise ProjectError(f"{path} cannot be read: {error}") from error
    try:
        state = ProjectFile.model_validate_json(content)
    except ValidationError as error:
        raise _unreadable(path, content, error) from error
    return state, token, _section_lines(content, state)


def _section_lines(content: bytes, state: ProjectFile) -> dict[str, str]:
    """The line of each section in a ``project.json`` laid out one section per line.

    A save then writes these lines back and encodes only the sections that
    changed, the first save after a reading too. A file laid out otherwise,
    by hand or by another program, gives no lines, and its first save encodes
    every section.

    Args:
        content: The file, which was valid and gave ``state``.
        state: The state read from it.

    Returns:
        The JSON of every section by its stem, or nothing unless every line
        between the first and the last two is one section.
    """
    sections = state.sections
    lines = content.split(b"\n")
    if (
        len(lines) != len(sections) + 3
        or not lines[0].endswith(b'"sections":[')
        or lines[-2:] != [b"]}", b""]
    ):
        return {}
    found: dict[str, str] = {}
    last = len(sections) - 1
    for index, section in enumerate(sections):
        line = lines[index + 1]
        if index != last:
            if not line.endswith(b"},"):
                return {}
            line = line[:-1]
        # A line that opens with the stem of its section opens that section, since a line
        # break stands only between values. When every line opens its own section, each line
        # also ends it.
        opening = f'{{"stem":{json.dumps(section.stem, ensure_ascii=False)},'.encode()
        if not line.startswith(opening) or not line.endswith(b"}"):
            return {}
        found[section.stem] = line.decode()
    return found


def _output(step: str) -> _Output:
    output = _OUTPUTS.get(step)
    if output is None:
        raise ProjectError(f"a project has no step {step!r}; its steps are {', '.join(STEPS)}")
    return output


def _missing(folder: Path) -> list[Path]:
    """The folder and those above it that are not there, the outermost first."""
    missing: list[Path] = []
    current = folder.absolute()
    while not current.exists():
        missing.append(current)
        current = current.parent
    return missing[::-1]


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _listed(names: Sequence[str], limit: int = 5, separator: str = ", ") -> str:
    shown = separator.join(names[:limit])
    return shown if len(names) <= limit else f"{shown} and {len(names) - limit} more"


def _messages(error: ValidationError) -> list[str]:
    return [
        f"{'.'.join(str(part) for part in item['loc']) or 'project'}: {item['msg']}"
        for item in error.errors()
    ]


def _names(folder: str) -> frozenset[str]:
    try:
        return frozenset(os.listdir(folder))
    except OSError:
        return frozenset()


def _unreadable(path: Path, content: bytes, error: ValidationError) -> ProjectError:
    """Say why a project file cannot be read, a newer schema first of all."""
    try:
        written = json.loads(content)
    except ValueError:
        return ProjectError(f"{path} is not JSON")
    version = written.get("schema_version") if isinstance(written, dict) else None
    if type(version) is int and version > SCHEMA_VERSION:
        return ProjectError(
            f"{path} was written by a newer Belljar (schema version {version}); this one reads "
            f"projects up to schema version {SCHEMA_VERSION}"
        )
    return ProjectError(f"{path} is not a project file: " + _listed(_messages(error)))


def _sources(images: Path | Sequence[Path]) -> list[Path]:
    """The images of a new project, as absolute paths in natural order of their names."""
    from belljar.io.formats import is_supported_image, list_images, section_stem

    if isinstance(images, Path):
        if not images.is_dir():
            raise ProjectError(f"the folder of images does not exist: {images}")
        try:
            sources = list_images(images)
        except OSError as error:
            raise ProjectError(f"the folder of images cannot be listed: {error}") from error
        if not sources:
            raise ProjectError(f"the folder holds no image: {images}")
    else:
        sources = list(images)
        if not sources:
            raise ProjectError("no image was given")
        unsupported = [str(path) for path in sources if not is_supported_image(path)]
        if unsupported:
            raise ProjectError("not an image Belljar reads: " + _listed(unsupported))

    by_stem: dict[str, list[str]] = {}
    for path in sources:
        by_stem.setdefault(_stem_key(section_stem(path)), []).append(path.name)
    shared = [f"{', '.join(names)}" for names in by_stem.values() if len(names) > 1]
    if shared:
        raise ProjectError(
            "images whose names are the same up to the first dot, but for case and the "
            "spelling of accents, would share their outputs: " + _listed(shared, separator="; ")
        )
    return sorted((path.absolute() for path in sources), key=lambda path: natural_key(path.name))


def _paired(count: int, detection_images: Path | Sequence[Path] | None) -> Sequence[Path | None]:
    """The detection image of each of ``count`` sections, in natural order of their names.

    Raises:
        ProjectError: If there are not as many as the sections.
    """
    if detection_images is None:
        return [None] * count
    paired = _sources(detection_images)
    if len(paired) != count:
        raise ProjectError(
            f"There are {count} alignment images and {len(paired)} detection "
            "images. Every section needs one of each."
        )
    return paired


class ImageFormat(TypedDict):
    """Whether the steps read an image as what it is for, and why not."""

    ok: bool
    reason: str | None


def image_format(
    image: Section | DetectionImage,
    role: Literal["alignment", "detection"],
    multichannel: bool = False,
) -> ImageFormat:
    """Judge the format of an image for the steps that read it.

    An alignment image is one channel or an RGB picture, and a detection
    image one channel or, in a project of multichannel detection images, a
    TIFF of several, each counted on its own. Either may be a stack, which
    is max projected: an alignment image of one channel, a detection image
    channel by channel. The size of an image is not judged here.

    Args:
        image: The image as its header was read; its file is read again for
            what a TIFF tells of its axes and samples.
        role: Whether sections are aligned by it or cells detected in it.
        multichannel: Whether the project says its detection images have
            several channels.
    """
    from belljar.io.formats import is_tiff, tiff_layout

    source = Path(image.source)
    tiff = is_tiff(source)
    readable, whole_numbers, colour = True, (image.bit_depth or 8) <= 16, image.channels > 1
    if tiff:
        import tifffile

        with tifffile.TiffFile(source) as file:
            series = file.series[0]
            several = multichannel and role == "detection"
            readable = tiff_layout(series.axes, series.shape, several) is not None
            whole_numbers = whole_numbers and series.dtype.kind in "ui"
            colour = "S" in series.axes
    reason = None
    if not readable:
        reason = "Its pages are not one image or one stack"
    elif not whole_numbers:
        reason = "Images need 8 or 16-bit whole numbers"
    elif tiff and role == "detection" and colour:
        reason = "A detection TIFF keeps each channel as a plane, not as RGB"
    elif tiff and role == "detection" and image.channels > 1 and not multichannel:
        reason = "Tick Multichannel for images with several channels"
    elif role == "alignment" and image.channels > 1 and image.planes > 1:
        reason = "Stacks with several channels are not supported"
    elif tiff and role == "alignment" and image.channels > 1 and not colour:
        reason = "Alignment images need one channel"
    return {"ok": reason is None, "reason": reason}


def _refuse_formats(sections: Sequence[Section], *, alignment: bool, multichannel: bool) -> None:
    """Refuse the first image whose format the steps do not read.

    Raises:
        ProjectError: Naming the file and what is wrong with it.
    """
    for section in sections:
        judged: list[tuple[Section | DetectionImage, ImageFormat]] = []
        if alignment:
            judged.append((section, image_format(section, "alignment")))
        if section.detection is not None:
            verdict = image_format(section.detection, "detection", multichannel)
            judged.append((section.detection, verdict))
        for image, verdict in judged:
            if not verdict["ok"]:
                raise ProjectError(f"{Path(image.source).name}: {verdict['reason']}.")


def _read_detection(source: Path | None, multichannel: bool) -> DetectionImage | None:
    if source is None:
        return None
    read = _read_section(source, multichannel)
    return DetectionImage(**read.model_dump(include=set(DetectionImage.model_fields)))


def _read_section(source: Path, multichannel: bool = False) -> Section:
    """Describe an image from its header; no pixel is decoded.

    ``multichannel`` is passed on to :func:`belljar.io.formats.tiff_layout`.

    Raises:
        ProjectError: If the file cannot be read as an image, whatever the
            library that reads it raises, or cannot be a section.
    """
    from belljar.io.formats import is_tiff, section_stem

    try:
        size_bytes = source.stat().st_size
        header = (
            _tiff_header(source, multichannel) if is_tiff(source) else _pillow_header(source)
        )
        width, height, channels, bit_depth, planes = header
        return Section(
            stem=section_stem(source),
            source=str(source),
            width=width,
            height=height,
            channels=channels,
            bit_depth=bit_depth,
            planes=planes,
            size_bytes=size_bytes,
        )
    except ValidationError as error:
        problems = "; ".join(_messages(error))
        raise ProjectError(f"{source} cannot be a section: {problems}") from error
    except Exception as error:
        problem = str(error) or type(error).__name__
        raise ProjectError(f"{source} cannot be read as an image: {problem}") from error


_Header = tuple[int, int, int, "int | None", int]
"""Width, height, channels, bits per sample and planes per channel of a file."""


def _tiff_header(source: Path, multichannel: bool) -> _Header:
    import tifffile

    from belljar.io.formats import tiff_layout

    with tifffile.TiffFile(source) as file:
        page = file.pages[0]
        if not isinstance(page, tifffile.TiffPage):
            raise ValueError("the file holds no image")
        series = file.series[0]
        layout = (
            None
            if page.extrasamples
            else tiff_layout(series.axes, series.shape, multichannel)
        )
        channels, planes = layout or (page.samplesperpixel, len(file.pages))
        return (page.imagewidth, page.imagelength, channels, page.bitspersample, planes)


_PILLOW_FORMATS = ("PNG", "JPEG")

_PILLOW_GREY = frozenset({"1", "L", "I;16", "I;16L", "I;16B", "I;16N", "I", "F"})
"""The modes of an image of one channel. An image of any other mode is decoded into three colours,
a grey one with an alpha among them."""

_PILLOW_BITS = {
    "1": 1,
    "L": 8,
    "LA": 8,
    "La": 8,
    "P": 8,
    "PA": 8,
    "RGB": 8,
    "RGBA": 8,
    "RGBa": 8,
    "RGBX": 8,
    "CMYK": 8,
    "YCbCr": 8,
    "LAB": 8,
    "HSV": 8,
    "I;16": 16,
    "I;16L": 16,
    "I;16B": 16,
    "I;16N": 16,
    "I": 32,
    "F": 32,
}
"""Bits per sample of the modes Pillow gives an image."""


def _pillow_header(source: Path) -> _Header:
    from PIL import Image

    # Image.open refuses an image of more pixels than Image.MAX_IMAGE_PIXELS allows. That limit
    # guards the decoding of pixels and is one variable for the whole process; a section is
    # often larger. The reader of a format is called directly instead, which reads the header
    # and checks nothing against the limit.
    Image.preinit()
    with open(source, "rb") as file:
        prefix = file.read(16)
        for name in _PILLOW_FORMATS:
            reader, accepts = Image.OPEN[name]
            if accepts is not None and accepts(prefix) is True:
                file.seek(0)
                image = reader(file, str(source))
                return (
                    image.width,
                    image.height,
                    1 if image.mode in _PILLOW_GREY else 3,
                    _PILLOW_BITS.get(image.mode),
                    getattr(image, "n_frames", 1),
                )
    raise ValueError("the file is neither a PNG nor a JPEG image")


def migrate_pickle_alignment(pickle_path: Path) -> dict[str, SliceAlignment]:
    """Read the ``alignment.pkl`` of the desktop app as alignments of this version.

    Args:
        pickle_path: The file.

    Returns:
        The alignment of each section, by the name the file keeps it under:
        that of the image.

    Raises:
        belljar.io.restricted_pickle.ForbiddenPickle: If the file names
            anything but the class the desktop app kept a slice in and what
            numpy rebuilds arrays with. Nothing it names has been run.
        ValueError: If what it holds is not the alignments of sections.
        OSError: If the file cannot be read.
    """
    from belljar.io.restricted_pickle import load_restricted

    held = load_restricted(pickle_path, {("__main__", "AtlasSlice"): _DesktopSlice})
    if not isinstance(held, dict) or len(held) > _MAX_SECTIONS_PICKLED:
        raise ValueError(f"{pickle_path.name} does not hold the alignments of sections")
    alignments: dict[str, SliceAlignment] = {}
    for section_name, atlas_slice in held.items():
        stated = vars(atlas_slice) if isinstance(atlas_slice, _DesktopSlice) else None
        if not isinstance(section_name, str) or stated is None:
            raise ValueError(f"{pickle_path.name} does not hold the alignments of sections")
        try:
            alignments[section_name] = _PICKLED_ALIGNMENT.validate_python(
                {
                    "section_name": stated.get("section_name", section_name),
                    "ap_position": float(stated["ap_position"]),
                    "x_angle": float(stated["x_angle"]),
                    "y_angle": float(stated["y_angle"]),
                    "region": stated.get("region", "A"),
                    "hemisphere": stated.get("hemisphere", "W"),
                    "linked": stated.get("linked", True),
                    # The desktop app, which wrote the pickle, states its planes in the
                    # linear model.
                    "tilt_model": "linear",
                }
            )
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(
                f"{pickle_path.name} does not hold the alignment of {section_name}: "
                f"{type(error).__name__}: {error}"
            ) from error

    logger.info("Migrated %d alignments from legacy pickle format", len(alignments))
    return alignments
