"""A project: one folder that holds everything Belljar knows and makes of a set of sections.

The raw images stay where they are and the project records their paths.
What the steps produce goes into fixed folders of the project:

```
project.json     the state: name, settings, sections in order, status of each step
history.jsonl    one JSON line per change, appended and never rewritten
max/  sharpened_detection/  detections/  estimates/  annotations/  review/  counts/  logs/
tiles/           what the window shows of each section, in a folder named by its stem
max_detection/  tiles_detection/   the same two of the detection images, made when first needed
```

``project.json`` is replaced whole on every change: the new content is
written beside it as ``project.json.part``, flushed to the disk, and moved
into place, so a reader finds the state before the change or after it, and
so does a restart after a power cut. It holds one section per line. A
process that is killed while it writes can leave the part file behind, which
nothing reads.

The state is written first and its line of the history after it. The
history is a log for people and nothing reads it back: a process that is
killed can leave it without the last change or with a last line cut short,
and the state is the one to trust.

Both files are UTF-8 with ``\\n`` at the end of a line on every platform.

No file of the project is indexed. An output has a fixed name made from the
stem of its section, so it is found by its path, and what an image is (its
size, its channels) is read once, when the project is created. Opening a
project reads ``project.json`` and nothing else. `Project.check` alone
lists folders, each of them once.

This module imports none of the libraries that read images until a project
is created, so that the server can open a project without loading them.
"""

from __future__ import annotations

import json
import logging
import os
import re
import threading
import unicodedata
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any, Literal, TypedDict

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    TypeAdapter,
    ValidationError,
    field_validator,
    model_validator,
)

from belljar.config import AgeRange
from belljar.io.atomic import PART_SUFFIX, part_path, write_whole
from belljar.pipeline.params import CountOptions, DetectSettings, PolaritySetting, SharpenOptions
from belljar.pipeline.progress import NoProgress
from belljar.types import SliceAlignment

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from belljar.pipeline.progress import Progress

__all__ = [
    "FOLDERS",
    "applies",
    "HISTORY_FILE",
    "IMPORT_REPORT_FILE",
    "NAME_LIMIT",
    "OWN_FOLDERS",
    "PROJECT_FILE",
    "SCHEMA_VERSION",
    "SLICE_OF_SETTING",
    "STEPS",
    "AgeRange",
    "DetectionImage",
    "ImageFormat",
    "Mismatch",
    "OwnEntries",
    "Project",
    "ProjectError",
    "ProjectFile",
    "ProjectName",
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
"""The version of the layout of ``project.json`` that is written."""
PROJECT_FILE = "project.json"
"""Name of the file that holds the state of a project."""
HISTORY_FILE = "history.jsonl"
"""Name of the file that holds the history of a project."""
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
"""The folders a new project is made with."""
OWN_FOLDERS = (*FOLDERS, "max_detection", "tiles_detection")
"""Every folder of a project that the steps and the window write into."""
IMPORT_REPORT_FILE = "import-report.json"
"""The file in ``logs`` that says what an import brought in and what it did not."""
NAME_LIMIT = 100
"""The most characters the name of a project has."""

ProjectName = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, max_length=NAME_LIMIT)
]
"""A name given to a project: kept without the spaces around it, and never empty."""

StepName = Literal["max_projection", "sharpen", "estimate", "align", "detect", "count"]
"""The name of a step a project keeps a status of."""
StepStatus = Literal["pending", "done", "failed"]
"""How a step stands for a section; ``"pending"`` for a step that has not been run."""
SummaryValue = int | float | str | bool | None
"""What a value of the summary of a step may be."""


@dataclass(frozen=True)
class _Output:
    """Where a step leaves its output for a section.

    Attributes:
        folder: The folder of the project it is in.
        name: The name of the file, with ``{stem}`` for the stem of the
            section.
        per_section: Whether each section has a file of its own. A step
            without one writes a single file for all its sections.
    """

    folder: str
    name: str
    per_section: bool = True


_OUTPUTS: dict[str, _Output] = {
    "max_projection": _Output("max", "{stem}.tif"),
    "sharpen": _Output("sharpened_detection", "{stem}.tif"),
    "estimate": _Output("estimates", "estimates.json", per_section=False),
    "align": _Output("annotations", "Annotation_{stem}.tif"),
    "detect": _Output("detections", "{stem}.json"),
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
    """Tell whether a step is run for a section: the one rule the runs and the counts go by.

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


class _Named(_Model):
    name: ProjectName


class ProjectSettings(_Model):
    """What the user says of the sections of a project as a whole.

    Attributes:
        pixel_size_um: Width of a pixel of the alignment images in
            micrometres; None while it has not been given.
        detection_pixel_size_um: Width of a pixel of the detection images
            in micrometres. None when it has not been given: it is then
            that of the alignment images, scaled by how much wider the
            detection image of a section is.
        age: The age range of the animals; ``"adult"`` unless given.
        image_type: How the images show their tissue; ``"auto"``, the
            default, decides image by image.
        hemispheres: What of a brain an image shows, by the side of the
            image it is on: ``"whole"``, the default, for a whole section,
            ``"left"`` for the half that lies on the left of the image of a
            whole section, ``"right"`` for the half on its right. Which is
            the left of the animal depends on how the section was mounted,
            which the image does not tell. ``"both"`` and ``"one"``, which a
            project that does not tell the halves apart states, are read as
            ``"whole"`` and ``"left"``.
        detection_multichannel: Whether the detection images have several
            channels, each counted on its own; off unless given. A max
            projection then keeps the channels of a stack apart; without it
            a detection TIFF of several channels is refused.
        section_spacing_um: Distance between one section and the next, in
            micrometres, a whole number from 10 to 200; None, the default,
            while it has not been given. Positions that are predicted again
            from the accepted ones are then no nearer the front of the atlas
            than a tenth of it, in planes.
        sharpen: How the detection images are sharpened.
        detect: How cells are detected, and with which model.
        count: How cells are counted and told to be the same cell in two
            channels.
    """

    pixel_size_um: float | None = Field(default=None, gt=0)
    detection_pixel_size_um: float | None = Field(default=None, gt=0)
    age: AgeRange = "adult"
    image_type: PolaritySetting = "auto"
    hemispheres: Literal["whole", "left", "right"] = "whole"
    detection_multichannel: bool = False
    section_spacing_um: int | None = Field(default=None, ge=10, le=200)
    sharpen: SharpenOptions = Field(default_factory=SharpenOptions)
    detect: DetectSettings = Field(default_factory=DetectSettings)
    count: CountOptions = Field(default_factory=CountOptions)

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

    Its fields are those `Section` holds of the alignment image.

    Attributes:
        source: The absolute path of the image.
        width: Width of the image in pixels.
        height: Height of the image in pixels.
        channels: Channels of the image.
        bit_depth: Bits per sample; None when the format does not tell.
        planes: Planes of each channel.
        size_bytes: Size of the file.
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
            (`belljar.viewer.tiles`): those of the channel axis of a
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

    @field_validator("steps", mode="before")
    @classmethod
    def _steps_kept(cls, steps: object) -> object:
        """Leave out the state of a step this version keeps none of."""
        if isinstance(steps, dict):
            return {name: state for name, state in steps.items() if name in _OUTPUTS}
        return steps

    @property
    def has_stack(self) -> bool:
        """Whether an image of the section has planes for a max projection to flatten."""
        return self.planes > 1 or (self.detection is not None and self.detection.planes > 1)


class ProjectFile(_Model):
    """The content of ``project.json``.

    Attributes:
        schema_version: The version of this layout. Version 1 has no
            detection images; a project of it is read as it is and written
            as version 2.
        name: The name of the project, which is shown and nothing else: no
            path and no output is named by it, and no step reads it.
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


@dataclass(frozen=True)
class OwnEntries:
    """What of a project's folder is the project's own.

    Attributes:
        entries: The folder itself when it holds nothing but the project's
            own; otherwise its entries that are, ``project.json`` last, so
            that removing them in order leaves a project that opens until
            the end.
        kept: The folders that have a name of the project's and are not its
            own, since they hold other files.
    """

    entries: tuple[Path, ...]
    kept: tuple[Path, ...]


def _stem_key(stem: str) -> str:
    """Return what two stems share when their outputs would be one file on some filesystem.

    macOS and Windows keep one file for two names that differ in case, and
    macOS for two that spell an accented letter differently.
    """
    return unicodedata.normalize("NFC", unicodedata.normalize("NFC", stem).casefold())


def natural_key(name: str) -> tuple[tuple[str | int, ...], str]:
    """Return a sort key that orders names as a person reads them: ``s2`` before ``s10``.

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
    """Return the lock of a project folder: one in this process, however the folder is spelled.

    Whoever reads a project in order to change it holds the lock from the
    reading to the writing. The methods of `Project` that change the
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

    Every method that changes the state reads ``project.json`` again under
    `project_lock`, changes what it read, writes the file and appends
    to the history before it returns, so no object writes over what another
    one changed; when the writing fails, the object holds the state as it
    was. An object that only reads sees the state as of its own last reading
    or change. Another process that writes the folder is not kept out by the
    lock, and a change it makes between the reading and the writing is lost.

    Attributes:
        folder: The folder of the project.
        state: The content of ``project.json``, to be read. It is changed
            through the methods only, and a change replaces the object with
            one read anew.
    """

    def __init__(self, folder: Path, state: ProjectFile) -> None:
        self.folder = folder
        self.state = state
        self._by_stem = {section.stem: section for section in state.sections}
        self._lock = project_lock(folder)

    @classmethod
    def preview(
        cls,
        images: Path | Sequence[Path],
        detection_images: Path | Sequence[Path] | None = None,
        progress: Progress | None = None,
        multichannel: bool = False,
    ) -> list[Section]:
        """Return the sections `create` would make of the images given, and nothing made.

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
        made in ``folder`` until every image has been read. The folder is a
        project once ``project.json`` is written, which is done last: a
        creation that fails before leaves no project, and may leave empty
        folders. ``project.json`` and the history are made only where there
        is none: a file of either name that is there, or turns up while the
        images are read, is left as it is and the creation refused.

        Args:
            folder: Where the project goes; made if it is not there.
            images: A folder, whose supported images are taken, or the
                images themselves.
            detection_images: A folder or the images the cells are detected
                in, one for each of ``images``; None when the cells are
                detected in ``images`` themselves.
            name: Name of the project, as `ProjectName` takes it; the name
                of the folder when None.
            settings: Settings of the project; the defaults when None.
            progress: Told of each image before it is read, and asked
                before each whether to go on.

        Raises:
            ProjectError: If the folder holds a project or the history of
                one already, there is no image, one cannot be read, or two
                share a stem, the detection images are not as many as the
                others, or the name is empty or too long.
            StepCancelled: If the progress cancelled the creation.
        """
        if progress is None:
            progress = NoProgress()
        _refuse_project(folder)
        named = folder.absolute().name if name is None else _named(name)
        if settings is None:
            settings = ProjectSettings()
        multichannel = settings.detection_multichannel
        sections = cls.preview(images, detection_images, progress, multichannel)
        _refuse_formats(sections, alignment=True, multichannel=multichannel)
        progress.raise_if_cancelled()
        try:
            state = ProjectFile(
                name=named,
                created=_now(),
                settings=settings,
                sections=sections,
            )
        except ValidationError as error:
            raise ProjectError("; ".join(_messages(error))) from error
        project = cls(folder, state)
        with project._lock:
            _refuse_project(folder)
            try:
                for wanted in (folder, *(folder / kept for kept in FOLDERS)):
                    wanted.mkdir(parents=True, exist_ok=True)
            except (FileExistsError, NotADirectoryError) as error:
                raise ProjectError(f"{error.filename} is not a folder") from error
            write_whole(folder / PROJECT_FILE, _encoded(state), durable=True)
            project._record("created", name=state.name, sections=len(sections))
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
        return cls(folder, _load(folder))

    def output_path(self, step: StepName, stem: str) -> Path:
        """Tell where ``step`` leaves its output for the section ``stem``."""
        output = _output(step)
        return self.folder / output.folder / output.name.format(stem=stem)

    def detection_max_path(self, stem: str) -> Path:
        """Tell where the max projection of the detection image of the section ``stem`` is kept."""
        return self.folder / "max_detection" / f"{stem}.tif"

    def detection_tiles_folder(self, stem: str) -> Path:
        """Tell where the display tiles of the detection image of the section ``stem`` are kept."""
        return self.folder / "tiles_detection" / stem

    def tiles_folder(self, stem: str) -> Path:
        """Tell where the display tiles of the section ``stem`` are kept.

        A project made before it kept tiles has no ``tiles`` folder until
        the first tiles are built.
        """
        return self.folder / "tiles" / stem

    def is_done(self, step: StepName, stem: str) -> bool:
        """Tell whether a step need not be run again for a section.

        It need not when its status says done and its output is in place.

        Raises:
            ProjectError: If there is no such step or section.
        """
        state = self._section(stem).steps.get(step)
        if state is None or state.status != "done":
            return False
        return self.output_path(step, stem).is_file()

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
        new: StepState | None = None
        if status != "pending":
            try:
                new = StepState(status=status, summary=kept)
            except ValidationError as error:
                raise ProjectError("; ".join(_messages(error))) from error

        def apply(state: ProjectFile) -> dict[str, Any]:
            section = _section_of(state, stem)
            section.steps = {name: held for name, held in section.steps.items() if name != step}
            if new is not None:
                section.steps[step] = new
            return {"step": step, "section": stem, "status": status, "summary": kept}

        self._change("step", apply)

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
            ProjectError: As `mark` raises it; nothing is recorded then.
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

        def apply(state: ProjectFile) -> dict[str, Any]:
            for stem, section in [(stem, _section_of(state, stem)) for stem in states]:
                section.steps = {**section.steps, step: states[stem]}
            return {
                "step": step,
                "sections": {stem: new.status for stem, new in states.items()},
            }

        self._change("steps", apply)

    def set_order(self, stems: Sequence[str]) -> None:
        """Put the sections in the order given.

        Raises:
            ProjectError: If ``stems`` is not every section of the project,
                each once.
        """
        order = list(stems)
        given = set(order)

        def apply(state: ProjectFile) -> dict[str, Any] | None:
            by_stem = {section.stem: section for section in state.sections}
            problems: list[str] = []
            if len(given) != len(order):
                problems.append("a section is named more than once")
            unknown = sorted(given - by_stem.keys(), key=natural_key)
            if unknown:
                problems.append("not in the project: " + _listed(unknown))
            missing = [stem for stem in by_stem if stem not in given]
            if missing:
                problems.append("left out: " + _listed(missing))
            if problems:
                raise ProjectError("order: " + "; ".join(problems))
            if order == list(by_stem):
                return None
            state.sections = [by_stem[stem] for stem in order]
            return {"order": order}

        self._change("order", apply)

    def set_name(self, name: str) -> None:
        """Give the project another name; no file but ``project.json`` and the history changes.

        Raises:
            ProjectError: If the name is empty or longer than `NAME_LIMIT`
                characters, once the spaces around it are left out.
        """
        named = _named(name)

        def apply(state: ProjectFile) -> dict[str, Any] | None:
            if state.name == named:
                return None
            before, state.name = state.name, named
            return {"from": before, "to": named}

        self._change("name", apply)

    def set_settings(self, settings: ProjectSettings) -> None:
        """Replace the settings; the history takes the fields that changed.

        The detection images are read again when ``detection_multichannel``
        changes, as `with_multichannel` reads them.
        """
        after = settings.model_dump(mode="json")

        def apply(state: ProjectFile) -> dict[str, Any] | None:
            before = state.settings.model_dump(mode="json")
            changed = {
                field: {"from": before[field], "to": value}
                for field, value in after.items()
                if before[field] != value
            }
            if not changed:
                return None
            if "detection_multichannel" in changed:
                state.sections = _with_multichannel(
                    state.sections, settings.detection_multichannel
                )
            state.settings = settings
            return {"changed": changed}

        self._change("settings", apply)

    def with_multichannel(self, multichannel: bool) -> list[Section]:
        """Return the sections with their detection images read as the setting has them.

        A TIFF without axes is read as other channels and planes when the
        setting changes. What sharpening and the max projection made of such
        an image is not of it as it is read now, so both steps are forgotten
        for its section. An image that is not there any more stays as it
        was read.

        Raises:
            ProjectError: If a detection image cannot be read.
        """
        return _with_multichannel(self.state.sections, multichannel)

    def with_detection_images(
        self, detection_images: Path | Sequence[Path] | None, multichannel: bool | None = None
    ) -> list[Section]:
        """Return the sections as they would be with other detection images, or none.

        The images are paired with the sections as `create` pairs them,
        and read by ``multichannel``, or when it is None by the setting of
        the project.
        What sharpening and the max projection made of the images before is
        not theirs, so both steps are forgotten for every section.

        Raises:
            ProjectError: As `preview` raises it of detection images.
        """
        if multichannel is None:
            multichannel = self.state.settings.detection_multichannel
        return _with_detection_images(self.state.sections, detection_images, multichannel)

    def set_detection_images(self, detection_images: Path | Sequence[Path] | None) -> None:
        """Give the sections other detection images, or none, writing ``project.json`` once.

        The sections become those of `with_detection_images`. No file
        is removed.

        Raises:
            ProjectError: As `preview` raises it of detection images.
        """

        def apply(state: ProjectFile) -> dict[str, Any]:
            multichannel = state.settings.detection_multichannel
            sections = _with_detection_images(state.sections, detection_images, multichannel)
            _refuse_formats(sections, alignment=False, multichannel=multichannel)
            state.sections = sections
            return {
                "images": [
                    None if section.detection is None else section.detection.source
                    for section in sections
                ]
            }

        self._change("detection_images", apply)

    def detection_max(self, stem: str) -> Path | None:
        """Return the max projection of a section's detection image; None when none was made.

        The file alone does not tell: one made of an image the section had
        before stays where it was.
        """
        state = self._section(stem).steps.get("max_projection")
        path = self.detection_max_path(stem)
        return path if state is not None and state.status == "done" and path.is_file() else None

    def step_counts(self) -> dict[StepName, dict[StepStatus, int]]:
        """Count the sections each step is pending, done and failed for, by the status alone.

        Only the sections a step applies to are counted, as `applies` tells.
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
        any one section.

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
                there = present(path)
                if done and not there:
                    found.append(Mismatch("output_missing", section.stem, step, path))
                elif not done and there:
                    found.append(Mismatch("output_unrecorded", section.stem, step, path))
        return found

    def own_entries(self) -> OwnEntries:
        """Tell what of the folder is the project's own, and which of its folders are not.

        The project's own are ``project.json``, the history and each folder
        of `OWN_FOLDERS` in which every file, at any depth, is one the steps
        or the window write there for a section of the project. A folder of
        such a name that holds anything else, a link or an image a section
        was made of is the user's, and is kept whole. Nothing else in the
        folder is looked at, and no file is changed.
        """
        stems = frozenset(section.stem for section in self.state.sections)
        images = _image_folders(self.state.sections)
        files = (part_path(self.folder / PROJECT_FILE), self.folder / HISTORY_FILE)
        own: list[Path] = []
        kept: list[Path] = []
        for name in OWN_FOLDERS:
            path = self.folder / name
            if not os.path.lexists(path):
                continue
            mixed = any(_same_file(path, folder) for folder in images)
            (kept if mixed or not _holds_only(path, _WRITTEN_IN[name], stems) else own).append(path)
        own += [path for path in (*files, self.folder / PROJECT_FILE) if _is_file(path)]
        if len(own) == len(_names(str(self.folder))):
            own = [self.folder]
        return OwnEntries(tuple(own), tuple(kept))

    def sections_named(self, stems: Sequence[str] | None) -> list[Section]:
        """Return the sections of the stems given, in their order; every section for None.

        Raises:
            ProjectError: If the project has no section of a stem given.
        """
        if stems is None:
            return list(self.state.sections)
        return [self._section(stem) for stem in stems]

    def _section(self, stem: str) -> Section:
        section = self._by_stem.get(stem)
        if section is None:
            raise ProjectError(f"the project has no section {stem!r}")
        return section

    def _change(self, event: str, apply: Callable[[ProjectFile], dict[str, Any] | None]) -> None:
        """Change ``project.json``: read it, change what was read, write it, then hold it.

        Args:
            event: What the history calls the change.
            apply: Changes the state it is given and returns what the history
                says of the change; None when there is nothing to change,
                and nothing is written then.
        """
        with self._lock:
            state = _load(self.folder)
            details = apply(state)
            if details is not None:
                write_whole(self.folder / PROJECT_FILE, _encoded(state), durable=True)
            self.state = state
            self._by_stem = {section.stem: section for section in state.sections}
            if details is not None:
                self._record(event, **details)

    def record(self, event: str, **details: Any) -> None:
        """Add a line to the history of the project.

        Args:
            event: What happened, in a word.
            **details: What the line says of it, as JSON takes it.
        """
        with self._lock:
            self._record(event, **details)

    def _record(self, event: str, **details: Any) -> None:
        with open(self.folder / HISTORY_FILE, "a", encoding="utf-8", newline="\n") as history:
            history.write(_history_line(event, **details))


def _named(name: str) -> str:
    """Return a name as a project keeps it.

    Raises:
        ProjectError: If it is empty or too long.
    """
    try:
        return _Named(name=name).name
    except ValidationError:
        raise ProjectError(f"A project name has 1 to {NAME_LIMIT} characters") from None


def _image_folders(sections: Sequence[Section]) -> list[Path]:
    """Return every folder an image of the sections is in, at any depth above it."""
    folders: dict[Path, None] = {}
    for section in sections:
        sources = [section.source, *([section.detection.source] if section.detection else [])]
        for source in sources:
            folders.update(dict.fromkeys(Path(source).parents))
    return list(folders)


def _of_a_section(name: str, stems: frozenset[str], prefix: str = "", suffix: str = "") -> bool:
    """Tell whether a name is a prefix, the stem of a section and a suffix."""
    fits = len(name) > len(prefix) + len(suffix)
    return (
        fits
        and name.startswith(prefix)
        and name.endswith(suffix)
        and name[len(prefix) : len(name) - len(suffix)] in stems
    )


def _in_projections(parts: tuple[str, ...], stems: frozenset[str]) -> bool:
    """Tell a max projection or a sharpened image: ``<stem>.tif``."""
    return len(parts) == 1 and _of_a_section(parts[0], stems, suffix=".tif")


def _in_estimates(parts: tuple[str, ...], stems: frozenset[str]) -> bool:
    """Tell the position of a section, the table of them all, or their review."""
    return len(parts) == 1 and (
        parts[0] in ("estimates.json", "review.json")
        or _of_a_section(parts[0], stems, suffix=".json")
    )


_ANNOTATION_NAMES = (
    ("Annotation_", ".tif"),
    ("Report_", ".json"),
    ("Atlas_", ".png"),
    ("Label_", ".png"),
    ("Composite_", ".png"),
    ("Masks_", ".npz"),
)


def _in_annotations(parts: tuple[str, ...], stems: frozenset[str]) -> bool:
    """Tell the labels of a section, the report of its alignment, or a picture of it."""
    return len(parts) == 1 and any(
        _of_a_section(parts[0], stems, prefix, suffix) for prefix, suffix in _ANNOTATION_NAMES
    )


_CHANNEL_PICTURE = re.compile(r"(BBoxes_.+)_\d+(\.png)")


def _in_detections(parts: tuple[str, ...], stems: frozenset[str]) -> bool:
    """Tell the detections of a section, or a picture of them, whole or of one channel."""
    if len(parts) != 1:
        return False
    of_channel = _CHANNEL_PICTURE.fullmatch(parts[0])
    return (
        _of_a_section(parts[0], stems, suffix=".json")
        or _of_a_section(parts[0], stems, "BBoxes_", ".png")
        or (
            of_channel is not None
            and _of_a_section("".join(of_channel.groups()), stems, "BBoxes_", ".png")
        )
    )


def _in_counts(parts: tuple[str, ...], stems: frozenset[str]) -> bool:
    """Tell one of the two tables of the count."""
    return parts in (("count_results.csv",), ("colocalization.csv",))


def _in_review(parts: tuple[str, ...], stems: frozenset[str]) -> bool:
    """Tell the verdicts on the alignments, or the label edits or the mask of a section."""
    return parts == ("alignment.json",) or (
        len(parts) == 2
        and parts[0] in ("labels", "masks")
        and _of_a_section(parts[1], stems, suffix=".json")
    )


def _in_logs(parts: tuple[str, ...], stems: frozenset[str]) -> bool:
    """Tell the report of an import."""
    return parts == (IMPORT_REPORT_FILE,)


_TILE = re.compile(r"\d+_\d+\.png")


def _in_tiles(parts: tuple[str, ...], stems: frozenset[str]) -> bool:
    """Tell the meta or a tile of a section, in its folder or in one being built or replaced."""
    if len(parts) < 2:
        return False
    section = parts[0]
    for suffix in (".building", ".replaced"):
        if section.startswith(".") and section.endswith(suffix):
            section = section[1 : -len(suffix)]
    return section in stems and (
        parts[1:] == ("meta.json",)
        or (
            len(parts) == 4
            and parts[1].isdecimal()
            and parts[2].isdecimal()
            and _TILE.fullmatch(parts[3]) is not None
        )
    )


_WRITTEN_IN: dict[str, Callable[[tuple[str, ...], frozenset[str]], bool]] = {
    "max": _in_projections,
    "max_detection": _in_projections,
    "sharpened_detection": _in_projections,
    "detections": _in_detections,
    "estimates": _in_estimates,
    "annotations": _in_annotations,
    "review": _in_review,
    "counts": _in_counts,
    "logs": _in_logs,
    "tiles": _in_tiles,
    "tiles_detection": _in_tiles,
}
"""For each folder of `OWN_FOLDERS`, what tells a file the project writes there, by its path in
the folder and the stems of the sections."""


def _holds_only(
    folder: Path,
    written: Callable[[tuple[str, ...], frozenset[str]], bool],
    stems: frozenset[str],
) -> bool:
    """Tell whether a folder holds nothing but files the project writes there, at any depth.

    A file still being written counts as the file it becomes. A link, the
    folder itself being one, is never the project's.
    """
    if not _is_folder(folder):
        return False
    for at, folders, files in os.walk(folder):
        inside = Path(at).relative_to(folder).parts
        if any(os.path.islink(os.path.join(at, name)) for name in (*folders, *files)):
            return False
        for name in files:
            if not written((*inside, name.removesuffix(PART_SUFFIX)), stems):
                return False
    return True


def _same_file(one: Path, other: Path) -> bool:
    try:
        return os.path.samefile(one, other)
    except OSError:
        return False


def _is_folder(path: Path) -> bool:
    return path.is_dir() and not path.is_symlink()


def _is_file(path: Path) -> bool:
    return path.is_file() and not path.is_symlink()


def _history_line(event: str, **details: Any) -> str:
    return json.dumps({"time": _now(), "event": event, **details}, allow_nan=False) + "\n"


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


def _encoded(state: ProjectFile) -> bytes:
    """Return the state as ``project.json`` holds it: its head, then one section a line."""
    head = state.model_dump_json(exclude={"sections"})
    sections = ",\n".join(section.model_dump_json() for section in state.sections)
    return f'{head[:-1]},"sections":[\n{sections}\n]}}\n'.encode()


def _section_of(state: ProjectFile, stem: str) -> Section:
    for section in state.sections:
        if section.stem == stem:
            return section
    raise ProjectError(f"the project has no section {stem!r}")


def _with_multichannel(sections: Sequence[Section], multichannel: bool) -> list[Section]:
    """Return the sections with their detection images read as the setting has them."""
    read_anew: list[Section] = []
    for section in sections:
        source = None if section.detection is None else Path(section.detection.source)
        read = _read_detection(source, multichannel) if source and source.is_file() else None
        if read is not None and read != section.detection:
            steps = {
                step: state
                for step, state in section.steps.items()
                if step not in ("max_projection", "sharpen")
            }
            section = section.model_copy(update={"detection": read, "steps": steps})
        read_anew.append(section)
    return read_anew


def _with_detection_images(
    sections: Sequence[Section],
    detection_images: Path | Sequence[Path] | None,
    multichannel: bool,
) -> list[Section]:
    """Return the sections with other detection images, or none, read by the setting given."""
    paired = _paired(len(sections), detection_images)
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
        for section, detection in zip(sections, paired, strict=True)
    ]


def _load(folder: Path) -> ProjectFile:
    """Read the ``project.json`` of a folder."""
    path = folder / PROJECT_FILE
    try:
        content = path.read_bytes()
    except (FileNotFoundError, NotADirectoryError):
        raise ProjectError(f"{folder} holds no project: there is no {PROJECT_FILE}") from None
    except OSError as error:
        raise ProjectError(f"{path} cannot be read: {error}") from error
    try:
        return ProjectFile.model_validate_json(content)
    except ValidationError as error:
        raise _unreadable(path, content, error) from error


def _output(step: str) -> _Output:
    output = _OUTPUTS.get(step)
    if output is None:
        raise ProjectError(f"a project has no step {step!r}; its steps are {', '.join(STEPS)}")
    return output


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
    """Return the images of a new project, as absolute paths in natural order of their names."""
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
    """Return the detection image of each of ``count`` sections, in natural order of their names.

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
    """Whether the steps read an image as what it is for, and why not.

    Attributes:
        ok: Whether the steps read the image.
        reason: What is wrong with the image; None for one that is read.
    """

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
        from belljar.io.tiff_files import tiff_header

        header = tiff_header(source)
        several = multichannel and role == "detection"
        readable = tiff_layout(header.axes, header.shape, several) is not None
        whole_numbers = whole_numbers and header.dtype.kind in "ui"
        colour = "S" in header.axes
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

    ``multichannel`` is passed on to `belljar.io.formats.tiff_layout`.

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
    from belljar.io.formats import tiff_layout
    from belljar.io.tiff_files import tiff_header

    header = tiff_header(source)
    layout = (
        None if header.extra_samples else tiff_layout(header.axes, header.shape, multichannel)
    )
    channels, planes = layout or (header.samples_per_pixel, header.pages)
    return (header.width, header.height, channels, header.bits_per_sample, planes)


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
