"""A step run inside a project: which sections it has yet to do, and what became of each.

A step asked for by the folder of a project reads every section from the
fixed paths of the project, writes its output at the fixed path of the step,
and marks the section in ``project.json``. No folder is listed: a file is
found by its path or it is not there. What each step reads, and what decides
its output, is declared in `belljar.pipeline.steps`.

A section is passed over when the project says the step is done for it, the
output is in its place, and the digest kept with that state is the one the
run would give it now. The digest is taken over the version of the step, the
parameters and settings that decide its output, the weight files of the
models it uses, and each file the section is read from, by its path, size
and time of change. A step that is run again rewrites its output, so the
steps that read it find another file and have the section to do again; a
better image that has appeared since does the same.

A step of the whole project has one digest over the files of every section,
and when it differs for any of them all are done again; its state says
``"unit": "project"``.

This module imports none of the libraries the steps compute with, so that a
run with nothing left to do is answered without them.
"""

from __future__ import annotations

import hashlib
import json
import logging
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

from belljar.io.project import STEPS, Project, ProjectError, applies
from belljar.io.verified_files import file_identity
from belljar.pipeline.not_ready import not_ready
from belljar.pipeline.progress import (
    FAILED,
    FLAGGED,
    INPUT_MISSING,
    NOT_PROJECTED,
    StepCancelled,
    StepError,
    stages_told_to,
)
from belljar.pipeline.steps import StepSpec, step_spec
from belljar.types import StepResult

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence
    from pathlib import Path

    from belljar.config import BelljarConfig
    from belljar.io.project import Section, StepName
    from belljar.pipeline.base import PipelineStep
    from belljar.pipeline.params import StepParams
    from belljar.pipeline.progress import Progress

__all__ = [
    "Planned",
    "ProjectRun",
    "due",
    "imported_summary",
    "redo_after",
    "run_in_project",
]

logger = logging.getLogger(__name__)

Outcome = Literal["done", "skipped", "failed", "cancelled"]

_DIGEST_LENGTH = 16


@dataclass(frozen=True)
class Planned:
    """A section a run is to do.

    Attributes:
        stem: The section.
        inputs: The files the step reads for it, by what each is.
        output: Where the step leaves its output for it.
        digest: What the state of the section will say it was made of.
    """

    stem: str
    inputs: dict[str, Path]
    output: Path
    digest: str


@dataclass
class ProjectRun:
    """One run of a step in a project: its plan, and the outcome of every section asked for.

    Attributes:
        project: The project.
        step: The name of the step.
        planned: The sections to do, in the order asked for.
        outcomes: What became of each section so far, by its stem: the
            outcome, a reason code and a sentence fit to show, the last two
            None unless the section failed or was passed over for a reason.
    """

    project: Project
    step: str
    planned: list[Planned] = field(default_factory=list)
    outcomes: dict[str, tuple[Outcome, str | None, str | None]] = field(default_factory=dict)
    _asked: list[str] = field(default_factory=list)
    _warnings: list[str] = field(default_factory=list)

    @property
    def remaining(self) -> list[str]:
        """The sections the run has to do."""
        return [planned.stem for planned in self.planned]

    def each(
        self, progress: Progress, doing: str, work: Callable[[Planned], dict[str, Any]]
    ) -> None:
        """Do the planned sections one at a time, marking each in the project as it ends.

        A section whose work raises is marked failed and the next one is
        done. Before each section, and at each stage its work tells of, the
        run is asked whether it was cancelled. A stage is reported for its
        section, with the count of the sections done unchanged.

        Args:
            progress: Told the section about to be done.
            doing: What is done to a section, for the message.
            work: Does one section and returns a few numbers of it.

        Raises:
            StepCancelled: If the run was cancelled; the sections done keep
                their state, and the one under way or next keeps the state
                and the output it had.
        """
        total = len(self.planned)
        for index, planned in enumerate(self.planned):
            progress.raise_if_cancelled()
            progress.report(index, total, f"{doing} {planned.stem}", section=planned.stem)
            started = time.monotonic()
            planned.output.parent.mkdir(parents=True, exist_ok=True)

            def at_stage(name: str | None, index: int = index, stem: str = planned.stem) -> None:
                progress.raise_if_cancelled()
                if name is not None:
                    progress.report(index, total, name, section=stem)

            try:
                with stages_told_to(at_stage):
                    summary = work(planned)
            except Exception as error:
                logger.exception("The step %s failed for %s", self.step, planned.stem)
                self.failed(planned, error)
                continue
            seconds = round(time.monotonic() - started, 3)
            self._mark(planned, "done", {**summary, "seconds": seconds})
            self.outcomes[planned.stem] = ("done", None, None)
        progress.report(total, total, "Done")

    def failed(self, planned: Planned, error: BaseException) -> None:
        """Mark a section failed for what its work raised."""
        reason, sentence = _reason_of(error)
        self._mark(planned, "failed", {"reason": reason, "error": sentence})
        self.outcomes[planned.stem] = ("failed", reason, sentence)
        self._warnings.append(f"{planned.stem}: {error}")

    def finish_together(
        self,
        summaries: dict[str, dict[str, Any]],
        failures: dict[str, str] | None = None,
    ) -> None:
        """Mark the planned sections of a step that did them together, in one change.

        Args:
            summaries: A few numbers of each section that was done.
            failures: Why each of the others failed, in a sentence. A
                planned section in neither is marked failed without one.
        """
        marks: dict[str, tuple[Literal["done", "failed"], dict[str, Any]]] = {}
        for planned in self.planned:
            kept = {"digest": planned.digest, "unit": "project"}
            if planned.stem in summaries:
                marks[planned.stem] = ("done", {**summaries[planned.stem], **kept})
                self.outcomes[planned.stem] = ("done", None, None)
            else:
                sentence = (failures or {}).get(planned.stem, "The step failed for this section.")
                marks[planned.stem] = ("failed", {"reason": FAILED, "error": sentence, **kept})
                self.outcomes[planned.stem] = ("failed", FAILED, sentence)
        self.project.mark_many(_kept_step(self.step), marks)

    def cannot_run(self, error: StepError) -> StepResult:
        """Return the result of a run that could do no section, for a reason that holds for all.

        Nothing is marked: the sections stand as they stood.
        """
        for planned in self.planned:
            self.outcomes[planned.stem] = ("failed", error.reason, str(error))
        return self.result(success=False, errors=[str(error)], reason=error.reason)

    def result(
        self,
        *,
        success: bool | None = None,
        output_path: Path | None = None,
        metrics: dict[str, Any] | None = None,
        errors: list[str] | None = None,
        warnings: list[str] | None = None,
        reason: str | None = None,
    ) -> StepResult:
        """Return the result of the run, with the outcome of every section asked for.

        A run succeeds unless it is said to have failed or every section it
        had to do failed.
        """
        outcomes = [outcome for outcome, _, _ in self.outcomes.values()]
        if success is None:
            success = "done" in outcomes or "failed" not in outcomes
        counted: dict[str, Any] = {
            f"sections_{outcome}": outcomes.count(outcome)
            for outcome in ("done", "skipped", "failed")
        }
        left_out = [stem for stem, told in self.outcomes.items() if told[1] == FLAGGED]
        if left_out:
            counted["sections_flagged"] = len(left_out)
            self._warnings.append(
                f"{len(left_out)} flagged {'section is' if len(left_out) == 1 else 'sections are'} "
                f"left out: {', '.join(left_out)}"
            )
        return StepResult(
            success=success,
            output_path=None if output_path is None else str(output_path),
            metrics={**counted, **(metrics or {})},
            errors=errors or [],
            warnings=[*self._warnings, *(warnings or [])],
            sections=self.sections(),
            reason=reason,
        )

    def sections(self, rest: Outcome = "cancelled") -> list[dict[str, Any]]:
        """Return the outcome of every section asked for, in order; ``rest`` for one with none."""
        listed = []
        for stem in self._asked:
            outcome, reason, error = self.outcomes.get(stem, (rest, None, None))
            listed.append({"section": stem, "outcome": outcome, "reason": reason, "error": error})
        return listed

    def _mark(self, planned: Planned, status: Literal["done", "failed"], summary: Any) -> None:
        kept = {**summary, "digest": planned.digest}
        self.project.mark(_kept_step(self.step), planned.stem, status, kept)


def run_in_project(
    step_name: str,
    config: BelljarConfig,
    params: StepParams,
    progress: Progress,
    make_step: Callable[[BelljarConfig], PipelineStep[Any]],
) -> StepResult:
    """Run a step for the sections of a project that it has yet to be run for.

    The atlas of the run is that of the age range the project states. When
    no section is left to do, the result is given without making the step.

    Args:
        step_name: The step.
        config: The settings in force.
        params: What the step is asked for.
        progress: Takes the reports of the run and tells when it was cancelled.
        make_step: Makes the step for the settings of the run.

    Raises:
        ProjectError: If the folder holds no project that can be read, the
            project has no section of a stem given, its age range does not
            go with the settings, or the step needs detection images and
            the project has none.
        StepCancelled: If the run was cancelled. Its ``sections`` tell what
            became of every section asked for.
    """
    spec = step_spec(step_name)
    project = Project.open(params.project)
    if spec.for_detection_images and not any(
        section.detection is not None for section in project.state.sections
    ):
        raise ProjectError("the project has no detection images, so this step does not apply")
    try:
        config = config.with_age_range(project.state.settings.age)
    except ValueError as error:
        raise ProjectError(f"the age range of the project cannot be used: {error}") from error
    run = plan(step_name, project, config, params)
    if spec.whole_project:
        stacks = [told[2] for told in run.outcomes.values() if told[1] == NOT_PROJECTED]
        if stacks and stacks[0] is not None:
            return run.cannot_run(StepError(stacks[0], NOT_PROJECTED))
    if spec.inputs is not None and not run.planned:
        return run.result()
    try:
        return make_step(config).run(progress, params, run)
    except StepError as error:
        return run.cannot_run(error)
    except StepCancelled as cancelled:
        cancelled.sections = run.sections()
        raise


def settings_text(
    spec: StepSpec, project: Project, config: BelljarConfig, params: StepParams
) -> str:
    """Return what a digest takes of a step: its name, its version and what decides its output."""
    return json.dumps(
        {
            "step": spec.name,
            "version": spec.version,
            "settings": spec.settings(config, project, params),
        },
        sort_keys=True,
        default=str,
    )


def plan(
    step_name: str, project: Project, config: BelljarConfig, params: StepParams
) -> ProjectRun:
    """Tell which sections a run has to do, looking each file up by its path.

    A step that is not run section by section has an empty plan.

    Raises:
        ProjectError: If the project has no section of a stem given.
    """
    spec = step_spec(step_name)
    sections = project.sections_named(params.sections)
    stems = [section.stem for section in sections]
    if spec.inputs is None:
        return ProjectRun(project, step_name)
    step = _kept_step(step_name)
    run = ProjectRun(project, step, _asked=stems)
    settings = settings_text(spec, project, config, params)

    # A section that is left out is out of the digest too, so that the table is written
    # again when it is taken in.
    left_out = spec.left_out(project)
    kept = set() if params.force else _imported_and_current(spec, project, sections)
    # A step of the whole project writes one file of all its sections, so what was brought in
    # stands only while every section it would write is one brought in.
    if spec.whole_project and any(stem not in kept and stem not in left_out for stem in stems):
        kept = set()
    read: dict[str, tuple[Section, dict[str, Path], list[Any]]] = {}
    for section in sections:
        stem = section.stem
        if stem in kept:
            run.outcomes[stem] = ("skipped", None, None)
            continue
        if stem in left_out:
            run.outcomes[stem] = ("skipped", FLAGGED, left_out[stem])
            continue
        try:
            if not applies(step_name, section):
                raise StepError(spec.not_for[1], spec.not_for[0], skip=True)
            inputs = spec.inputs(project, section, params)
            identities: list[Any] = [_identity(what, path) for what, path in inputs.items()]
            identities += [file_identity(path) for path in spec.also_reads(project, stem)]
            read[stem] = (section, inputs, identities)
        except StepError as missing:
            outcome: Outcome = "skipped" if missing.skip else "failed"
            run.outcomes[stem] = (outcome, missing.reason, str(missing))

    shared = _digest(settings, [[stem, identities] for stem, (_, _, identities) in read.items()])
    current: list[str] = []
    for stem, (section, inputs, identities) in read.items():
        digest = shared if spec.whole_project else _digest(settings, identities)
        output = spec.output(project, section, inputs) or project.output_path(step, stem)
        planned = Planned(stem, inputs, output, digest)
        run.planned.append(planned)
        state = section.steps.get(step)
        if (
            not params.force
            and state is not None
            and state.status == "done"
            and state.summary.get("digest") == digest
            and output.is_file()
        ):
            current.append(stem)
    if spec.whole_project and len(current) < len(run.planned):
        current = []
    for stem in current:
        run.outcomes[stem] = ("skipped", None, None)
    run.planned = [planned for planned in run.planned if planned.stem not in run.outcomes]
    return run


def _done(project: Project, step: StepName) -> list[str]:
    """Return the sections a step applies to and is marked done for, in the order of the project."""
    return [
        section.stem
        for section in project.state.sections
        if applies(step, section)
        and (state := section.steps.get(step)) is not None
        and state.status == "done"
    ]


def due(project: Project, config: BelljarConfig) -> dict[str, list[str]]:
    """Return the sections each step is marked done for and has to do again, by step.

    A step has a section to do again when a run of it without any option
    would not pass the section over, or when a step it reads the output of
    has the section to do again; a step of the whole project then has every
    section to do again. A step with no such section is left out.
    """
    try:
        config = config.with_age_range(project.state.settings.age)
    except ValueError:
        # A run would be refused for it, so there is no plan to compare with.
        return {}
    found: dict[str, list[str]] = {}
    for step in STEPS:
        spec = step_spec(step)
        again = set(plan(step, project, config, spec.params(project=project.folder)).remaining)
        for earlier in spec.reads:
            # A max projection run again leaves an image it would write the same as it is.
            if earlier != "max_projection":
                again.update(found.get(earlier, ()))
        done = _done(project, step)
        stems = [stem for stem in done if stem in again]
        if stems:
            found[step] = done if spec.whole_project else stems
    return found


def redo_after(project: Project, edited: Project, config: BelljarConfig) -> list[str]:
    """Return the steps that stand for a section of ``project`` and would not once it is ``edited``.

    Args:
        project: The project as it is.
        edited: The same project with other settings or sections, which
            need not be written.
        config: The settings in force.

    Returns:
        The steps, in the order they run, that have a section to do again
        because of the change; a step that no longer applies to a section is
        not one.
    """
    before, after = due(project, config), due(edited, config)
    by_stem = {section.stem: section for section in edited.state.sections}
    redo: list[str] = []
    for step in STEPS:
        stood = set(_done(project, step)) - set(before.get(step, ()))
        stands = set(_done(edited, step)) - set(after.get(step, ()))
        if any(applies(step, by_stem[stem]) for stem in stood - stands):
            redo.append(step)
    return redo


def imported_summary(step_name: str, project: Project, section: Section) -> dict[str, Any]:
    """Return what the state of a step says of an output that was brought in, not made by a run.

    No run made the output, so it has no digest of settings and weights to
    compare. It stands for the output of the step until the raw image of
    the section changes, or a file of the project the step reads from an
    earlier step does: the position an alignment was made at, the cells and
    the labels a count was made of.
    """
    return {"imported": True, "digest": _imported_digest(step_spec(step_name), project, section)}


def _imported_digest(spec: StepSpec, project: Project, section: Section) -> str:
    files = spec.imported_inputs(project, section)
    identities = [[what, file_identity(path)] for what, path in files.items()]
    return _digest(f"imported {spec.name}", identities)


def _imported_and_current(
    spec: StepSpec, project: Project, sections: Sequence[Section]
) -> set[str]:
    """Return the sections whose output of a step was brought in and still stands."""
    step = _kept_step(spec.name)
    current: set[str] = set()
    for section in sections:
        state = section.steps.get(step)
        if (
            state is not None
            and state.status == "done"
            and state.summary.get("imported") is True
            and state.summary.get("digest") == _imported_digest(spec, project, section)
            and project.output_path(step, section.stem).is_file()
        ):
            current.add(section.stem)
    return current


_MISSING = {
    "image": "The image of the section is not there.",
    "detection": "The detection image of the section is not there.",
    "estimate": "The section has no estimated position yet.",
    "detections": "The section has no detections yet.",
    "annotation": "The section is not aligned yet.",
}


def _identity(what: str, path: Path) -> list[Any]:
    """Return a file as a digest takes it: its path, its size and its time of change.

    Raises:
        StepError: If the file is not there.
    """
    try:
        stat = path.stat()
    except OSError:
        raise StepError(_MISSING[what], INPUT_MISSING) from None
    return [what, str(path), stat.st_size, stat.st_mtime_ns]


def _digest(settings: str, identities: Sequence[Any]) -> str:
    content = settings + json.dumps(identities, sort_keys=True)
    return hashlib.sha256(content.encode()).hexdigest()[:_DIGEST_LENGTH]


def detection_pixel_size(
    project: Project, section: Section, alignment_pixel_size_um: float | None = None
) -> float | None:
    """Return the width in micrometres of a pixel of the image a section's cells are detected in.

    Areas are counted in pixels of that image. For a section with a
    detection image it is the size the project states for the detection
    images, or without one that of the alignment images times the widths of
    the two, the one section being as wide in either. A section without a
    detection image has its cells detected in the alignment image.

    Args:
        project: The project.
        section: The section.
        alignment_pixel_size_um: The size of a pixel of the alignment
            images; what the project states when None.

    Returns:
        The size, or None when the project does not state what it takes.
    """
    settings = project.state.settings
    of_alignment = alignment_pixel_size_um or settings.pixel_size_um
    if section.detection is None:
        return of_alignment
    if settings.detection_pixel_size_um is not None:
        return settings.detection_pixel_size_um
    if of_alignment is None:
        return None
    return of_alignment * section.width / section.detection.width


def _reason_of(error: BaseException) -> tuple[str, str]:
    """Return a reason code and a sentence fit to show for what the work of a section raised."""
    if isinstance(error, StepError):
        return error.reason, str(error)
    described = not_ready(error)
    if described is not None:
        return str(described.data["reason"]), described.message
    if isinstance(error, FileNotFoundError):
        return INPUT_MISSING, "A file of the section is not there."
    # Named, not imported: the classes live beside the libraries the steps compute with.
    return _CAUSES.get(type(error).__name__, (FAILED, "The step failed for this section."))


_UNREADABLE = ("image_unreadable", "The image could not be read.")
_CAUSES = {
    "SectionNotFoundError": ("section_not_found", "No section was found in the image."),
    "ImageDecodeError": _UNREADABLE,
    "TiffFileError": _UNREADABLE,
    "UnidentifiedImageError": _UNREADABLE,
    "MemoryError": ("out_of_memory", "The image is too large for the memory of this machine."),
}
"""A reason code and a sentence for what is known to stop the work of one section. What else
stops it is told as a failure and no more: the words of an exception are for the log."""


def _kept_step(step: str) -> StepName:
    for name in STEPS:
        if name == step:
            return name
    raise ProjectError(f"the project keeps no state of the step {step}")
