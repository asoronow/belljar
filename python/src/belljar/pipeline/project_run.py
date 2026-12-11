"""A step run inside a project: which sections it has yet to do, and what became of each.

A step asked for by the folder of a project reads every section from the
fixed paths of the project, writes its output at the fixed path of the step,
and marks the section in ``project.json``. No folder is listed: a file is
found by its path or it is not there.

The steps depend on one another through the files they read::

    max_projection  the image as it was read, where it has more planes than one
    sharpen         the detection image: its max projection when it is a stack
    estimate        the alignment image: its max projection when it is a stack
    align           the same image, and the estimate of the section
    detect          the sharpened detection image, else the image sharpen reads
    count           the detections and the annotation of every section that the
                review of the alignment has not flagged
    collate         the table of the counts

A stack is read by no step but ``max_projection``: a step that reads an image
is refused for a section whose image is a stack with no max projection, and
``estimate`` for the project while it has such a section. No step waits on
``sharpen``. Sharpening, detection and counting are for the sections that have a detection
image, and are refused in a project that has none.

A section is passed over when the project says the step is done for it, the
output is in its place, and the digest kept with that state is the one the
run would give it now. The digest is taken over the version of the step, the
parameters and settings that decide its output, the weight files of the
models it uses, and each file the section is read from, by its path, size
and time of change. A step that is run again rewrites its output, so the
steps that read it find another file and have the section to do again; a
better image that has appeared since does the same.

``estimate`` and ``count`` work on the project as a whole: the one smooths
its positions across the sections and the other writes one table. Their
digest is over the files of every section, and when it differs for any of
them all are done again; their state says ``"unit": "project"``.

This module imports none of the libraries the steps compute with, so that a
run with nothing left to do is answered without them.
"""

from __future__ import annotations

import hashlib
import json
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from belljar.io.atomic import written_whole
from belljar.io.label_edits import label_edits_path
from belljar.io.project import STEPS, Project, ProjectError, applies
from belljar.io.review import read_alignment_review
from belljar.pipeline.not_ready import not_ready
from belljar.pipeline.params import (
    AlignProjectParams,
    CountProjectParams,
    DetectProjectParams,
    EstimateProjectParams,
    ProjectStepParams,
    SharpenProjectParams,
)
from belljar.pipeline.progress import StepCancelled, stages_told_to
from belljar.pipeline.steps import project_params_model
from belljar.types import StepResult
from belljar.viewer.tile_status import best_image

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from belljar.config import BelljarConfig
    from belljar.io.project import Section, StepName
    from belljar.pipeline.base import PipelineStep
    from belljar.pipeline.progress import Progress

__all__ = [
    "DEPENDS_ON",
    "STEP_ORDER",
    "STEP_VERSIONS",
    "Planned",
    "ProjectRun",
    "due",
    "imported_summary",
    "redo_after",
    "run_in_project",
]

logger = logging.getLogger(__name__)

STEP_ORDER = ("max_projection", "sharpen", "estimate", "align", "detect", "count", "collate")
"""The steps in the order they run."""

DEPENDS_ON: dict[str, tuple[str, ...]] = {
    "max_projection": (),
    "sharpen": ("max_projection",),
    "estimate": ("max_projection",),
    "align": ("max_projection", "estimate"),
    "detect": ("max_projection", "sharpen"),
    "count": ("align", "detect"),
    "collate": ("count",),
}
"""The steps whose output each step reads; a section they do again is one it has to do again."""

STEP_VERSIONS: dict[str, int] = dict.fromkeys(STEP_ORDER, 1)
"""Raised for a step when what it writes changes, so that every section is done again."""

PROJECT_UNIT = frozenset({"estimate", "count"})
"""The steps that work on the sections of a project together."""

Outcome = Literal["done", "skipped", "failed", "cancelled"]

INPUT_MISSING = "input_missing"
FLAGGED = "flagged"
NOT_A_STACK = "not_a_stack"
NO_DETECTION_IMAGE = "no_detection_image"
NOT_PROJECTED = "not_projected"
FAILED = "failed"

_DIGEST_LENGTH = 16


class _NoInput(Exception):
    """A section lacks a file the step reads; the message is a sentence fit to show."""

    def __init__(self, message: str, reason: str = INPUT_MISSING, *, failure: bool = True) -> None:
        super().__init__(message)
        self.reason = reason
        self.failure = failure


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
        self.project.mark_many(_step_name(self.step), marks)

    def cannot_run(
        self,
        error: BaseException | None,
        said: str,
        reason: str = FAILED,
        shown: str | None = None,
    ) -> StepResult:
        """The result of a run that could do no section, for a reason that holds for all of them.

        Nothing is marked: the sections stand as they stood.

        Args:
            error: What stood in the way, when an exception tells it.
            said: The error in the words of the command line.
            reason: The reason code, unless the error tells of an atlas or a
                model that is not ready, which has its own.
            shown: The sentence fit to show, when it is another than ``said``
                and the error tells none.
        """
        described = None if error is None else not_ready(error)
        if described is not None:
            reason = str(described.data["reason"])
        shown = (shown or said) if described is None else described.message
        for planned in self.planned:
            self.outcomes[planned.stem] = ("failed", reason, shown)
        return self.result(success=False, errors=[said], reason=reason, shown=shown)

    def result(
        self,
        *,
        success: bool | None = None,
        output_path: Path | None = None,
        metrics: dict[str, Any] | None = None,
        errors: list[str] | None = None,
        warnings: list[str] | None = None,
        reason: str | None = None,
        shown: str | None = None,
    ) -> StepResult:
        """The result of the run, with the outcome of every section asked for.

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
            shown=shown,
        )

    def sections(self, rest: Outcome = "cancelled") -> list[dict[str, Any]]:
        """The outcome of every section asked for, in that order; ``rest`` for one with none."""
        listed = []
        for stem in self._asked:
            outcome, reason, error = self.outcomes.get(stem, (rest, None, None))
            listed.append({"section": stem, "outcome": outcome, "reason": reason, "error": error})
        return listed

    def _mark(self, planned: Planned, status: Literal["done", "failed"], summary: Any) -> None:
        kept = {**summary, "digest": planned.digest}
        self.project.mark(_step_name(self.step), planned.stem, status, kept)


def run_in_project(
    step_name: str,
    config: BelljarConfig,
    params: ProjectStepParams,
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
    project = Project.open(params.project)
    needed = "count" if step_name == "collate" else step_name
    if needed != "max_projection" and not any(
        applies(needed, section) for section in project.state.sections
    ):
        raise ProjectError("the project has no detection images, so this step does not apply")
    try:
        config = config.with_age_range(project.state.settings.age)
    except ValueError as error:
        raise ProjectError(f"the age range of the project cannot be used: {error}") from error
    if step_name == "collate":
        return make_step(config).run_in_project(progress, params, ProjectRun(project, step_name))
    run = plan(step_name, project, config, params)
    if step_name == "estimate":
        stacks = [told[2] for told in run.outcomes.values() if told[1] == NOT_PROJECTED]
        if stacks and stacks[0] is not None:
            return run.cannot_run(None, stacks[0], NOT_PROJECTED)
    if not run.planned:
        return run.result()
    try:
        return make_step(config).run_in_project(progress, params, run)
    except StepCancelled as cancelled:
        cancelled.sections = run.sections()
        raise


def plan(
    step_name: str, project: Project, config: BelljarConfig, params: ProjectStepParams
) -> ProjectRun:
    """Tell which sections a run has to do, looking each file up by its path.

    Raises:
        ProjectError: If the project has no section of a stem given.
    """
    by_stem = {section.stem: section for section in project.state.sections}
    stems = list(by_stem) if params.sections is None else list(params.sections)
    unknown = [stem for stem in stems if stem not in by_stem]
    if unknown:
        raise ProjectError(f"the project has no section {unknown[0]!r}")
    run = ProjectRun(project, step_name, _asked=stems)
    settings = json.dumps(
        {
            "step": step_name,
            "version": STEP_VERSIONS[step_name],
            "settings": _settings(step_name, project, config, params),
        },
        sort_keys=True,
        default=str,
    )
    step = _step_name(step_name)

    # A section flagged in the review of the alignment is not counted; it is out of the
    # digest too, so that the table is written again when a flag is set or taken away.
    flagged = read_alignment_review(project) if step_name == "count" else {}
    together = step_name in PROJECT_UNIT
    kept = set() if params.force else _imported_and_current(step_name, project, stems)
    # A step of the whole project writes one file of all its sections, so what was brought in
    # stands only while every section it would write is one brought in.
    if together and any(
        stem not in kept and flagged.get(stem) != "flagged" for stem in stems
    ):
        kept = set()
    read: dict[str, tuple[dict[str, Path], list[Any]]] = {}
    for stem in stems:
        if stem in kept:
            run.outcomes[stem] = ("skipped", None, None)
            continue
        if flagged.get(stem) == "flagged":
            run.outcomes[stem] = (
                "skipped",
                FLAGGED,
                "The section is flagged in the review of the alignment.",
            )
            continue
        try:
            inputs = _inputs(step_name, project, by_stem[stem], params)
            identities: list[Any] = [_identity(what, path) for what, path in inputs.items()]
            if step_name == "count":
                # The labels are counted as a person edited them.
                identities.append(_file_identity(label_edits_path(project, stem)))
            read[stem] = (inputs, identities)
        except _NoInput as missing:
            outcome: Outcome = "failed" if missing.failure else "skipped"
            run.outcomes[stem] = (outcome, missing.reason, str(missing))

    shared = _digest(settings, [[stem, identities] for stem, (_, identities) in read.items()])
    current: list[str] = []
    for stem, (inputs, identities) in read.items():
        digest = shared if together else _digest(settings, identities)
        output = project.output_path(step, stem)
        if step_name == "max_projection" and "image" not in inputs:
            output = project.detection_max_path(stem)
        planned = Planned(stem, inputs, output, digest)
        run.planned.append(planned)
        state = by_stem[stem].steps.get(step)
        if (
            not params.force
            and state is not None
            and state.status == "done"
            and state.summary.get("digest") == digest
            and output.is_file()
        ):
            current.append(stem)
    if together and len(current) < len(run.planned):
        current = []
    for stem in current:
        run.outcomes[stem] = ("skipped", None, None)
    run.planned = [planned for planned in run.planned if planned.stem not in run.outcomes]
    return run


def _done(project: Project, step: StepName) -> list[str]:
    """The sections a step applies to and is marked done for, in the order of the project."""
    return [
        section.stem
        for section in project.state.sections
        if applies(step, section)
        and (state := section.steps.get(step)) is not None
        and state.status == "done"
    ]


def due(project: Project, config: BelljarConfig) -> dict[str, list[str]]:
    """The sections each step is marked done for and has to do again, by step.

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
        params = project_params_model(step)(project=project.folder)
        again = set(plan(step, project, config, params).remaining)
        for earlier in DEPENDS_ON[step]:
            # A max projection run again leaves an image it would write the same as it is.
            if earlier != "max_projection":
                again.update(found.get(earlier, ()))
        done = _done(project, step)
        stems = [stem for stem in done if stem in again]
        if stems:
            found[step] = done if step in PROJECT_UNIT else stems
    return found


def redo_after(project: Project, edited: Project, config: BelljarConfig) -> list[str]:
    """The steps that stand for a section of ``project`` and would not once it is ``edited``.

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
    """What the state of a step says of an output that was brought in, not made by a run.

    No run made the output, so it has no digest of settings and weights to
    compare. It stands for the output of the step until the raw image of
    the section changes, or a file of the project the step reads from an
    earlier step does: the position an alignment was made at, the cells and
    the labels a count was made of.
    """
    return {"imported": True, "digest": _imported_digest(step_name, project, section)}


def _imported_digest(step_name: str, project: Project, section: Section) -> str:
    files = {"image": Path(section.source)}
    if step_name in ("sharpen", "detect") and section.detection is not None:
        files["image"] = Path(section.detection.source)
    if step_name == "align":
        files["estimate"] = estimate_file(project, section.stem)
    if step_name == "count":
        files["detections"] = project.output_path("detect", section.stem)
        files["annotation"] = project.output_path("align", section.stem)
    identities = [[what, _file_identity(path)] for what, path in files.items()]
    return _digest(f"imported {step_name}", identities)


def _imported_and_current(step_name: str, project: Project, stems: Sequence[str]) -> set[str]:
    """The sections whose output of a step was brought in and still stands."""
    step = _step_name(step_name)
    by_stem = {section.stem: section for section in project.state.sections}
    current: set[str] = set()
    for stem in stems:
        section = by_stem[stem]
        state = section.steps.get(step)
        if (
            state is not None
            and state.status == "done"
            and state.summary.get("imported") is True
            and state.summary.get("digest") == _imported_digest(step_name, project, section)
            and project.output_path(step, stem).is_file()
        ):
            current.add(stem)
    return current


def _inputs(
    step_name: str, project: Project, section: Section, params: ProjectStepParams
) -> dict[str, Path]:
    """The files a step reads for a section.

    Raises:
        _NoInput: If one of them is not there.
    """
    source = Path(section.source)
    detection = None if section.detection is None else Path(section.detection.source)
    if not applies(step_name, section):
        if step_name == "max_projection":
            raise _NoInput("The section has no planes to project.", NOT_A_STACK, failure=False)
        raise _NoInput("The section has no detection image.", NO_DETECTION_IMAGE, failure=False)
    if step_name == "max_projection":
        inputs = {}
        if section.planes > 1:
            inputs["image"] = source
        if section.detection is not None and section.detection.planes > 1:
            inputs["detection"] = Path(section.detection.source)
        return inputs
    if detection is not None and step_name in ("sharpen", "detect"):
        flat = project.detection_max(section.stem)
        if section.detection is not None and section.detection.planes > 1 and flat is None:
            raise _NoInput(f"Run max projection first: {detection.name} is a stack", NOT_PROJECTED)
        if step_name == "detect" and project.is_done("sharpen", section.stem):
            return {"image": project.output_path("sharpen", section.stem)}
        return {"image": flat or detection}
    if step_name in ("estimate", "align"):
        if section.planes > 1 and not project.is_done("max_projection", section.stem):
            raise _NoInput(f"Run max projection first: {source.name} is a stack", NOT_PROJECTED)
        try:
            inputs = {"image": best_image(project, section).path}
        except FileNotFoundError:
            raise _NoInput("The image of the section is not there.") from None
        if step_name == "align" and not _given_alignment(params, section.stem):
            inputs["estimate"] = estimate_file(project, section.stem)
        return inputs
    if step_name == "count":
        return {
            "detections": project.output_path("detect", section.stem),
            "annotation": project.output_path("align", section.stem),
        }
    raise ProjectError(f"the step {step_name} is not run section by section")


_MISSING = {
    "image": "The image of the section is not there.",
    "detection": "The detection image of the section is not there.",
    "estimate": "The section has no estimated position yet.",
    "detections": "The section has no detections yet.",
    "annotation": "The section is not aligned yet.",
}


def _identity(what: str, path: Path) -> list[Any]:
    """A file as a digest takes it: its path, its size and its time of change.

    Raises:
        _NoInput: If the file is not there.
    """
    try:
        stat = path.stat()
    except OSError:
        raise _NoInput(_MISSING[what]) from None
    return [what, str(path), stat.st_size, stat.st_mtime_ns]


def _file_identity(path: Path | None) -> list[Any] | None:
    """A file that may be absent, as a digest takes it."""
    if path is None:
        return None
    try:
        stat = path.stat()
    except OSError:
        return [str(path), None, None]
    return [str(path), stat.st_size, stat.st_mtime_ns]


def _digest(settings: str, identities: Sequence[Any]) -> str:
    content = settings + json.dumps(identities, sort_keys=True)
    return hashlib.sha256(content.encode()).hexdigest()[:_DIGEST_LENGTH]


def _settings(
    step_name: str, project: Project, config: BelljarConfig, params: ProjectStepParams
) -> dict[str, Any]:
    """The parameters and settings that decide what a step writes."""
    of_the_project = project.state.settings
    if isinstance(params, SharpenProjectParams):
        return params.model_dump(include={"equalize", "radius", "amount"})
    if isinstance(params, EstimateProjectParams):
        return {
            "estimation": config.estimation.model_dump(mode="json"),
            "hemispheres": of_the_project.hemispheres,
            "uncertainty": params.uncertainty,
            "model": _file_identity(params.model_path),
            "gcs_model_uri": params.gcs_model_uri,
        }
    if isinstance(params, AlignProjectParams):
        from belljar.registration.weights import REGISTRATION_WEIGHTS

        given = params.alignments or []
        return {
            **{
                name: getattr(config, name).model_dump(mode="json")
                for name in ("atlas", "registration", "dense_registration", "atlas_cut", "align")
                if hasattr(config, name)
            },
            "polarity": params.polarity or of_the_project.image_type,
            "positions_atlas": params.positions_atlas,
            "alignments": {alignment.section_name: alignment for alignment in given},
            "weights": [
                _file_identity(config.models_dir / weight.file_name)
                for weight in REGISTRATION_WEIGHTS
            ],
        }
    if isinstance(params, DetectProjectParams):
        return {
            "detection": config.detection.model_dump(mode="json"),
            "model": _file_identity(detection_model(config, params)),
        }
    if isinstance(params, CountProjectParams):
        return {
            "atlas": config.atlas.model_dump(mode="json"),
            "pixel_size_um": params.pixel_size_um or of_the_project.pixel_size_um,
            "detection_pixel_size_um": of_the_project.detection_pixel_size_um,
            "include_layers": params.include_layers,
            "colocalization_method": params.colocalization_method,
            "colocalization_threshold": params.colocalization_threshold_in_use,
            "tables": "counts",
        }
    if step_name == "max_projection" and of_the_project.detection_multichannel:
        # Stated only when set, so that a projection made before the setting was there stands.
        return {"detection_multichannel": True}
    return {}


def detection_model(config: BelljarConfig, params: DetectProjectParams) -> Path:
    """The weights a detection in a project uses: those given, else those of the settings."""
    if params.model_path is not None:
        return params.model_path
    return config.models_dir / config.detection.model_name


def estimate_file(project: Project, stem: str) -> Path:
    """Where the estimate step leaves what it found of one section."""
    return project.folder / "estimates" / f"{stem}.json"


def detection_pixel_size(
    project: Project, section: Section, alignment_pixel_size_um: float | None = None
) -> float | None:
    """The width in micrometres of a pixel of the image the cells of a section are detected in.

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


def _edits_file(project: Project) -> Path:
    return project.folder / "estimates" / "review.json"


def edited_alignments(project: Project) -> dict[str, dict[str, Any]]:
    """The alignment of each section a review corrected or accepted, as its file holds it."""
    try:
        review = json.loads(_edits_file(project).read_text(encoding="utf-8"))
        named = [*review["edited"], *review.get("accepted", [])]
        stems = [stem for stem in dict.fromkeys(named) if isinstance(stem, str)]
    except (OSError, ValueError, KeyError, TypeError):
        return {}
    held: dict[str, dict[str, Any]] = {}
    for stem in stems:
        try:
            alignment = json.loads(estimate_file(project, stem).read_text(encoding="utf-8"))[
                "alignment"
            ]
        except (OSError, ValueError, KeyError, TypeError):
            continue
        if isinstance(alignment, dict):
            held[stem] = alignment
    return held


def forget_edits(project: Project) -> None:
    """Mark no section as corrected or accepted, for estimates that replace every position."""
    path = _edits_file(project)
    try:
        review = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return
    if isinstance(review, dict) and (review.get("edited") or review.get("accepted")):
        with written_whole(path) as part:
            cleared = {**review, "edited": [], "accepted": []}
            part.write_text(json.dumps(cleared, indent=2), encoding="utf-8")


def _given_alignment(params: ProjectStepParams, stem: str) -> bool:
    return isinstance(params, AlignProjectParams) and any(
        alignment.section_name == stem for alignment in params.alignments or []
    )


def _reason_of(error: BaseException) -> tuple[str, str]:
    """A reason code and a sentence fit to show for what the work of a section raised."""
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


def _step_name(step: str) -> StepName:
    for name in ("max_projection", "sharpen", "estimate", "align", "detect", "count"):
        if name == step:
            return name
    raise ProjectError(f"the project keeps no state of the step {step}")
