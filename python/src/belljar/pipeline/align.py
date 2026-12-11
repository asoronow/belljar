"""Alignment pipeline step: the labels of every section of a run.

A run sets up once what its sections share: the atlas, the weights and the
models of the dense registration, and its refinement. The models are taken
from the holder of the step, which loads each once for the weight file as it
is on the disk and hands it to every run after. A run that took them and
failed, by an error or by aligning no section, lets them go, and a run that
was cancelled keeps them. Each section then goes
through :class:`belljar.pipeline.section_alignment.SectionAligner`, which
writes its files and its report; that module describes both.

When the weight files of the dense registration are not in the models
directory and cannot be fetched, the whole run is registered by the classical
registration, which needs none, and every report says so; with
``align.classical_fallback`` off the run fails with the reason. A weight file that
is not the registered one stops the run, and so does a model that cannot be
loaded from its verified file, or whose library is missing: neither is a
reason to register by other means without being asked. A section that cannot
be aligned is reported in a warning and the run goes on with the next.

Every alignment of a run answers for the files of its section: what an
earlier run left of them is removed before the section is aligned, so a
section that fails, or has no image, has no file in the output directory
afterwards, and one that succeeds has all of its files from this run.

Outputs are flat files named ``<Kind>_<section>.<ext>`` in the output
directory, the layout the count step and the v1 adjust/count tools pair by
section stem.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import TYPE_CHECKING, Any, TypeVar

import torch

from belljar.atlas.file_provider import FileAtlasProvider
from belljar.atlas.provider import AtlasProvider
from belljar.atlas.structure_groups import StructureGroups
from belljar.config import ADULT
from belljar.io import model_files
from belljar.io.formats import list_images, section_stem
from belljar.io.verified_files import (
    FileMismatchError,
    FileUnavailableError,
    RegisteredFileError,
    ensure_file,
)
from belljar.pipeline.base import PipelineStep
from belljar.pipeline.not_ready import not_ready
from belljar.pipeline.params import AlignParams, AlignProjectParams, expect
from belljar.pipeline.progress import StepCancelled, decode_progress, download_progress
from belljar.pipeline.section_alignment import (
    ClassicalRegistrar,
    DenseRegistrar,
    SectionAligner,
    SectionFiles,
    check_warning,
    section_summary,
)
from belljar.pipeline.shared_models import AUTOMATIC_DEVICE, weights_identity
from belljar.registration.features import load_dinov2_extractor
from belljar.registration.sam import load_sam_predictor
from belljar.types import ADULT_POSITION_ATLAS, SliceAlignment, StepResult

if TYPE_CHECKING:
    from collections.abc import Callable

    from belljar.atlas.source import AtlasSource
    from belljar.pipeline.params import ProjectStepParams
    from belljar.pipeline.progress import Progress
    from belljar.pipeline.project_run import Planned, ProjectRun
    from belljar.pipeline.section_alignment import Registrar
    from belljar.types import PositionAtlas

logger = logging.getLogger(__name__)

_Model = TypeVar("_Model")

_MOST_FAILURES_AS_ERRORS = 5



class _CannotRun(Exception):
    """The run cannot start; the message is the error the step returns."""


class AlignStep(PipelineStep[AlignParams]):
    """Register tissue sections to atlas slices."""

    @property
    def name(self) -> str:
        return "Align"

    def run(self, progress: Progress, params: AlignParams) -> StepResult:
        """Align every section that has an alignment and an image.

        The result's ``metrics`` hold ``sections_processed`` and
        ``sections_total``, the ``method`` of the run with its
        ``fallback_reason``, and ``per_section``, one row per aligned section
        as :func:`belljar.pipeline.section_alignment.section_summary` gives
        it. Its ``warnings`` name the sections that failed and those that
        want looking at. A position stated in planes of an atlas whose brain
        lies between other planes than that of the run is converted to the
        atlas of the run, as ``AlignParams.positions_atlas`` describes,
        and its section is among those that want looking at. When no section
        was aligned the step fails, and its
        ``errors`` say why the first few sections failed and how many more
        did.
        """
        params.output_dir.mkdir(parents=True, exist_ok=True)
        images = list_images(params.input_dir)
        if not images:
            return StepResult(success=False, errors=["No image files found in input directory"])

        return self._guarded(lambda: self._align(progress, params, images))

    def run_in_project(
        self, progress: Progress, params: ProjectStepParams, run: ProjectRun
    ) -> StepResult:
        asked = expect(params, AlignProjectParams)
        return self._guarded(lambda: self._align_in_project(progress, asked, run))

    def _guarded(self, work: Callable[[], StepResult]) -> StepResult:
        """Do the work of a run, and let go of the models it took when it fails."""
        # The number of threads decides the last bits of every sum torch splits among them,
        # and the fits carry those into where label boundaries fall.
        threads_before = torch.get_num_threads()
        torch.set_num_threads(self.config.align.torch_threads)
        self._took_models = False
        try:
            result = work()
        except StepCancelled:
            raise
        except BaseException:
            self._release_models()
            raise
        finally:
            torch.set_num_threads(threads_before)
        if not result.success:
            self._release_models()
        return result

    def _release_models(self) -> None:
        """Let go of the models when the run took them: it may have left them in any state."""
        if self._took_models:
            self.models.segmentation.release()
            self.models.features.release()

    def _align(self, progress: Progress, params: AlignParams, images: list[Path]) -> StepResult:
        try:
            aligner, registrar, warnings = self._prepared(progress, params.positions_atlas)
        except _CannotRun as error:
            described = None if error.__cause__ is None else not_ready(error.__cause__)
            return StepResult(
                success=False,
                errors=[str(error)],
                reason=None if described is None else str(described.data["reason"]),
                shown=None if described is None else described.message,
            )

        image_of: dict[str, Path] = {}
        for image in images:
            image_of.setdefault(image.stem, image)
        polarity = None if params.polarity == "auto" else params.polarity
        total = len(params.alignments)
        summaries: list[dict[str, Any]] = []
        # A failure is a warning of its section, and an error of the run when every section has
        # one.
        failures: list[str] = []
        for index, alignment in enumerate(params.alignments):
            name = alignment.section_name
            progress.raise_if_cancelled()
            progress.report(index, total, f"Registering {name}", section=section_stem(Path(name)))
            # Whatever goes wrong with one section, the others are still aligned.
            try:
                SectionFiles(params.output_dir, name).remove()
                image = image_of.get(name)
                if image is None:
                    failures.append(f"No image file found for {name}")
                    warnings.append(failures[-1])
                    continue
                report = aligner.align_file(
                    image, alignment, params.output_dir, polarity, params.pixel_size_um
                )
            except Exception as error:
                failures.append(f"Failed to register {name}: {error}")
                warnings.append(failures[-1])
                logger.exception("Registration failed for %s", name)
                continue
            summaries.append(section_summary(report))
            check = check_warning(report)
            if check is not None:
                warnings.append(check)
        progress.report(total, total, "Done")

        return StepResult(
            success=bool(summaries),
            output_path=str(params.output_dir),
            errors=[] if summaries else _no_section_aligned(failures),
            metrics={
                "sections_processed": len(summaries),
                "sections_total": total,
                "method": registrar.method.value,
                "fallback_reason": registrar.fallback_reason,
                "per_section": summaries,
            },
            warnings=warnings,
        )

    def _prepared(
        self, progress: Progress, positions_atlas: PositionAtlas | None
    ) -> tuple[SectionAligner, Registrar, list[str]]:
        """Make the aligner of a run, with its registration and the warnings the run starts with.

        Raises:
            _CannotRun: If the atlas, the positions or the registration
                would fail every section in turn.
        """
        if positions_atlas is None and self.config.atlas.age_range != ADULT:
            # Only the estimator places sections without naming an atlas, and it places them
            # in the adult one.
            positions_atlas = ADULT_POSITION_ATLAS
        atlas = self._ready_atlas(progress)
        self._check_positions(atlas, positions_atlas)
        groups = StructureGroups.from_structure_map(atlas.structure_map)
        registrar = self._registrar(atlas, groups, progress)
        aligner = SectionAligner(atlas, groups, registrar, self.config, positions_atlas)

        warnings: list[str] = []
        if registrar.fallback_reason is not None:
            warnings.append(
                "The dense registration could not run and the classical registration ran in "
                f"its place: {registrar.fallback_reason}"
            )
        missing_groups = groups.missing()
        if missing_groups:
            logger.warning(
                "The atlas %s has no structures for %s; the measures that read them are not "
                "taken",
                atlas.atlas_name,
                ", ".join(missing_groups),
            )
        return aligner, registrar, warnings

    def _align_in_project(
        self, progress: Progress, params: AlignProjectParams, run: ProjectRun
    ) -> StepResult:
        try:
            aligner, registrar, warnings = self._prepared(progress, params.positions_atlas)
        except _CannotRun as error:
            return run.cannot_run(error.__cause__, str(error))
        output_dir = run.project.folder / "annotations"
        setting = params.polarity or run.project.state.settings.image_type
        polarity = None if setting == "auto" else setting
        given = {alignment.section_name: alignment for alignment in params.alignments or []}

        def align(planned: Planned) -> dict[str, Any]:
            alignment = given.get(planned.stem)
            if alignment is None:
                placed = json.loads(planned.inputs["estimate"].read_text(encoding="utf-8"))
                alignment = SliceAlignment(**placed["alignment"])
            report = aligner.align_file(planned.inputs["image"], alignment, output_dir, polarity)
            check = check_warning(report)
            if check is not None:
                warnings.append(check)
            summary = section_summary(report)
            return {name: value for name, value in summary.items() if name != "section"}

        run.each(progress, "Registering", align)
        return run.result(
            output_path=output_dir,
            metrics={
                "method": registrar.method.value,
                "fallback_reason": registrar.fallback_reason,
            },
            warnings=warnings,
        )

    def _ready_atlas(self, progress: Progress) -> AtlasSource:
        """The atlas of the run, with the volumes of the one kept as files checked and decoded.

        A BrainGlobe atlas that is not on this machine is downloaded here,
        unless ``align.fetch_weights`` is off.

        Raises:
            _CannotRun: If an atlas file is missing or is not the registered
                one, a volume cannot be decoded, or a BrainGlobe atlas is
                missing and was not downloaded: each would fail every section
                in turn.
        """
        try:
            atlas = self.atlas_provider
            if isinstance(atlas, FileAtlasProvider):
                atlas.prepare(decode_progress(progress))
            elif isinstance(atlas, AtlasProvider):
                atlas.prepare(fetch=self.config.align.fetch_weights)
        except (RegisteredFileError, ValueError, OSError) as error:
            raise _CannotRun(str(error)) from error
        return atlas

    @staticmethod
    def _check_positions(atlas: AtlasSource, positions_atlas: PositionAtlas | None) -> None:
        """Find where the brain of the atlas lies and hold the atlas of the positions against it.

        Raises:
            _CannotRun: If the atlas has no brain to place a section along,
                or the positions are stated in an atlas of its name with
                other planes: no section could be placed.
        """
        try:
            of_the_run = atlas.positions
            if positions_atlas is not None:
                positions_atlas.lies_as(of_the_run)
        except ValueError as error:
            raise _CannotRun(
                f"The positions of the sections cannot be placed in the atlas "
                f"{atlas.atlas_name}: {error}"
            ) from error

    def _registrar(
        self, atlas: AtlasSource, groups: StructureGroups, progress: Progress
    ) -> Registrar:
        """The registration of the run: the dense one, or the classical one without the weights.

        Raises:
            _CannotRun: If a weight file is not the registered one, a model
                cannot be loaded from its verified file, or the weights are
                unavailable and the settings forbid the classical
                registration in their place.
        """
        try:
            sam, dinov2 = (
                ensure_file(
                    file,
                    self.config.models_dir,
                    progress=download_progress(progress),
                    fetch=self.config.align.fetch_weights,
                )
                for file in (model_files.SAM_VIT_B, model_files.DINOV2_VIT_S14)
            )
        except FileUnavailableError as error:
            if not self.config.align.classical_fallback:
                raise _CannotRun(
                    "The weights of the dense registration are unavailable, and the settings "
                    f"leave no other registration to run: {error}"
                ) from error
            logger.warning(
                "The weights of the dense registration are unavailable, so the classical "
                "registration runs in its place: %s",
                error,
            )
            return ClassicalRegistrar(atlas.structure_map, self.config.registration, str(error))
        except FileMismatchError as error:
            raise _CannotRun(str(error)) from error
        settings = self.config.dense_registration
        models = self.models
        self._took_models = True
        return DenseRegistrar(
            _loaded(
                "segmentation model",
                sam,
                lambda: models.segmentation.model(
                    (weights_identity(sam), AUTOMATIC_DEVICE),
                    lambda: load_sam_predictor(sam),
                ),
            ),
            _loaded(
                "feature model",
                dinov2,
                # The extractor carries the long side it scales an image to.
                lambda: models.features.model(
                    (
                        weights_identity(dinov2),
                        AUTOMATIC_DEVICE,
                        settings.feature_long_side,
                    ),
                    lambda: load_dinov2_extractor(
                        dinov2, long_side=settings.feature_long_side
                    ),
                ),
            ),
            groups,
            self.config,
            model_files.REGISTRATION_WEIGHTS,
        )


def _loaded(what: str, weights_path: Path, load: Callable[[], _Model]) -> _Model:
    """Load a model of the dense registration from its verified weight file.

    Args:
        what: What the model is, for the message.
        weights_path: The weight file.
        load: Loads the model.

    Raises:
        _CannotRun: If a library the model needs cannot be imported, or the
            file cannot be read as the weights of the model. The message
            names the library or the file.
    """
    try:
        return load()
    except ImportError as error:
        library = error.name or "a library it needs"
        raise _CannotRun(
            f"The {what} of the dense registration needs {library}, which could not be "
            f"imported ({error}). Install the dependencies of belljar."
        ) from error
    except (RuntimeError, OSError, ValueError) as error:
        reason = str(error)
        if str(weights_path) not in reason:
            reason = f"{weights_path}: {reason}"
        raise _CannotRun(
            f"The {what} of the dense registration could not be loaded. {reason}"
        ) from error


def _no_section_aligned(failures: list[str]) -> list[str]:
    """The errors of a run in which no section was aligned: its first failures, and the count."""
    if not failures:
        return ["No section was aligned: the alignments name none"]
    shown = failures[:_MOST_FAILURES_AS_ERRORS]
    more = len(failures) - len(shown)
    if more:
        shown.append(
            f"and {more} more {'section' if more == 1 else 'sections'} failed; the warnings "
            "name every one"
        )
    return shown
