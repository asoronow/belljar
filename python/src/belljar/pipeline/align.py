"""Alignment pipeline step: the labels of every section of a run.

A run sets up once what its sections share: the atlas, the weights and the
models of the dense registration, and its refinement. The models are taken
from the holder of the step, which loads each once for the weight file as it
is on the disk and hands it to every run after. Each section then goes
through `belljar.pipeline.section_alignment.SectionAligner`, which writes its
files and its report.

A weight file that is missing or is not the registered one stops the run,
and so does a model that cannot be loaded from its verified file, or whose
library is missing. A section that cannot be aligned is marked failed and
the run goes on with the next.
"""

from __future__ import annotations

import contextlib
import json
import logging
from typing import TYPE_CHECKING, Any, TypeVar

import torch

from belljar.atlas.file_provider import FileAtlasProvider
from belljar.atlas.provider import AtlasProvider
from belljar.atlas.structure_groups import StructureGroups
from belljar.config import ADULT
from belljar.io import model_files
from belljar.io.painted_masks import read_painted_mask
from belljar.io.verified_files import (
    RegisteredFileError,
    ensure_file,
)
from belljar.pipeline.base import PipelineStep
from belljar.pipeline.not_ready import cannot_run
from belljar.pipeline.params import AlignParams
from belljar.pipeline.progress import (
    StepCancelled,
    StepError,
    decode_progress,
    download_progress,
)
from belljar.pipeline.section_alignment import (
    DenseRegistrar,
    SectionAligner,
    check_warning,
    section_summary,
)
from belljar.pipeline.shared_models import weights_key
from belljar.registration.features import load_dinov2_extractor
from belljar.registration.sam import load_sam_predictor
from belljar.types import ADULT_POSITION_ATLAS, SliceAlignment

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator
    from pathlib import Path

    from belljar.atlas.source import AtlasSource
    from belljar.pipeline.progress import Progress
    from belljar.pipeline.project_run import Planned, ProjectRun
    from belljar.pipeline.shared_models import HeldModel
    from belljar.types import PositionAtlas, StepResult

logger = logging.getLogger(__name__)

_Model = TypeVar("_Model")




class AlignStep(PipelineStep[AlignParams]):
    """Register tissue sections to atlas slices."""

    def held_models(self) -> tuple[HeldModel[object], ...]:
        """Return the holders of the segmentation model and the feature extractor."""
        return (self.models.segmentation, self.models.features)

    def run(self, progress: Progress, params: AlignParams, run: ProjectRun) -> StepResult:
        """Align the planned sections under the thread count of the settings."""
        with self._torch_threads():
            return super().run(progress, params, run)

    @contextlib.contextmanager
    def aligning(
        self, progress: Progress, positions_atlas: PositionAtlas | None = None
    ) -> Iterator[SectionAligner]:
        """Give the aligner of a run, for sections aligned outside a project.

        The block runs under the thread count of the settings, and what it
        raises lets go of the models.

        Args:
            progress: Told of a download or a decoding the set-up waits on.
            positions_atlas: The atlas whose planes the positions count, as
                `belljar.pipeline.params.AlignParams` describes.

        Raises:
            StepError: If the atlas, the positions or the registration
                would fail every section in turn.
        """
        with self._torch_threads():
            try:
                yield self._aligner(progress, positions_atlas)
            except StepCancelled:
                raise
            except BaseException:
                for held in self.held_models():
                    held.release()
                raise

    @contextlib.contextmanager
    def _torch_threads(self) -> Iterator[None]:
        # The number of threads decides the last bits of every sum torch splits among them,
        # and the fits carry those into where label boundaries fall.
        threads_before = torch.get_num_threads()
        torch.set_num_threads(self.config.align.torch_threads)
        try:
            yield
        finally:
            torch.set_num_threads(threads_before)

    def run_sections(
        self, progress: Progress, params: AlignParams, run: ProjectRun
    ) -> StepResult:
        """Align each planned section and write its labels, report and pictures.

        A section is placed by the alignment the request gives for it, or
        else by its estimate, and its painted mask is erased from the atlas
        slice when it has one. A section that wants looking at is named in a
        warning of the result.

        Raises:
            StepError: If the atlas, the positions or the registration
                would fail every section in turn.
        """
        aligner = self._aligner(progress, params.positions_atlas)
        output_dir = run.project.folder / "annotations"
        setting = params.polarity or run.project.state.settings.image_type
        polarity = None if setting == "auto" else setting
        given = {alignment.section_name: alignment for alignment in params.alignments or []}
        warnings: list[str] = []

        def align(planned: Planned) -> dict[str, Any]:
            alignment = given.get(planned.stem)
            if alignment is None:
                placed = json.loads(planned.inputs["estimate"].read_text(encoding="utf-8"))
                alignment = SliceAlignment(**placed["alignment"])
            mask = read_painted_mask(run.project, planned.stem) if "mask" in planned.inputs else []
            report = aligner.align_file(
                planned.inputs["image"], alignment, output_dir, polarity, mask=mask
            )
            check = check_warning(report)
            if check is not None:
                warnings.append(check)
            summary = section_summary(report)
            return {name: value for name, value in summary.items() if name != "section"}

        run.each(progress, "Registering", align)
        return run.result(output_path=output_dir, warnings=warnings)

    def _aligner(self, progress: Progress, positions_atlas: PositionAtlas | None) -> SectionAligner:
        """Make the aligner of a run, with its atlas ready and its models loaded.

        Raises:
            StepError: If the atlas, the positions or the registration
                would fail every section in turn.
        """
        if positions_atlas is None and self.config.atlas.age_range != ADULT:
            # Only the estimator places sections without naming an atlas, and it places them
            # in the adult one.
            positions_atlas = ADULT_POSITION_ATLAS
        atlas = self._ready_atlas(progress)
        self._check_positions(atlas, positions_atlas)
        groups = StructureGroups.from_structure_map(atlas.structure_map)
        registrar = self._registrar(groups, progress)
        missing_groups = groups.missing()
        if missing_groups:
            logger.warning(
                "The atlas %s has no structures for %s; the measures that read them are not "
                "taken",
                atlas.atlas_name,
                ", ".join(missing_groups),
            )
        return SectionAligner(atlas, groups, registrar, self.config, positions_atlas)

    def _ready_atlas(self, progress: Progress) -> AtlasSource:
        """Return the atlas of the run, with the volumes of one kept as files checked and decoded.

        A BrainGlobe atlas that is not on this machine is downloaded here,
        unless ``align.fetch_weights`` is off.

        Raises:
            StepError: If an atlas file is missing or is not the registered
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
            raise cannot_run(error) from error
        return atlas

    @staticmethod
    def _check_positions(atlas: AtlasSource, positions_atlas: PositionAtlas | None) -> None:
        """Find where the brain of the atlas lies and hold the atlas of the positions against it.

        Raises:
            StepError: If the atlas has no brain to place a section along,
                or the positions are stated in an atlas of its name with
                other planes: no section could be placed.
        """
        try:
            of_the_run = atlas.positions
            if positions_atlas is not None:
                positions_atlas.lies_as(of_the_run)
        except ValueError as error:
            raise StepError(
                f"The positions of the sections cannot be placed in the atlas "
                f"{atlas.atlas_name}: {error}"
            ) from error

    def _registrar(self, groups: StructureGroups, progress: Progress) -> DenseRegistrar:
        """Make the registration of the run, with its weight files checked and its models loaded.

        Raises:
            StepError: If a weight file is missing or is not the registered
                one, or a model cannot be loaded from its verified file.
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
        except RegisteredFileError as error:
            raise cannot_run(error) from error
        settings = self.config.dense_registration
        models = self.models
        return DenseRegistrar(
            _loaded(
                "segmentation model",
                sam,
                lambda: models.segmentation.model(
                    weights_key(sam),
                    lambda: load_sam_predictor(sam),
                ),
            ),
            _loaded(
                "feature model",
                dinov2,
                # The extractor carries the long side it scales an image to.
                lambda: models.features.model(
                    (weights_key(dinov2), settings.feature_long_side),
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
        StepError: If a library the model needs cannot be imported, or the
            file cannot be read as the weights of the model. The message
            names the library or the file.
    """
    try:
        return load()
    except ImportError as error:
        library = error.name or "a library it needs"
        raise StepError(
            f"The {what} of the dense registration needs {library}, which could not be "
            f"imported ({error}). Install the dependencies of belljar."
        ) from error
    except (RuntimeError, OSError, ValueError) as error:
        reason = str(error)
        if str(weights_path) not in reason:
            reason = f"{weights_path}: {reason}"
        raise StepError(
            f"The {what} of the dense registration could not be loaded. {reason}"
        ) from error
