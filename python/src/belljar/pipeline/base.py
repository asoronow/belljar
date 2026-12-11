"""The base class of the pipeline steps."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Generic, TypeVar

from belljar.atlas.factory import create_atlas_provider
from belljar.pipeline.params import StepParams
from belljar.pipeline.shared_models import HeldModel, SharedModels, released_on_failure

if TYPE_CHECKING:
    from belljar.atlas.source import AtlasSource
    from belljar.config import BelljarConfig
    from belljar.pipeline.progress import Progress
    from belljar.pipeline.project_run import ProjectRun
    from belljar.types import StepResult

P = TypeVar("P", bound=StepParams)


class PipelineStep(ABC, Generic[P]):
    """A step of the pipeline, run for the sections of a project that a run has planned.

    ``P`` is the model of what the step is asked for, which
    `belljar.pipeline.steps` declares beside the step.
    """

    def __init__(
        self,
        config: BelljarConfig,
        atlas_provider: AtlasSource | None = None,
        models: SharedModels | None = None,
    ) -> None:
        """Make the step.

        Args:
            config: Application settings.
            atlas_provider: The atlas; made from the settings on first use
                when omitted.
            models: Holder the step takes its models from, which may
                outlive the step; one of the step's own when omitted.
        """
        self.config = config
        self._atlas_provider = atlas_provider
        self.models = models if models is not None else SharedModels()

    @property
    def atlas_provider(self) -> AtlasSource:
        """Atlas configured in ``config.atlas``, created on first use.

        The provider is kept for every run of the step, so it is made
        without a progress of its own: a run that wants the decoding of a
        volume reported prepares the provider with its own progress.
        """
        if self._atlas_provider is None:
            self._atlas_provider = create_atlas_provider(self.config)
        return self._atlas_provider

    def run(self, progress: Progress, params: P, run: ProjectRun) -> StepResult:
        """Run the step for the planned sections and let go of its models when it fails.

        A run that raised, or did no section, lets go of the models
        `held_models` names; a cancelled run keeps them.

        Args:
            progress: Takes the reports of the run and tells when it was
                cancelled.
            params: What the step is asked for.
            run: The sections to do, and where the outcome of each goes.

        Returns:
            The result ``run`` gives, with the outcome of every section.

        Raises:
            belljar.pipeline.progress.StepError: If no section can be done,
                for a reason that holds for all of them.
            belljar.pipeline.progress.StepCancelled: If the run was
                cancelled. What it wrote for the sections before stays, and
                no file is left half written under its final name.
        """
        return released_on_failure(
            lambda: self.run_sections(progress, params, run), *self.held_models()
        )

    def held_models(self) -> tuple[HeldModel[object], ...]:
        """Return the holders of the models a run of the step uses."""
        return ()

    @abstractmethod
    def run_sections(self, progress: Progress, params: P, run: ProjectRun) -> StepResult:
        """Do the planned sections.

        Each section is read from the files ``run`` names for it, its output
        written whole at the path ``run`` names, and its state recorded
        through ``run``. The step asks ``progress`` before each section
        whether the run was cancelled.
        """
