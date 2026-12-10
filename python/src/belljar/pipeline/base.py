"""Base classes for the Belljar processing pipeline.

Each processing step (max projection, sharpen, align, detect, count, collate)
inherits from PipelineStep, providing a uniform interface for execution,
progress reporting and cancellation.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Generic, TypeVar

from belljar.atlas.factory import create_atlas_provider
from belljar.pipeline.params import StepParams
from belljar.pipeline.shared_models import SharedModels

if TYPE_CHECKING:
    from belljar.atlas.source import AtlasSource
    from belljar.config import BelljarConfig
    from belljar.pipeline.params import ProjectStepParams
    from belljar.pipeline.progress import Progress
    from belljar.pipeline.project_run import ProjectRun
    from belljar.types import StepResult

P = TypeVar("P", bound=StepParams)


class PipelineStep(ABC, Generic[P]):
    """Abstract base class for all pipeline steps.

    ``P`` is the model that callers build from CLI arguments or RPC params;
    :mod:`belljar.pipeline.steps` registers it beside the step, and ``run``
    receives an instance of it.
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
    @abstractmethod
    def name(self) -> str:
        """Human-readable name of this step."""
        ...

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

    @abstractmethod
    def run(self, progress: Progress, params: P) -> StepResult:
        """Execute this pipeline step.

        A step asks ``progress`` before each section whether the run was
        cancelled, and lets the :class:`belljar.pipeline.progress.StepCancelled`
        it raises pass through. What it wrote for the sections before stays,
        and no file is left half written under its final name.

        Args:
            progress: Takes the reports of the run and tells when it was
                cancelled.
            params: Validated step parameters.

        Returns:
            StepResult with success/failure, metrics, and any warnings.
        """
        ...

    def run_in_project(
        self, progress: Progress, params: ProjectStepParams, run: ProjectRun
    ) -> StepResult:
        """Run the step for the sections of a project that ``run`` has planned.

        Each section is read from the files ``run`` names for it, its output
        written whole at the path ``run`` names, and its state recorded
        through ``run``. Cancelling is as in :meth:`run`.

        Args:
            progress: Takes the reports of the run and tells when it was
                cancelled.
            params: What the step is asked for, of its own project model.
            run: The sections to do, and where the outcome of each goes.

        Returns:
            The result ``run`` gives, with the outcome of every section.
        """
        raise NotImplementedError(f"{self.name} does not run in a project")
