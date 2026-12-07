"""A progress that keeps what a step reports to it, and can cancel the run at a set point."""

from __future__ import annotations

from dataclasses import dataclass, field

from belljar.pipeline.progress import StepCancelled


@dataclass(frozen=True)
class Report:
    current: int
    total: int
    message: str
    section: str | None = None


@dataclass
class RecordingProgress:
    """Keeps every report, and cancels the run while a section is worked on.

    Attributes:
        cancel_at: Name of the section during which the cancel arrives: the
            run is cancelled from the report of that section on, so a step
            that asks before each section finishes this one and stops before
            the next. None never cancels.
        reports: What the step reported, in order.
        polls: How many times the step asked whether it was cancelled.
    """

    cancel_at: str | None = None
    reports: list[Report] = field(default_factory=list)
    polls: int = 0
    _cancelled: bool = False

    def report(
        self, current: int, total: int, message: str, *, section: str | None = None
    ) -> None:
        self.reports.append(Report(current, total, message, section))
        if section is not None and section == self.cancel_at:
            self._cancelled = True

    def raise_if_cancelled(self) -> None:
        self.polls += 1
        if self._cancelled:
            raise StepCancelled

    @property
    def plain(self) -> list[tuple[int, int, str]]:
        """The reports without their sections."""
        return [(report.current, report.total, report.message) for report in self.reports]

    @property
    def messages(self) -> list[str]:
        return [report.message for report in self.reports]

    @property
    def sections(self) -> list[str | None]:
        return [report.section for report in self.reports]
