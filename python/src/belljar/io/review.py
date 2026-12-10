"""What a person said of the alignment of each section of a project.

The verdicts are kept in one file at a fixed path of the project,
``review/alignment.json``: ``{"sections": {<stem>: "accepted" | "flagged"}}``.
A section that is not in it has not been looked at. The count step leaves
flagged sections out.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Literal, get_args

from belljar.io.atomic import written_whole
from belljar.io.project import ProjectError, project_lock

if TYPE_CHECKING:
    from pathlib import Path

    from belljar.io.project import Project

__all__ = ["Verdict", "alignment_review_path", "read_alignment_review", "set_alignment_review"]

Verdict = Literal["accepted", "flagged"]


def alignment_review_path(project: Project) -> Path:
    """Where the verdicts on the alignment of a project are kept."""
    return project.folder / "review" / "alignment.json"


def read_alignment_review(project: Project) -> dict[str, Verdict]:
    """The verdict on each section that has one; empty for a project nobody reviewed.

    Raises:
        ProjectError: If the file is there and cannot be read as verdicts.
    """
    path = alignment_review_path(project)
    try:
        content = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    except (OSError, ValueError) as error:
        raise ProjectError(f"{path} cannot be read: {error}") from error
    sections = content.get("sections") if isinstance(content, dict) else None
    if not isinstance(sections, dict):
        raise ProjectError(f"{path} does not hold the verdicts of a review")
    return {stem: verdict for stem, verdict in sections.items() if verdict in get_args(Verdict)}


def set_alignment_review(
    project: Project, changes: dict[str, Verdict | None]
) -> dict[str, Verdict]:
    """Change the verdict on some sections, and return the verdicts as they stand.

    The file is written whole, and the history of the project gets one line.

    Args:
        project: The project.
        changes: The new verdict of each section named; None takes it away.

    Raises:
        ProjectError: If the project has no section of a stem named.
    """
    known = {section.stem for section in project.state.sections}
    unknown = [stem for stem in changes if stem not in known]
    if unknown:
        raise ProjectError(f"the project has no section {unknown[0]!r}")
    with project_lock(project.folder):
        verdicts = read_alignment_review(project)
        for stem, verdict in changes.items():
            if verdict is None:
                verdicts.pop(stem, None)
            else:
                verdicts[stem] = verdict
        path = alignment_review_path(project)
        path.parent.mkdir(parents=True, exist_ok=True)
        with written_whole(path) as part:
            part.write_text(json.dumps({"sections": verdicts}, indent=1) + "\n", encoding="utf-8")
        project.record("review", of="alignment", sections=changes)
    return verdicts
