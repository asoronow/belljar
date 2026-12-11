"""Generate the settings reference from the pydantic models that hold the settings."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from pydantic import BaseModel

from belljar.config import BelljarConfig
from belljar.io.project import ProjectSettings
from belljar_docs.markdown import (
    code,
    constraints,
    default_text,
    documented_fields,
    summary_and_body,
    table,
    type_text,
)

if TYPE_CHECKING:
    from collections.abc import Iterator

    from pydantic.fields import FieldInfo


@dataclass(frozen=True)
class Group:
    """The settings one model declares, apart from the models nested in it.

    Attributes:
        path: The names that lead to the model from the top, empty for the
            top itself.
        model: The model.
        fields: Its fields that are settings themselves, by name.
    """

    path: tuple[str, ...]
    model: type[BaseModel]
    fields: dict[str, FieldInfo]


def groups(model: type[BaseModel], path: tuple[str, ...] = ()) -> Iterator[Group]:
    """Yield a model and every model nested in it, each with the settings it declares."""
    nested = {
        name: field.annotation
        for name, field in model.model_fields.items()
        if isinstance(field.annotation, type) and issubclass(field.annotation, BaseModel)
    }
    own = {name: field for name, field in model.model_fields.items() if name not in nested}
    yield Group(path, model, own)
    for name, inner in nested.items():
        yield from groups(inner, (*path, name))


def render() -> str:
    """Return the Markdown of the settings reference page."""
    parts = [
        "# Settings\n",
        "Every setting with its meaning and default. A setting is named by its fields joined "
        "by dots, as `settings.set` and `config.set` nest them.\n",
        "## Application settings\n",
        *_rendered(BelljarConfig),
        "## Project settings\n",
        *_rendered(ProjectSettings),
    ]
    return "\n".join(parts)


def _rendered(top: type[BaseModel]) -> Iterator[str]:
    for group in groups(top):
        summary, _ = summary_and_body(group.model.__doc__ or "")
        if group.path:
            yield f"### {'.'.join(group.path)}\n"
        yield f"{summary}\n"
        if not group.fields:
            continue
        meanings = documented_fields(group.model, group.fields)
        rows = []
        for name, field in group.fields.items():
            bounds = constraints(field)
            kind = type_text(field.annotation) + (f" ({bounds})" if bounds else "")
            dotted = code(".".join((*group.path, name)))
            rows.append((dotted, kind, default_text(field), meanings[name]))
        yield table(("Setting", "Value", "Default", "Meaning"), rows)
