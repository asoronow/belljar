"""Markdown fragments shared by the reference page generators."""

from __future__ import annotations

import inspect
import json
import types
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any, Literal, Union, get_args, get_origin

from griffe import Docstring, DocstringSectionKind
from pydantic import BaseModel

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence

    from griffe import DocstringSection
    from pydantic.fields import FieldInfo

_JSON_NAMES: dict[type, str] = {
    bool: "boolean",
    int: "integer",
    float: "number",
    str: "string",
    Path: "path",
    type(None): "null",
}

_BOUNDS = (("ge", "at least"), ("gt", "above"), ("le", "at most"), ("lt", "below"))
_LENGTHS = (("min_length", "at least"), ("max_length", "at most"))


def sections(docstring: str) -> list[DocstringSection]:
    """Split a Google-style docstring into its sections."""
    parsed = Docstring(
        inspect.cleandoc(docstring),
        parser="google",
        parser_options={"returns_multiple_items": False, "warnings": False},
    )
    return parsed.parse()


def summary_and_body(docstring: str) -> tuple[str, str]:
    """Return the first paragraph of a docstring and the rest of its text."""
    summary, _, body = inspect.cleandoc(docstring).partition("\n\n")
    return " ".join(summary.split()), body


def documented_fields(model: type[BaseModel], names: Iterable[str]) -> dict[str, str]:
    """Return the description of the named fields of a model, by field name.

    A description is the one given to the field itself, or else the entry of
    the field in the ``Attributes:`` section of the class that declares it.

    Raises:
        ValueError: If a named field has neither.
    """
    described: dict[str, str] = {}
    for declaring in reversed(model.__mro__):
        own = vars(declaring).get("__doc__")
        if not own:
            continue
        for section in sections(own):
            if section.kind is DocstringSectionKind.attributes:
                described.update({entry.name: entry.description for entry in section.value})
    for name, field in model.model_fields.items():
        if field.description:
            described[name] = field.description
    wanted = list(names)
    missing = [name for name in wanted if name not in described]
    if missing:
        raise ValueError(
            f"{model.__module__}.{model.__qualname__} does not describe: {', '.join(missing)}"
        )
    return {name: described[name] for name in wanted}


def is_public_model(annotation: object) -> bool:
    """Tell whether a type is a pydantic model the Python reference has a page entry for."""
    return (
        isinstance(annotation, type)
        and issubclass(annotation, BaseModel)
        and annotation.__module__.startswith("belljar.")
        and not any(part.startswith("_") for part in annotation.__module__.split("."))
        and not annotation.__qualname__.startswith("_")
    )


def type_text(annotation: Any) -> str:
    """Describe a type hint as the JSON a client writes for it.

    A public pydantic model is named and linked to its entry in the Python
    reference.
    """
    origin = get_origin(annotation)
    arguments = get_args(annotation)
    if origin is Annotated:
        return type_text(arguments[0])
    if origin is Literal:
        return _alternatives(json.dumps(value) for value in arguments)
    if origin in (Union, types.UnionType):
        return _alternatives(type_text(argument) for argument in arguments)
    if origin in (list, set, frozenset):
        return f"list of {type_text(arguments[0])}"
    if origin is tuple:
        if len(arguments) == 2 and arguments[1] is Ellipsis:
            return f"list of {type_text(arguments[0])}"
        return "list of (" + ", ".join(type_text(argument) for argument in arguments) + ")"
    if origin is dict:
        return f"object of {type_text(arguments[1])} by {type_text(arguments[0])}"
    if annotation is Any:
        return "any"
    if annotation in _JSON_NAMES:
        return _JSON_NAMES[annotation]
    if is_public_model(annotation):
        return f"[{annotation.__name__}][{annotation.__module__}.{annotation.__qualname__}]"
    if isinstance(annotation, type) and issubclass(annotation, BaseModel):
        return "object"
    return getattr(annotation, "__name__", str(annotation))


def constraints(field: FieldInfo) -> str:
    """Describe the bounds a field sets on its value; empty when it sets none."""
    parts = [_bounds(constraint) for constraint in field.metadata]
    parts += [f"each {_bounds(constraint)}" for constraint in _inner_metadata(field.annotation)]
    return ", ".join(part for part in parts if part.removeprefix("each "))


def _bounds(constraint: object) -> str:
    parts = []
    for name, words in _BOUNDS:
        bound = getattr(constraint, name, None)
        if bound is not None:
            parts.append(f"{words} {bound:g}")
    for name, words in _LENGTHS:
        bound = getattr(constraint, name, None)
        if bound is not None:
            parts.append(f"{words} {bound} items")
    return ", ".join(parts)


def default_text(field: FieldInfo) -> str:
    """Describe the default of a field as JSON, or say that the field is required."""
    if field.is_required():
        return "required"
    value = field.get_default(call_default_factory=True)
    if isinstance(value, BaseModel):
        return "see its fields"
    if isinstance(value, Path):
        return code(_without_home(value))
    return code(json.dumps(_plain(value)))


def code(text: str) -> str:
    """Wrap text in a code span."""
    fence = "``" if "`" in text else "`"
    return f"{fence}{text}{fence}"


def table(headers: Sequence[str], rows: Iterable[Sequence[str]]) -> str:
    """Lay rows out as a Markdown table; each cell is put on one line."""
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    lines.extend("| " + " | ".join(_cell(cell) for cell in row) + " |" for row in rows)
    return "\n".join(lines) + "\n"


def _alternatives(texts: Iterable[str]) -> str:
    *first, last = dict.fromkeys(texts)
    return f"{', '.join(first)} or {last}" if first else last


def _inner_metadata(annotation: Any) -> list[Any]:
    """Return what `Annotated` hints inside a type hint carry, such as the bounds of an item."""
    if get_origin(annotation) is Annotated:
        hinted, *metadata = get_args(annotation)
        carried = [found for item in metadata for found in getattr(item, "metadata", [item])]
        return [*carried, *_inner_metadata(hinted)]
    return [found for argument in get_args(annotation) for found in _inner_metadata(argument)]


def _plain(value: Any) -> Any:
    if isinstance(value, Path):
        return _without_home(value)
    if isinstance(value, (tuple, list, set, frozenset)):
        return [_plain(item) for item in value]
    if isinstance(value, dict):
        return {str(key): _plain(item) for key, item in value.items()}
    return value


def _without_home(path: Path) -> str:
    """Write a path under the home of whoever builds the site with ``~`` in its place."""
    home = Path.home()
    return f"~/{path.relative_to(home).as_posix()}" if path.is_relative_to(home) else str(path)


def _cell(text: str) -> str:
    return " ".join(text.split()).replace("|", "\\|")
