"""Generate the server reference from the methods `belljar.server.BelljarServer` registers."""

from __future__ import annotations

import inspect
import tempfile
import types
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from griffe import DocstringSectionKind
from pydantic import BaseModel

from belljar import server
from belljar.config import BelljarConfig
from belljar.pipeline.steps import STEP_NAMES, params_model
from belljar_docs.markdown import (
    code,
    constraints,
    default_text,
    documented_fields,
    is_public_model,
    sections,
    summary_and_body,
    table,
    type_text,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

Kind = Literal["control", "job", "viewer"]

_ERROR_CODES = {
    "InvalidParams": server.INVALID_PARAMS,
    "StepCancelled": server.REQUEST_CANCELLED,
}


@dataclass(frozen=True)
class Method:
    """One JSON-RPC method of the server.

    Attributes:
        name: The name a request calls it by.
        kind: How the server runs it.
        handler: What the server registered for it.
    """

    name: str
    kind: Kind
    handler: Callable[[Any], Any]

    @property
    def described(self) -> types.FunctionType:
        """The function whose docstring describes the method.

        It is the handler, or the function of the module that a handler
        written as a lambda hands the request to.
        """
        function = inspect.unwrap(getattr(self.handler, "__func__", self.handler))
        if function.__name__ == "<lambda>":
            for name in function.__code__.co_names:
                target = function.__globals__.get(name)
                if inspect.isfunction(target):
                    return target
        return function

    @property
    def params(self) -> type[BaseModel] | None:
        """The model the params of a request are read with; None for a method that has none."""
        namespace, _, step = self.name.partition(".")
        if namespace == "pipeline" and step in STEP_NAMES:
            return params_model(step)
        called = [self.described]
        for _ in range(2):
            for function in called:
                for found in _globals_used(function):
                    if _is_params_model(found):
                        return found
            called = [
                found
                for function in called
                for found in _globals_used(function)
                if inspect.isfunction(found) and found.__module__ == function.__module__
            ]
        return None


class _Registry(server.BelljarServer):
    """A server that keeps the methods it registers, in order, with the kind of each."""

    def __init__(self, config: BelljarConfig) -> None:
        self.methods: list[Method] = []
        super().__init__(config)

    def register_control(self, method: str, handler: Callable[[Any], Any]) -> None:
        super().register_control(method, handler)
        self.methods.append(Method(method, "control", handler))

    def register_job(self, method: str, handler: Callable[[Any], Any]) -> None:
        super().register_job(method, handler)
        self.methods.append(Method(method, "job", handler))

    def register_view(self, method: str, handler: Callable[[Any], Any]) -> None:
        super().register_view(method, handler)
        self.methods.append(Method(method, "viewer", handler))


def methods() -> list[Method]:
    """List the methods a server registers, in the order it registers them."""
    with tempfile.TemporaryDirectory() as home:
        return _Registry(BelljarConfig(home_dir=Path(home))).methods


def render() -> str:
    """Return the Markdown of the server reference page.

    Raises:
        ValueError: If a method has no docstring, a field of its params has
            no description, or its docstring has a section the page has no
            place for.
    """
    summary, protocol = summary_and_body(server.__doc__ or "")
    parts = ["# Server methods\n", f"{summary}\n", "## Protocol\n", f"{protocol}\n"]
    namespaces: dict[str, list[Method]] = {}
    for method in methods():
        namespace = method.name.partition(".")[0] if "." in method.name else "general"
        namespaces.setdefault(namespace, []).append(method)
    for namespace, listed in namespaces.items():
        parts.append(f"## {namespace}\n")
        for method in listed:
            parts.extend(_rendered(method))
    return "\n".join(parts)


def _rendered(method: Method) -> Iterator[str]:
    docstring = method.described.__doc__
    if not docstring:
        raise ValueError(f"the handler of {method.name} has no docstring")
    text: list[str] = []
    params: list[str] = []
    result: list[str] = []
    errors: list[str] = []
    for section in sections(docstring):
        if section.kind is DocstringSectionKind.text:
            text.append(section.value)
        elif section.kind is DocstringSectionKind.parameters:
            params.extend(entry.description for entry in section.value)
        elif section.kind is DocstringSectionKind.returns:
            result.extend(entry.description for entry in section.value)
        elif section.kind is DocstringSectionKind.raises:
            errors.extend(
                _error(str(entry.annotation), entry.description) for entry in section.value
            )
        else:
            raise ValueError(f"{method.name}: no place for a {section.kind.value} section")

    yield f"### {method.name}\n"
    yield f"*{method.kind.capitalize()} method.*\n"
    yield "\n\n".join(text).replace(f" (``{method.name}``)", "", 1) + "\n"
    model = method.params
    if model is not None or params:
        yield "**Parameters**\n"
        yield from (f"{note}\n" for note in params)
    if model is not None:
        yield table(("Name", "Value", "Default", "Meaning"), _rows(model))
    if result:
        yield "**Result**\n"
        yield "\n\n".join(result) + "\n"
    if errors:
        yield "**Errors**\n"
        yield "\n".join(errors) + "\n"


def _rows(model: type[BaseModel], prefix: str = "") -> Iterator[tuple[str, str, str, str]]:
    meanings = documented_fields(model, model.model_fields)
    for name, field in model.model_fields.items():
        bounds = constraints(field)
        kind = type_text(field.annotation) + (f" ({bounds})" if bounds else "")
        yield (code(prefix + name), kind, default_text(field), meanings[name])
        if _is_model(field.annotation) and not is_public_model(field.annotation):
            yield from _rows(field.annotation, f"{prefix}{name}.")


def _error(raised: str, description: str) -> str:
    number = _ERROR_CODES.get(raised.rpartition(".")[2], server.INTERNAL_ERROR)
    first, *rest = description.splitlines()
    return "\n".join([f"- `{number}`: {first}", *(f"    {line}" if line else "" for line in rest)])


def _globals_used(function: types.FunctionType) -> Iterator[object]:
    """Yield what the names in the code of a function stand for in its module, in order."""
    codes = [function.__code__]
    while codes:
        current = codes.pop(0)
        for name in current.co_names:
            if name in function.__globals__:
                yield function.__globals__[name]
        codes.extend(const for const in current.co_consts if isinstance(const, types.CodeType))


def _is_model(annotation: object) -> bool:
    return isinstance(annotation, type) and issubclass(annotation, BaseModel)


def _is_params_model(found: object) -> bool:
    return _is_model(found) and getattr(found, "__name__", "").endswith("Params")
