"""What the modules of the package import, read from their source without running any of it."""

from __future__ import annotations

import ast
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

SOURCE = Path(__file__).resolve().parents[1] / "src"
PACKAGE = "belljar"

_MODULE_NAME = re.compile(rf"{PACKAGE}(\.[A-Za-z_][A-Za-z0-9_]*)+")


@dataclass
class ModuleImports:
    """The imports and the calls of one module, wherever in it they stand.

    Attributes:
        name: Dotted name of the module.
        internal: The modules of the package it imports, at the top, inside a
            function or by a name it holds as a string.
        external: Dotted name of every other module it imports, and of what
            it imports from one: ``from matplotlib import pyplot`` is here as
            ``matplotlib.pyplot`` and as ``matplotlib``.
        calls: Dotted name of everything it calls by a name with a dot in it,
            as written: ``plt.show``, ``cv2.imshow``.
    """

    name: str
    internal: set[str] = field(default_factory=set)
    external: set[str] = field(default_factory=set)
    calls: set[str] = field(default_factory=set)

    @property
    def third_party(self) -> set[str]:
        """The first names of the external imports that are not of the standard library."""
        return {name.split(".")[0] for name in self.external} - sys.stdlib_module_names


def module_path(name: str, source: Path = SOURCE) -> Path | None:
    """The file of a module of the package, or None when the name is not one."""
    base = source.joinpath(*name.split("."))
    for candidate in (base.with_suffix(".py"), base / "__init__.py"):
        if candidate.is_file():
            return candidate
    return None


def read_module(name: str, source: Path = SOURCE) -> ModuleImports:
    """Read the imports and calls of a module of the package from its file."""
    path = module_path(name, source)
    assert path is not None, name
    package = name if path.name == "__init__.py" else name.rpartition(".")[0]
    return read_source(name, path.read_text(encoding="utf-8"), package, source)


def read_source(name: str, text: str, package: str, source: Path = SOURCE) -> ModuleImports:
    """Read the imports and calls of a module from its text.

    Args:
        name: Dotted name of the module.
        text: Its source.
        package: The package relative imports are taken from.
        source: The folder the package is in.
    """
    found = ModuleImports(name)

    def imported(module: str) -> None:
        if module.split(".")[0] != PACKAGE:
            found.external.add(module)
            return
        # ``from belljar.io import project`` names a module, ``from belljar.io.project import
        # Project`` a name inside one: the longest name that is a module is the import.
        parts = module.split(".")
        while parts and module_path(".".join(parts), source) is None:
            parts.pop()
        if parts:
            found.internal.add(".".join(parts))

    for node in ast.walk(ast.parse(text)):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported(alias.name)
        elif isinstance(node, ast.ImportFrom):
            origin = node.module or ""
            if node.level:
                above = package.split(".")[: len(package.split(".")) - (node.level - 1)]
                origin = ".".join([*above, origin] if origin else above)
            imported(origin)
            for alias in node.names:
                imported(f"{origin}.{alias.name}")
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            if _MODULE_NAME.fullmatch(node.value) and module_path(node.value, source):
                found.internal.add(node.value)
        elif isinstance(node, ast.Call):
            called = _dotted(node.func)
            if called is not None and "." in called:
                found.calls.add(called)
    found.internal.discard(name)
    return found


def reachable(roots: list[str], source: Path = SOURCE) -> dict[str, ModuleImports]:
    """Every module of the package that importing the roots can lead to, by its name.

    A module brings in the packages above it, as importing it does.
    """
    seen: dict[str, ModuleImports] = {}
    waiting = list(roots)
    while waiting:
        name = waiting.pop()
        if name in seen:
            continue
        seen[name] = read_module(name, source)
        waiting.extend(seen[name].internal)
        if "." in name:
            waiting.append(name.rpartition(".")[0])
    return seen


def every_module(source: Path = SOURCE) -> dict[str, ModuleImports]:
    """Every module of the package, by its name."""
    modules: dict[str, ModuleImports] = {}
    for path in sorted((source / PACKAGE).rglob("*.py")):
        parts = path.relative_to(source).with_suffix("").parts
        name = ".".join(parts[:-1] if parts[-1] == "__init__" else parts)
        modules[name] = read_module(name, source)
    return modules


def _dotted(node: ast.expr) -> str | None:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        above = _dotted(node.value)
        return None if above is None else f"{above}.{node.attr}"
    return None
