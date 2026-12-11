"""Generate the command line reference from the argument parser of ``belljar``."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from typing import TYPE_CHECKING

from belljar import cli
from belljar_docs.markdown import code, table

if TYPE_CHECKING:
    from collections.abc import Iterator


@dataclass(frozen=True)
class Command:
    """One command of the command line, with the parser that reads its arguments.

    Attributes:
        words: The words that call it, ``("belljar", "atlas", "fetch")``.
        summary: What its parent's help says of it; the description of the
            program for the top-level command.
        parser: The parser of its options.
    """

    words: tuple[str, ...]
    summary: str
    parser: argparse.ArgumentParser


def commands() -> list[Command]:
    """List ``belljar`` and every command under it, in the order the parser declares them."""
    # The parser has no public constructor; this is the one `belljar.cli.parse_args` uses.
    parser = cli._build_parser()
    top = Command((parser.prog,), parser.description or "", parser)
    return [top, *_subcommands(top)]


def render() -> str:
    """Return the Markdown of the command line reference page."""
    listed = commands()
    parts = [
        "# Command line\n",
        f"{listed[0].summary}\n",
        "Every command is listed with its options. An option without a default is left out "
        "unless given.\n",
    ]
    for command in listed:
        parts.append(f"## {' '.join(command.words)}\n")
        if command is not listed[0]:
            parts.append(f"{command.summary}\n")
        usage = " ".join(command.parser.format_usage().removeprefix("usage: ").split())
        parts.append(f"```text\n{usage}\n```\n")
        rows = [_row(action) for action in _options(command.parser)]
        if rows:
            parts.append(table(("Option", "Value", "Default", "Meaning"), rows))
    return "\n".join(parts)


def _subcommands(parent: Command) -> Iterator[Command]:
    for action in parent.parser._actions:
        if not isinstance(action, argparse._SubParsersAction):
            continue
        summaries = {choice.dest: choice.help or "" for choice in action._choices_actions}
        for name, parser in action.choices.items():
            command = Command((*parent.words, name), summaries.get(name, ""), parser)
            yield command
            yield from _subcommands(command)


def _options(parser: argparse.ArgumentParser) -> list[argparse.Action]:
    skipped = (argparse._HelpAction, argparse._SubParsersAction)
    return [action for action in parser._actions if not isinstance(action, skipped)]


def _row(action: argparse.Action) -> tuple[str, str, str, str]:
    name = ", ".join(code(flag) for flag in action.option_strings) or code(action.dest)
    return (name, _value(action), _default(action), _help(action))


def _value(action: argparse.Action) -> str:
    if action.nargs == 0:
        return "flag"
    if action.choices is not None:
        return ", ".join(code(str(choice)) for choice in action.choices)
    if isinstance(action.metavar, str):
        return action.metavar.lower()
    kind = getattr(action.type, "__name__", "str")
    return {"Path": "path", "str": "text", "int": "integer", "float": "number"}.get(kind, kind)


def _default(action: argparse.Action) -> str:
    if action.required:
        return "required"
    if action.default is None or action.default is argparse.SUPPRESS or action.nargs == 0:
        return ""
    return code(str(action.default))


def _help(action: argparse.Action) -> str:
    text = action.help or ""
    return text % {"default": action.default, "prog": "belljar"} if "%(" in text else text
