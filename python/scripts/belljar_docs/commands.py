"""Read the commands of ``belljar`` and their options from its argument parser.

Nothing here needs the packages of the documentation site, so the reference
the app shows is written from the same reading as the page of the site.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from typing import TYPE_CHECKING

from belljar import cli

if TYPE_CHECKING:
    from collections.abc import Iterator


@dataclass(frozen=True)
class Option:
    """One option or argument of a command.

    Attributes:
        flags: The spellings that give it, ``("--input-dir",)``; the name of
            the argument when it is given by position.
        value: The kind of value it takes, ``flag`` for one that takes none.
        choices: The values it accepts, when it accepts only some.
        default: The value used when it is left out; None when there is none
            to tell.
        required: Whether the command refuses to run without it.
        help: What it does.
    """

    flags: tuple[str, ...]
    value: str
    choices: tuple[str, ...]
    default: str | None
    required: bool
    help: str


@dataclass(frozen=True)
class Command:
    """One command of the command line.

    Attributes:
        words: The words that call it, ``("belljar", "atlas", "fetch")``.
        summary: What its parent's help says of it; the description of the
            program for the top-level command.
        usage: How it is called, on one line.
        options: Its options, in the order the parser declares them.
    """

    words: tuple[str, ...]
    summary: str
    usage: str
    options: tuple[Option, ...]


def commands() -> list[Command]:
    """List ``belljar`` and every command under it, in the order the parser declares them."""
    # The parser has no public constructor; this is the one `belljar.cli.parse_args` uses.
    parser = cli._build_parser()
    return list(_walk((parser.prog,), parser.description or "", parser))


def as_json() -> dict[str, object]:
    """Return the commands as plain values, for the reference the app shows."""
    return {
        "commands": [
            {
                "name": " ".join(command.words),
                "summary": command.summary,
                "usage": command.usage,
                "options": [
                    {
                        "flags": list(option.flags),
                        "value": option.value,
                        "choices": list(option.choices),
                        "default": option.default,
                        "required": option.required,
                        "help": option.help,
                    }
                    for option in command.options
                ],
            }
            for command in commands()
        ]
    }


def _walk(
    words: tuple[str, ...], summary: str, parser: argparse.ArgumentParser
) -> Iterator[Command]:
    usage = " ".join(parser.format_usage().removeprefix("usage: ").split())
    skipped = (argparse._HelpAction, argparse._SubParsersAction)
    options = tuple(
        _option(action) for action in parser._actions if not isinstance(action, skipped)
    )
    yield Command(words, summary, usage, options)
    for action in parser._actions:
        if not isinstance(action, argparse._SubParsersAction):
            continue
        summaries = {choice.dest: choice.help or "" for choice in action._choices_actions}
        for name, child in action.choices.items():
            yield from _walk((*words, name), summaries.get(name, ""), child)


def _option(action: argparse.Action) -> Option:
    return Option(
        flags=tuple(action.option_strings) or (action.dest,),
        value=_value(action),
        choices=tuple(str(choice) for choice in action.choices or ()),
        default=_default(action),
        required=action.required,
        help=_help(action),
    )


def _value(action: argparse.Action) -> str:
    if action.nargs == 0:
        return "flag"
    if isinstance(action.metavar, str):
        return action.metavar.lower()
    kind = getattr(action.type, "__name__", "str")
    return {"Path": "path", "str": "text", "int": "integer", "float": "number"}.get(kind, kind)


def _default(action: argparse.Action) -> str | None:
    if action.default is None or action.default is argparse.SUPPRESS or action.nargs == 0:
        return None
    return str(action.default)


def _help(action: argparse.Action) -> str:
    text = action.help or ""
    return text % {"default": action.default, "prog": "belljar"} if "%(" in text else text
