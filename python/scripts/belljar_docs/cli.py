"""Generate the command line reference from the argument parser of ``belljar``."""

from __future__ import annotations

from belljar_docs.commands import Option, commands
from belljar_docs.markdown import code, table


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
        parts.append(f"```text\n{command.usage}\n```\n")
        rows = [_row(option) for option in command.options]
        if rows:
            parts.append(table(("Option", "Value", "Default", "Meaning"), rows))
    return "\n".join(parts)


def _row(option: Option) -> tuple[str, str, str, str]:
    name = ", ".join(code(flag) for flag in option.flags)
    value = option.value
    if option.choices and value != "flag":
        value = ", ".join(code(choice) for choice in option.choices)
    if option.required:
        default = "required"
    else:
        default = "" if option.default is None else code(option.default)
    return (name, value, default, option.help)
