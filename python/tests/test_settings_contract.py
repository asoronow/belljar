"""The answers of the settings methods as the desktop shell reads them.

What the server answers on a home without settings, after a change, to a
value out of its range and on a file it cannot make sense of is kept in a
file that the tests of the shell read too. A change to those answers fails
here until the file is written again, and the shell is then tested against
the new ones. Write it again by running this test with
``BELLJAR_WRITE_FIXTURES=1``.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from belljar.config import BelljarConfig
from belljar.io.user_settings import SETTINGS_FILE
from belljar.server import BelljarServer
from tests.server_client import Client

FIXTURE = Path(__file__).parents[2] / "shell" / "__tests__" / "fixtures" / "settings-contract.json"

# Where the file is depends on the run.
HOME = "<home>"


def _call(home: Path, method: str, params: Any = None) -> dict[str, Any]:
    """The answer of a server started anew on the home, with the home taken out of it."""
    with Client(BelljarServer(BelljarConfig(home_dir=home), user_settings=True)) as client:
        answer = client.call(method, params)
    answer.pop("id", None)
    answer.pop("jsonrpc", None)
    return json.loads(json.dumps(answer).replace(json.dumps(str(home))[1:-1], HOME))


def _contract(tmp_path: Path) -> dict[str, Any]:
    fresh = tmp_path / "fresh"
    changed = tmp_path / "changed"
    damaged = tmp_path / "damaged"
    damaged.mkdir()
    (damaged / SETTINGS_FILE).write_text("{not json", encoding="utf-8")
    return {
        "fresh": _call(fresh, "settings.get"),
        "set": _call(changed, "settings.set", {"values": {"detection": {"tile_size": 512}}}),
        "kept": _call(changed, "settings.get"),
        "reset": _call(changed, "settings.reset", {"keys": ["detection.tile_size"]}),
        "out_of_range": _call(
            fresh, "settings.set", {"values": {"detection": {"confidence_threshold": 1.5}}}
        ),
        "two_refused": _call(
            fresh,
            "settings.set",
            {"values": {"detection": {"tile_size": 2.5}, "align": {"torch_threads": 0}}},
        ),
        "no_such_setting": _call(fresh, "settings.reset", {"keys": ["detection.tile"]}),
        "problem_file": _call(damaged, "settings.get"),
        "set_over_problem": _call(
            damaged, "settings.set", {"values": {"detection": {"tile_size": 512}}}
        ),
    }


def test_answers_the_shell_reads_are_those_of_the_fixture(tmp_path: Path) -> None:
    contract = _contract(tmp_path)

    if os.environ.get("BELLJAR_WRITE_FIXTURES") == "1":
        FIXTURE.parent.mkdir(parents=True, exist_ok=True)
        FIXTURE.write_text(json.dumps(contract, indent=2) + "\n", encoding="utf-8")

    assert FIXTURE.is_file(), f"{FIXTURE} is missing; run with BELLJAR_WRITE_FIXTURES=1"
    assert json.loads(FIXTURE.read_text(encoding="utf-8")) == contract


def test_a_refusal_writes_nothing(tmp_path: Path) -> None:
    home = tmp_path / "home"

    answer = _call(home, "settings.set", {"values": {"detection": {"confidence_threshold": 1.5}}})

    assert answer["error"]["code"] == -32602
    assert not (home / SETTINGS_FILE).exists()
