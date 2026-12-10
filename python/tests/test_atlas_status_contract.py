"""The age ranges of ``atlas.status`` as the desktop shell reads them.

What the server tells of every age range on a machine that has no atlas is
kept in a file that the tests of the shell read too. A change to it fails
here until the file is written again, and the shell is then tested against
the new answer. Write it again by running this test with
``BELLJAR_WRITE_FIXTURES=1``.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import TYPE_CHECKING, Any

from belljar.atlas import brainglobe_files
from belljar.config import BelljarConfig
from belljar.server import BelljarServer
from tests.server_client import Client

if TYPE_CHECKING:
    import pytest

FIXTURE = Path(__file__).parents[2] / "shell" / "__tests__" / "fixtures" / "atlas-contract.json"


def _age_ranges(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    # The atlases BrainGlobe keeps on the machine of the test are not those of the fixture.
    monkeypatch.setattr(brainglobe_files, "brainglobe_directory", lambda: tmp_path / "brainglobe")
    server = BelljarServer(BelljarConfig(home_dir=tmp_path / "home"))
    with Client(server) as client:
        return client.call("atlas.status")["result"]["age_ranges"]


def test_age_ranges_the_shell_reads_are_those_of_the_fixture(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    contract = {"age_ranges": _age_ranges(tmp_path, monkeypatch)}

    if os.environ.get("BELLJAR_WRITE_FIXTURES") == "1":
        FIXTURE.parent.mkdir(parents=True, exist_ok=True)
        FIXTURE.write_text(json.dumps(contract, indent=2) + "\n", encoding="utf-8")

    assert FIXTURE.is_file(), f"{FIXTURE} is missing; run with BELLJAR_WRITE_FIXTURES=1"
    assert json.loads(FIXTURE.read_text(encoding="utf-8")) == contract


def test_no_atlas_is_on_a_machine_without_any(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert not any(status["on_disk"] for status in _age_ranges(tmp_path, monkeypatch))
