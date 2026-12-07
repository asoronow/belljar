"""Files that are in their place whole or not at all."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from belljar.io.atomic import part_path, written_whole

if TYPE_CHECKING:
    from pathlib import Path


def _names(folder: Path) -> list[str]:
    return sorted(path.name for path in folder.iterdir())


def test_part_file_is_beside_its_place_under_the_name_and_part(tmp_path: Path) -> None:
    assert part_path(tmp_path / "s1.tif") == tmp_path / "s1.tif.part"


def test_file_is_in_place_once_the_block_has_ended(tmp_path: Path) -> None:
    path = tmp_path / "s1.json"

    with written_whole(path) as part:
        part.write_text("{}")
        assert _names(tmp_path) == ["s1.json.part"]

    assert _names(tmp_path) == ["s1.json"]
    assert path.read_text() == "{}"


def test_file_of_an_earlier_run_is_replaced(tmp_path: Path) -> None:
    path = tmp_path / "s1.json"
    path.write_text("of an earlier run")

    with written_whole(path) as part:
        part.write_text("{}")

    assert path.read_text() == "{}"


@pytest.mark.parametrize("raised", [OSError("no space left on device"), KeyboardInterrupt()])
def test_block_that_raises_leaves_no_part_file_and_the_file_as_it_was(
    tmp_path: Path, raised: BaseException
) -> None:
    path = tmp_path / "s1.json"
    path.write_text("of an earlier run")

    with pytest.raises(type(raised)), written_whole(path) as part:
        part.write_text("half of")
        raise raised

    assert _names(tmp_path) == ["s1.json"]
    assert path.read_text() == "of an earlier run"


def test_part_file_left_by_a_run_that_was_killed_is_written_over(tmp_path: Path) -> None:
    path = tmp_path / "s1.json"
    part_path(path).write_text("left by a run that was killed, and longer than what follows")

    with written_whole(path) as part:
        part.write_text("{}")

    assert _names(tmp_path) == ["s1.json"]
    assert path.read_text() == "{}"


def test_block_that_writes_nothing_is_an_error(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError), written_whole(tmp_path / "s1.json"):
        pass

    assert _names(tmp_path) == []
