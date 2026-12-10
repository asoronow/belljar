"""How long a large project takes to open and to change, and what a change costs.

What keeps a change fast is counted, and holds on any machine: a mark reads
the project file not at all, encodes the one section it changed, writes the
file once and appends one line to the history.

The times are bounds on what the code does: encoding, writing and moving into
place. An opening is to take a fifth of a second and a mark 20 ms, on a
machine that does nothing else; a test fails at ``SLOW_MACHINE`` times that,
which a shared runner with a slow disk stays under and code that reads or
encodes the whole project on every mark does not. Each time but the one over
many marks is the best of a few repeats, so that a pause of the machine in
one of them does not fail the test. The flush to the disk is left out, since
what it costs belongs to the disk and runs from under a millisecond to tens
of them; that the flushes are made is checked in ``test_io_project.py``.
"""

from __future__ import annotations

import os
import shutil
import time
from typing import TYPE_CHECKING

import pytest

from belljar.config import BelljarConfig
from belljar.io import project as project_module
from belljar.io.project import (
    HISTORY_FILE,
    PROJECT_FILE,
    STEPS,
    Project,
    ProjectFile,
    Section,
    StepState,
)
from belljar.server import BelljarServer
from tests.server_client import Client

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

SECTIONS = 2000
OPEN_SECONDS = 0.2
MARK_SECONDS = 0.02
SLOW_MACHINE = 5
REPEATS = 5


def _best(action: Callable[[], object], repeats: int = REPEATS) -> float:
    times: list[float] = []
    for _ in range(repeats):
        started = time.perf_counter()
        action()
        times.append(time.perf_counter() - started)
    return min(times)


@pytest.fixture(autouse=True)
def no_flush_to_the_disk(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(os, "fsync", lambda descriptor: None)


@pytest.fixture(scope="module")
def written(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A project of 2,000 sections with every step done, the largest its file gets.

    No test changes it: each takes a copy.
    """
    folder = tmp_path_factory.mktemp("written")
    sections = [
        Section(
            stem=f"mouse7_slide{index // 6:03d}_section{index:04d}",
            source=f"/data/histology/cohort-3/mouse7/slide{index // 6:03d}/section{index:04d}.tif",
            width=24000,
            height=18000,
            channels=3,
            bit_depth=16,
            planes=1,
            size_bytes=2_592_000_000,
            steps={
                step: StepState(status="done", summary={"seconds": 41.5, "cells": 1873})
                for step in STEPS
            },
        )
        for index in range(SECTIONS)
    ]
    state = ProjectFile(name="large", created="2026-01-01T00:00:00+00:00", sections=sections)
    Project(folder, state)._save()
    return folder


@pytest.fixture
def large(written: Path, tmp_path: Path) -> Path:
    """A copy of the large project that the test may change."""
    shutil.copy(written / PROJECT_FILE, tmp_path / PROJECT_FILE)
    return tmp_path


def test_project_of_2000_sections_opens_in_time(large: Path) -> None:
    assert len(Project.open(large).state.sections) == SECTIONS

    assert _best(lambda: Project.open(large)) < OPEN_SECONDS * SLOW_MACHINE


def test_first_mark_after_an_opening_is_made_in_time(large: Path) -> None:
    stems = iter(section.stem for section in Project.open(large).state.sections)
    times: list[float] = []

    for _ in range(REPEATS):
        project = Project.open(large)
        stem = next(stems)
        started = time.perf_counter()
        project.mark("align", stem, "failed", {"error": "no tissue found"})
        times.append(time.perf_counter() - started)

    assert min(times) < MARK_SECONDS * SLOW_MACHINE
    assert Project.open(large).step_counts()["align"]["failed"] == REPEATS


def test_server_answers_the_opening_of_2000_sections_in_time(large: Path, tmp_path: Path) -> None:
    # Opening a project writes the recent projects into the home of the server.
    with Client(BelljarServer(BelljarConfig(home_dir=tmp_path / "home"))) as client:

        def opened() -> None:
            assert len(client.call("project.open", {"folder": str(large)})["result"]["sections"])

        assert _best(opened) < OPEN_SECONDS * SLOW_MACHINE


def test_marking_one_section_done_is_made_in_time(large: Path) -> None:
    project = Project.open(large)
    stems = iter(section.stem for section in project.state.sections)

    best = _best(lambda: project.mark("align", next(stems), "done", {"overlap": 0.93}))

    assert best < MARK_SECONDS * SLOW_MACHINE
    assert Project.open(large).state == project.state


def test_marking_section_after_section_stays_in_time(large: Path) -> None:
    project = Project.open(large)
    stems = [section.stem for section in project.state.sections[:200]]

    started = time.perf_counter()
    for stem in stems:
        project.mark("detect", stem, "failed", {"error": "no tissue found"})
    taken = time.perf_counter() - started

    assert taken < MARK_SECONDS * SLOW_MACHINE * len(stems)
    assert Project.open(large).step_counts()["detect"]["failed"] == len(stems)


def test_mark_writes_the_file_once_and_encodes_the_one_section_it_changed(
    large: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project = Project.open(large)
    stems = [section.stem for section in project.state.sections[:50]]
    project.mark("detect", stems[0], "failed", {"error": "no tissue found"})
    written: list[int] = []
    flushed: list[int] = []
    encoded: list[str] = []
    loads: list[Path] = []
    write_durably = project_module.write_durably
    load = project_module._load
    encode = Section.model_dump_json

    def counting_write(path: Path, content: bytes) -> object:
        written.append(len(content))
        return write_durably(path, content)

    def counting_load(folder: Path) -> object:
        loads.append(folder)
        return load(folder)

    def counting_encode(section: Section) -> str:
        encoded.append(section.stem)
        return encode(section)

    monkeypatch.setattr(project_module, "write_durably", counting_write)
    monkeypatch.setattr(project_module, "_load", counting_load)
    monkeypatch.setattr(Section, "model_dump_json", counting_encode)
    monkeypatch.setattr(os, "fsync", flushed.append)
    history_before = (large / HISTORY_FILE).stat().st_size

    for stem in stems[1:]:
        project.mark("detect", stem, "failed", {"error": "no tissue found"})

    marks = len(stems) - 1
    size = (large / PROJECT_FILE).stat().st_size
    assert loads == []
    assert encoded == stems[1:]
    assert len(written) == marks and max(written) == size
    assert len(flushed) <= 3 * marks
    assert (large / HISTORY_FILE).stat().st_size - history_before < 512 * marks
    assert Project.open(large).step_counts()["detect"]["failed"] == len(stems)
