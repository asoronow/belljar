"""How long a large project takes to open and to change.

Each time is the best of a few repeats, so that a pause of the machine in
one of them does not fail the test. The bounds are on what the code does:
encoding, writing and moving into place. The flush to the disk is left out,
since what it costs belongs to the disk and runs from under a millisecond to
tens of them; that the flushes are made is checked in ``test_io_project.py``.
"""

from __future__ import annotations

import os
import shutil
import time
from typing import TYPE_CHECKING

import pytest

from belljar.config import BelljarConfig
from belljar.io.project import (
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


def test_project_of_2000_sections_opens_in_under_a_fifth_of_a_second(large: Path) -> None:
    assert len(Project.open(large).state.sections) == SECTIONS

    assert _best(lambda: Project.open(large)) < OPEN_SECONDS


def test_first_mark_after_an_opening_takes_under_20_ms(large: Path) -> None:
    stems = iter(section.stem for section in Project.open(large).state.sections)
    times: list[float] = []

    for _ in range(REPEATS):
        project = Project.open(large)
        stem = next(stems)
        started = time.perf_counter()
        project.mark("align", stem, "failed", {"error": "no tissue found"})
        times.append(time.perf_counter() - started)

    assert min(times) < MARK_SECONDS
    assert Project.open(large).step_counts()["align"]["failed"] == REPEATS


def test_server_answers_the_opening_of_2000_sections_in_under_a_fifth_of_a_second(
    large: Path, tmp_path: Path
) -> None:
    # Opening a project writes the recent projects into the home of the server.
    with Client(BelljarServer(BelljarConfig(home_dir=tmp_path / "home"))) as client:

        def opened() -> None:
            assert len(client.call("project.open", {"folder": str(large)})["result"]["sections"])

        assert _best(opened) < OPEN_SECONDS


def test_marking_one_section_done_takes_under_20_ms(large: Path) -> None:
    project = Project.open(large)
    stems = iter(section.stem for section in project.state.sections)

    best = _best(lambda: project.mark("align", next(stems), "done", {"overlap": 0.93}))

    assert best < MARK_SECONDS
    assert Project.open(large).state == project.state


def test_marking_section_after_section_stays_under_20_ms_each(large: Path) -> None:
    project = Project.open(large)
    stems = [section.stem for section in project.state.sections[:200]]

    started = time.perf_counter()
    for stem in stems:
        project.mark("detect", stem, "failed", {"error": "no tissue found"})
    taken = time.perf_counter() - started

    assert taken < MARK_SECONDS * len(stems)
    assert Project.open(large).step_counts()["detect"]["failed"] == len(stems)
