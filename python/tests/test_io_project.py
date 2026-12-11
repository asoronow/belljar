"""The project folder: its file, its history, and what it takes for a step to count as done."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import pytest

from belljar.io.project import (
    FOLDERS,
    HISTORY_FILE,
    PROJECT_FILE,
    STEPS,
    Mismatch,
    Project,
    ProjectError,
    ProjectSettings,
)
from tests.project_images import write_folder, write_png

if TYPE_CHECKING:
    from pathlib import Path


def _history(folder: Path) -> list[dict]:
    return [json.loads(line) for line in (folder / HISTORY_FILE).read_text().splitlines()]


def _stems(project: Project) -> list[str]:
    return [section.stem for section in project.state.sections]


@pytest.fixture
def images(tmp_path: Path) -> Path:
    return write_folder(tmp_path / "raw", ["s10.png", "s2.png", "s1.png"])


@pytest.fixture
def project(tmp_path: Path, images: Path) -> Project:
    return Project.create(tmp_path / "project", images)


class TestCreate:
    def test_folders_and_files_of_a_new_project(self, project: Project) -> None:
        assert sorted(path.name for path in project.folder.iterdir()) == sorted(
            [*FOLDERS, PROJECT_FILE, HISTORY_FILE]
        )

    def test_sections_are_in_the_natural_order_of_their_names(self, project: Project) -> None:
        assert _stems(project) == ["s1", "s2", "s10"]

    def test_what_a_png_is_is_read_from_its_header(self, tmp_path: Path) -> None:
        image = write_png(tmp_path / "a.png", width=31, height=17)

        section = Project.create(tmp_path / "p", [image]).state.sections[0]

        assert (section.width, section.height) == (31, 17)
        assert (section.channels, section.bit_depth, section.planes) == (1, 8, 1)
        assert section.size_bytes == image.stat().st_size

    def test_settings_default_to_an_adult_brain_shown_whole(self, project: Project) -> None:
        assert project.state.settings == ProjectSettings(
            pixel_size_um=None, age="adult", image_type="auto", hemispheres="whole"
        )

    def test_settings_given_are_kept(self, tmp_path: Path, images: Path) -> None:
        settings = ProjectSettings(
            pixel_size_um=0.65,
            age="p11_17",
            image_type="brightfield",
            hemispheres="left",
        )

        Project.create(tmp_path / "p", images, settings=settings)

        assert Project.open(tmp_path / "p").state.settings == settings

    def test_creation_is_the_first_line_of_the_history(self, project: Project) -> None:
        (line,) = _history(project.folder)

        assert line["event"] == "created"
        assert line["sections"] == 3
        assert line["time"].endswith("+00:00")

    def test_folder_that_holds_a_project_is_refused(self, project: Project, images: Path) -> None:
        before = (project.folder / PROJECT_FILE).read_bytes()

        with pytest.raises(ProjectError, match="already holds a project"):
            Project.create(project.folder, images)

        assert (project.folder / PROJECT_FILE).read_bytes() == before

    def test_folder_without_images_is_refused(self, tmp_path: Path) -> None:
        (tmp_path / "raw").mkdir()
        (tmp_path / "raw" / "notes.txt").write_text("")

        with pytest.raises(ProjectError, match="holds no image"):
            Project.create(tmp_path / "p", tmp_path / "raw")


class TestOpen:
    def test_open_gives_the_state_that_was_written(self, project: Project) -> None:
        project.mark("sharpen", "s2", "done", {"seconds": 1.5})

        assert Project.open(project.folder).state == project.state

    def test_folder_without_a_project_is_refused(self, tmp_path: Path) -> None:
        with pytest.raises(ProjectError, match="holds no project"):
            Project.open(tmp_path)

    def test_newer_schema_version_is_refused_with_both_versions_named(
        self, project: Project
    ) -> None:
        path = project.folder / PROJECT_FILE
        written = json.loads(path.read_text())
        written["schema_version"] = 3
        written["layout"] = "something this code has never heard of"
        path.write_text(json.dumps(written))

        with pytest.raises(ProjectError, match="newer Belljar") as refused:
            Project.open(project.folder)

        assert "schema version 3" in str(refused.value)
        assert "up to schema version 2" in str(refused.value)

    def test_file_that_is_not_json_is_refused(self, project: Project) -> None:
        (project.folder / PROJECT_FILE).write_text("{")

        with pytest.raises(ProjectError, match="is not JSON"):
            Project.open(project.folder)


class TestMark:
    def test_done_step_is_recorded_with_its_summary(self, project: Project) -> None:
        project.mark("detect", "s2", "done", {"cells": 412, "channel": "green"})

        state = Project.open(project.folder).state.sections[1].steps["detect"]
        assert state.status == "done"
        assert state.summary == {"cells": 412, "channel": "green"}

    def test_marks_of_two_objects_on_one_folder_are_both_kept(self, project: Project) -> None:
        other = Project.open(project.folder)

        project.mark("align", "s1", "done")
        other.mark("align", "s2", "done")

        sections = Project.open(project.folder).state.sections
        assert [section.steps["align"].status for section in sections[:2]] == ["done", "done"]

    def test_failed_step_is_recorded(self, project: Project) -> None:
        project.mark("align", "s1", "failed", {"error": "no tissue found"})

        assert project.state.sections[0].steps["align"].status == "failed"
        assert project.step_counts()["align"] == {"pending": 2, "done": 0, "failed": 1}

    def test_pending_forgets_the_state_of_the_step(self, project: Project) -> None:
        project.mark("align", "s1", "done")
        project.mark("align", "s1", "pending")

        assert Project.open(project.folder).state.sections[0].steps == {}

    def test_each_mark_is_one_line_of_the_history(self, project: Project) -> None:
        project.mark("align", "s1", "done", {"overlap": 0.5})

        assert _history(project.folder)[-1] == {
            "time": _history(project.folder)[-1]["time"],
            "event": "step",
            "step": "align",
            "section": "s1",
            "status": "done",
            "summary": {"overlap": 0.5},
        }

    def test_unknown_step_or_section_is_refused(self, project: Project) -> None:
        with pytest.raises(ProjectError, match="no step 'polish'"):
            project.mark("polish", "s1", "done")  # type: ignore[arg-type]
        with pytest.raises(ProjectError, match="no section 's3'"):
            project.mark("align", "s3", "done")


class TestDone:
    def test_outputs_have_fixed_places_named_by_the_stem(self, project: Project) -> None:
        folder = project.folder

        assert [project.output_path(step, "s2") for step in STEPS] == [
            folder / "max" / "s2.tif",
            folder / "sharpened_detection" / "s2.tif",
            folder / "estimates" / "estimates.json",
            folder / "annotations" / "Annotation_s2.tif",
            folder / "detections" / "s2.json",
            folder / "counts" / "count_results.csv",
        ]

    def test_step_is_done_only_with_both_its_status_and_its_output(self, project: Project) -> None:
        output = project.output_path("sharpen", "s2")
        assert not project.is_done("sharpen", "s2")

        output.write_bytes(b"")
        assert not project.is_done("sharpen", "s2")

        project.mark("sharpen", "s2", "done")
        assert project.is_done("sharpen", "s2")

        output.unlink()
        assert not project.is_done("sharpen", "s2")


class TestOrder:
    def test_order_is_set_and_kept(self, project: Project) -> None:
        project.set_order(["s10", "s1", "s2"])

        assert _stems(Project.open(project.folder)) == ["s10", "s1", "s2"]
        assert _history(project.folder)[-1]["order"] == ["s10", "s1", "s2"]


class TestSettings:
    def test_settings_are_replaced_and_the_history_takes_what_changed(
        self, project: Project
    ) -> None:
        project.set_settings(ProjectSettings(pixel_size_um=0.65, hemispheres="left"))

        assert Project.open(project.folder).state.settings == ProjectSettings(
            pixel_size_um=0.65, hemispheres="left"
        )
        assert _history(project.folder)[-1]["changed"] == {
            "pixel_size_um": {"from": None, "to": 0.65},
            "hemispheres": {"from": "whole", "to": "left"},
        }


class TestCheck:
    def test_new_project_whose_images_are_there_has_no_mismatch(self, project: Project) -> None:
        assert project.check() == []

    def test_done_step_without_its_output_is_reported(self, project: Project) -> None:
        project.mark("sharpen", "s2", "done")

        assert project.check() == [
            Mismatch(
                "output_missing", "s2", "sharpen", project.output_path("sharpen", "s2")
            )
        ]

    def test_raw_image_that_is_gone_is_reported(self, project: Project, images: Path) -> None:
        (images / "s2.png").unlink()

        assert project.check() == [Mismatch("source_missing", "s2", None, images / "s2.png")]


def test_project_that_records_a_step_of_an_earlier_version_opens_without_it(
    tmp_path: Path,
) -> None:
    folder = Project.create(tmp_path / "brain", [write_png(tmp_path / "s1.png")]).folder
    file = folder / "project.json"
    state = json.loads(file.read_text(encoding="utf-8"))
    state["sections"][0]["steps"] = {
        "collate": {"status": "done", "summary": {}},
        "count": {"status": "done", "summary": {"assigned": 3}},
    }
    file.write_text(json.dumps(state), encoding="utf-8")

    (section,) = Project.open(folder).state.sections

    assert list(section.steps) == ["count"]
    assert section.steps["count"].summary == {"assigned": 3}
