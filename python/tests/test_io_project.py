"""The project folder: its file, its history, and what it takes for a step to count as done."""

from __future__ import annotations

import errno
import json
import os
import stat
import threading
import warnings
from pathlib import Path
from typing import Any, get_args

import numpy as np
import pytest
import tifffile
from PIL import Image
from PIL.PngImagePlugin import PngImageFile

from belljar.io import atomic
from belljar.io import project as project_module
from belljar.io.project import (
    FOLDERS,
    HISTORY_FILE,
    PROJECT_FILE,
    STEPS,
    AgeRange,
    Mismatch,
    Project,
    ProjectError,
    ProjectFile,
    ProjectSettings,
    Section,
    StepName,
    natural_key,
    project_lock,
)
from belljar.pipeline.progress import NoProgress, StepCancelled
from tests.progress_recording import RecordingProgress, Report
from tests.project_images import write_folder, write_png, write_png_header, write_tiff


def _history(folder: Path) -> list[dict]:
    return [json.loads(line) for line in (folder / HISTORY_FILE).read_text().splitlines()]


def _names(folder: Path) -> list[str]:
    return sorted(path.name for path in folder.iterdir())


def _stems(project: Project) -> list[str]:
    return [section.stem for section in project.state.sections]


@pytest.fixture
def images(tmp_path: Path) -> Path:
    return write_folder(tmp_path / "raw", ["s10.png", "s2.png", "s1.png"])


@pytest.fixture
def project(tmp_path: Path, images: Path) -> Project:
    return Project.create(tmp_path / "project", images)


class TestNaturalOrder:
    def test_numbers_in_names_sort_as_numbers(self) -> None:
        names = ["s10.tif", "s2.tif", "S1.tif", "s1_b.tif", "s01.tif"]

        assert sorted(names, key=natural_key) == [
            "S1.tif",
            "s01.tif",
            "s1_b.tif",
            "s2.tif",
            "s10.tif",
        ]

    def test_name_that_starts_with_a_number_sorts_with_one_that_does_not(self) -> None:
        assert sorted(["b.png", "10.png", "9.png"], key=natural_key) == [
            "9.png",
            "10.png",
            "b.png",
        ]


class TestCreate:
    def test_folders_and_files_of_a_new_project(self, project: Project) -> None:
        assert sorted(path.name for path in project.folder.iterdir()) == sorted(
            [*FOLDERS, PROJECT_FILE, HISTORY_FILE]
        )

    def test_sections_are_in_the_natural_order_of_their_names(self, project: Project) -> None:
        assert _stems(project) == ["s1", "s2", "s10"]

    def test_images_given_one_by_one_are_put_in_natural_order_too(
        self, tmp_path: Path, images: Path
    ) -> None:
        created = Project.create(tmp_path / "p", [images / "s10.png", images / "s2.png"])

        assert _stems(created) == ["s2", "s10"]

    def test_raw_images_stay_where_they_are_and_their_paths_are_recorded(
        self, project: Project, images: Path
    ) -> None:
        assert [section.source for section in project.state.sections] == [
            str(images / name) for name in ("s1.png", "s2.png", "s10.png")
        ]
        assert sorted(path.name for path in images.iterdir()) == ["s1.png", "s10.png", "s2.png"]

    def test_relative_path_of_an_image_is_recorded_absolute(
        self, tmp_path: Path, images: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.chdir(images)

        created = Project.create(tmp_path / "p", [Path("s1.png")])

        assert created.state.sections[0].source == str(Path.cwd() / "s1.png")

    def test_what_a_png_is_is_read_from_its_header(self, tmp_path: Path) -> None:
        image = write_png(tmp_path / "a.png", width=31, height=17)

        section = Project.create(tmp_path / "p", [image]).state.sections[0]

        assert (section.width, section.height) == (31, 17)
        assert (section.channels, section.bit_depth, section.planes) == (1, 8, 1)
        assert section.size_bytes == image.stat().st_size

    def test_what_a_tiff_is_is_read_from_its_header(self, tmp_path: Path) -> None:
        image = write_tiff(tmp_path / "a.ome.tif", width=31, height=17, planes=4, channels=3)

        section = Project.create(tmp_path / "p", [image]).state.sections[0]

        assert section.stem == "a"
        assert (section.width, section.height) == (31, 17)
        assert (section.channels, section.bit_depth, section.planes) == (3, 16, 1)

    def test_name_is_that_of_the_folder_unless_one_is_given(
        self, tmp_path: Path, images: Path
    ) -> None:
        assert Project.create(tmp_path / "cohort 3", images).state.name == "cohort 3"
        assert Project.create(tmp_path / "p", images, name="Pilot").state.name == "Pilot"

    @pytest.mark.parametrize(("earlier", "now"), [("both", "whole"), ("one", "left")])
    def test_hemispheres_as_an_earlier_project_states_them_mean_what_they_meant(
        self, earlier: str, now: str
    ) -> None:
        assert ProjectSettings.model_validate({"hemispheres": earlier}).hemispheres == now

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

    def test_images_that_would_share_their_outputs_are_refused(self, tmp_path: Path) -> None:
        images = write_folder(tmp_path / "raw", ["s1.png", "s1.ch2.png"])

        with pytest.raises(ProjectError, match=r"share their outputs: s1\.ch2\.png, s1\.png$"):
            Project.create(tmp_path / "p", images)

        assert not (tmp_path / "p").exists()

    @pytest.mark.parametrize(
        ("first", "second"),
        [
            ("S1.png", "s1.png"),
            ("caf\u00e9.png", "cafe\u0301.png"),
            ("Stra\u00dfe.png", "STRASSE.png"),
        ],
    )
    def test_images_whose_stems_differ_in_case_or_in_the_spelling_of_an_accent_are_refused(
        self, tmp_path: Path, first: str, second: str
    ) -> None:
        images = [
            write_png(write_folder(tmp_path / "a", []) / first),
            write_png(write_folder(tmp_path / "b", []) / second),
        ]

        with pytest.raises(ProjectError, match="share their outputs"):
            Project.create(tmp_path / "p", images)

        assert not (tmp_path / "p").exists()

    def test_folder_without_images_is_refused(self, tmp_path: Path) -> None:
        (tmp_path / "raw").mkdir()
        (tmp_path / "raw" / "notes.txt").write_text("")

        with pytest.raises(ProjectError, match="holds no image"):
            Project.create(tmp_path / "p", tmp_path / "raw")

    def test_folder_of_images_that_is_not_there_is_refused(self, tmp_path: Path) -> None:
        with pytest.raises(ProjectError, match="does not exist"):
            Project.create(tmp_path / "p", tmp_path / "nowhere")

    def test_folder_of_images_that_cannot_be_listed_is_refused(
        self, tmp_path: Path, images: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def refuse(self: Path) -> None:
            raise PermissionError(errno.EACCES, "Permission denied", str(self))

        monkeypatch.setattr(Path, "iterdir", refuse)

        with pytest.raises(ProjectError, match="cannot be listed.*Permission denied"):
            Project.create(tmp_path / "p", images)

    def test_folder_of_the_project_that_is_a_file_is_refused_and_kept(
        self, tmp_path: Path, images: Path
    ) -> None:
        (tmp_path / "p").write_text("mine")

        with pytest.raises(ProjectError, match="p is not a folder"):
            Project.create(tmp_path / "p", images)
        with pytest.raises(ProjectError, match="p is not a folder"):
            Project.create(tmp_path / "p" / "deeper", images)

        assert (tmp_path / "p").read_text() == "mine"

    def test_empty_list_of_images_is_refused(self, tmp_path: Path) -> None:
        with pytest.raises(ProjectError, match="no image was given"):
            Project.create(tmp_path / "p", [])

    def test_file_that_is_no_image_is_refused(self, tmp_path: Path) -> None:
        with pytest.raises(ProjectError, match="notes.txt"):
            Project.create(tmp_path / "p", [tmp_path / "notes.txt"])

    def test_image_that_cannot_be_read_is_refused_by_name(self, tmp_path: Path) -> None:
        (tmp_path / "broken.png").write_bytes(b"not a png")

        with pytest.raises(ProjectError, match="broken.png cannot be read as an image"):
            Project.create(tmp_path / "p", [tmp_path / "broken.png"])

        assert not (tmp_path / "p").exists()

    def test_image_that_is_not_there_is_refused_by_name(self, tmp_path: Path) -> None:
        with pytest.raises(ProjectError, match="gone.tif cannot be read as an image"):
            Project.create(tmp_path / "p", [tmp_path / "gone.tif"])


class TestImageHeaders:
    def test_image_of_more_pixels_than_pillow_decodes_is_taken_by_its_header(
        self, tmp_path: Path
    ) -> None:
        image = write_png_header(tmp_path / "whole_slide.png", 100_000, 80_000)
        limit = Image.MAX_IMAGE_PIXELS
        with pytest.raises(Image.DecompressionBombError):
            Image.open(image)

        section = Project.create(tmp_path / "p", [image]).state.sections[0]

        assert (section.width, section.height) == (100_000, 80_000)
        assert limit == Image.MAX_IMAGE_PIXELS

    def test_reading_a_large_image_warns_of_nothing(self, tmp_path: Path) -> None:
        image = write_png_header(tmp_path / "large.png", 12_000, 10_000)

        with warnings.catch_warnings():
            warnings.simplefilter("error")
            section = Project.create(tmp_path / "p", [image]).state.sections[0]

        assert (section.width, section.height) == (12_000, 10_000)

    @pytest.mark.parametrize("kept", [3, 6, 40])
    def test_tiff_cut_short_is_refused_by_name(self, tmp_path: Path, kept: int) -> None:
        whole = write_tiff(tmp_path / "whole.tif").read_bytes()
        (tmp_path / "cut.tif").write_bytes(whole[:kept])

        with pytest.raises(ProjectError, match="cut.tif cannot be read as an image"):
            Project.create(tmp_path / "p", [tmp_path / "cut.tif"])

        assert not (tmp_path / "p").exists()

    def test_png_cut_short_is_refused_by_name(self, tmp_path: Path) -> None:
        whole = write_png(tmp_path / "whole.png").read_bytes()
        (tmp_path / "cut.png").write_bytes(whole[:20])

        with pytest.raises(ProjectError, match="cut.png cannot be read as an image"):
            Project.create(tmp_path / "p", [tmp_path / "cut.png"])

    def test_whatever_the_reader_of_an_image_raises_names_the_file(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def fail(source: Path) -> None:
            raise ZeroDivisionError

        monkeypatch.setattr(project_module, "_tiff_header", fail)
        image = write_tiff(tmp_path / "a.tif")

        with pytest.raises(ProjectError, match="a.tif cannot be read as an image: ZeroDivision"):
            Project.create(tmp_path / "p", [image])

    @pytest.mark.parametrize("stopped", [StepCancelled, KeyboardInterrupt])
    def test_stop_that_arrives_while_an_image_is_read_is_not_taken_for_a_bad_image(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stopped: type[BaseException]
    ) -> None:
        def stop(source: Path) -> None:
            raise stopped

        monkeypatch.setattr(project_module, "_tiff_header", stop)
        image = write_tiff(tmp_path / "a.tif")

        with pytest.raises(stopped):
            Project.create(tmp_path / "p", [image])

    def test_image_whose_name_starts_with_a_dot_is_refused_by_name(self, tmp_path: Path) -> None:
        image = write_tiff(tmp_path / ".a.tif")

        with pytest.raises(ProjectError, match=r"\.a\.tif cannot be a section: stem"):
            Project.create(tmp_path / "p", [image])

    @pytest.mark.parametrize(
        ("mode", "bits"),
        [("1", 1), ("L", 8), ("RGB", 8), ("RGBA", 8), ("I;16", 16), ("I", 32), ("F", 32)],
    )
    def test_bit_depth_follows_the_mode_pillow_gives_the_image(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str, bits: int
    ) -> None:
        image = write_png(tmp_path / "a.png")
        monkeypatch.setattr(PngImageFile, "mode", mode, raising=False)

        assert Project.create(tmp_path / "p", [image]).state.sections[0].bit_depth == bits

    def test_bit_depth_of_a_mode_that_is_not_listed_is_none(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        image = write_png(tmp_path / "a.png")
        monkeypatch.setattr(project_module, "_PILLOW_BITS", {"RGB": 8})

        created = Project.create(tmp_path / "p", [image])

        assert created.state.sections[0].bit_depth is None
        assert Project.open(tmp_path / "p").state.sections[0].bit_depth is None

    def test_bit_depth_of_real_images_of_one_and_sixteen_bits(self, tmp_path: Path) -> None:
        Image.fromarray(np.zeros((4, 5), dtype=bool)).save(tmp_path / "mask.png")
        Image.fromarray(np.zeros((4, 5), dtype=np.uint16)).save(tmp_path / "deep.png")
        Image.fromarray(np.zeros((4, 5, 3), dtype=np.uint8)).save(tmp_path / "colour.jpg")

        created = Project.create(tmp_path / "p", tmp_path)

        assert {
            section.stem: (section.channels, section.bit_depth)
            for section in created.state.sections
        } == {"mask": (1, 1), "deep": (1, 16), "colour": (3, 8)}

    def test_tiff_of_floats_has_32_bits(self, tmp_path: Path) -> None:
        tifffile.imwrite(tmp_path / "a.tif", np.zeros((4, 5), dtype=np.float32))

        created = Project.create(tmp_path / "p", [tmp_path / "a.tif"])

        assert created.state.sections[0].bit_depth == 32

    def test_file_named_as_a_png_that_is_none_is_refused(self, tmp_path: Path) -> None:
        write_tiff(tmp_path / "a.tif").rename(tmp_path / "a.png")

        with pytest.raises(ProjectError, match="neither a PNG nor a JPEG"):
            Project.create(tmp_path / "p", [tmp_path / "a.png"])


class TestCreateProgress:
    def test_each_image_is_reported_before_it_is_read(self, tmp_path: Path, images: Path) -> None:
        progress = RecordingProgress()

        Project.create(tmp_path / "p", images, progress=progress)

        assert progress.reports == [
            Report(0, 3, "Reading s1.png", "s1"),
            Report(1, 3, "Reading s2.png", "s2"),
            Report(2, 3, "Reading s10.png", "s10"),
            Report(3, 3, "Project created"),
        ]

    def test_cancelled_creation_stops_before_the_next_image_and_makes_nothing(
        self, tmp_path: Path, images: Path
    ) -> None:
        progress = RecordingProgress(cancel_at="s2")

        with pytest.raises(StepCancelled):
            Project.create(tmp_path / "deep" / "p", images, progress=progress)

        assert progress.sections == ["s1", "s2"]
        assert not (tmp_path / "deep").exists()

    def test_creation_cancelled_during_its_last_image_makes_nothing(
        self, tmp_path: Path, images: Path
    ) -> None:
        with pytest.raises(StepCancelled):
            Project.create(tmp_path / "p", images, progress=RecordingProgress(cancel_at="s10"))

        assert not (tmp_path / "p").exists()

    def test_cancelled_creation_leaves_a_folder_that_was_there_as_it_was(
        self, tmp_path: Path, images: Path
    ) -> None:
        folder = tmp_path / "p"
        (folder / "logs").mkdir(parents=True)
        (folder / "notes.txt").write_text("mine")

        with pytest.raises(StepCancelled):
            Project.create(folder, images, progress=RecordingProgress(cancel_at="s2"))

        assert sorted(path.name for path in folder.iterdir()) == ["logs", "notes.txt"]

    @pytest.mark.parametrize("failing", ["write_durably", "_append"])
    def test_creation_that_cannot_be_written_removes_what_it_made_and_no_more(
        self, tmp_path: Path, images: Path, monkeypatch: pytest.MonkeyPatch, failing: str
    ) -> None:
        folder = tmp_path / "deep" / "p"
        (tmp_path / "deep").mkdir()

        def fail(self: Project, *args: object, **kwargs: object) -> None:
            raise OSError("the disk is full")

        monkeypatch.setattr(project_module, failing, fail)
        with pytest.raises(OSError, match="the disk is full"):
            Project.create(folder, images)

        assert (tmp_path / "deep").is_dir()
        assert not folder.exists()

    def test_failed_creation_keeps_the_folders_and_files_that_were_there(
        self, tmp_path: Path, images: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        folder = tmp_path / "p"
        (folder / "logs").mkdir(parents=True)
        (folder / "logs" / "old.log").write_text("kept")

        def fail(self: Project, *args: object, **kwargs: object) -> None:
            raise OSError("the disk is full")

        monkeypatch.setattr(project_module, "_append", fail)
        with pytest.raises(OSError, match="the disk is full"):
            Project.create(folder, images)

        assert sorted(path.name for path in folder.iterdir()) == ["logs"]
        assert (folder / "logs" / "old.log").read_text() == "kept"


class DroppingProgress(NoProgress):
    """Puts a file into a folder when a section is reported, as another program might."""

    def __init__(self, at: str, path: Path, content: str) -> None:
        self._at = at
        self._path = path
        self._content = content

    def report(self, current: int, total: int, message: str, *, section: str | None = None) -> None:
        if section == self._at:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            self._path.write_text(self._content)


class TestCreateBesideOtherFiles:
    def test_folder_that_holds_a_history_and_no_project_is_refused_and_the_history_kept(
        self, tmp_path: Path, images: Path
    ) -> None:
        folder = tmp_path / "p"
        folder.mkdir()
        (folder / HISTORY_FILE).write_text('{"event": "created"}\n')

        with pytest.raises(ProjectError, match="already holds the history of a project"):
            Project.create(folder, images)

        assert _names(folder) == [HISTORY_FILE]
        assert (folder / HISTORY_FILE).read_text() == '{"event": "created"}\n'

    @pytest.mark.parametrize("name", [PROJECT_FILE, HISTORY_FILE])
    def test_file_of_a_project_that_turns_up_while_the_images_are_read_is_refused_and_kept(
        self, tmp_path: Path, images: Path, name: str
    ) -> None:
        folder = tmp_path / "p"
        progress = DroppingProgress("s10", folder / name, "of another program")

        with pytest.raises(ProjectError, match="already holds"):
            Project.create(folder, images, progress=progress)

        assert _names(folder) == [name]
        assert (folder / name).read_text() == "of another program"

    @pytest.mark.parametrize("name", [PROJECT_FILE, HISTORY_FILE])
    def test_file_of_a_project_that_turns_up_while_the_folders_are_made_is_refused_and_kept(
        self, tmp_path: Path, images: Path, monkeypatch: pytest.MonkeyPatch, name: str
    ) -> None:
        folder = tmp_path / "p"
        (folder / "logs").mkdir(parents=True)
        make_folder = project_module._make_folder

        def dropping(wanted: Path) -> bool:
            made = make_folder(wanted)
            if wanted.name == "counts":
                (folder / name).write_text("of another program")
            return made

        monkeypatch.setattr(project_module, "_make_folder", dropping)
        with pytest.raises(ProjectError, match="came to hold a project"):
            Project.create(folder, images)

        assert _names(folder) == sorted(["logs", name])
        assert (folder / name).read_text() == "of another program"

    def test_project_is_made_where_a_file_can_have_one_name_only(
        self, tmp_path: Path, images: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def unsupported(source: object, target: object) -> None:
            raise OSError(errno.ENOTSUP, "Operation not supported")

        monkeypatch.setattr(os, "link", unsupported)
        created = Project.create(tmp_path / "p", images)
        created.mark("align", "s1", "done")

        assert _names(created.folder) == sorted([*FOLDERS, PROJECT_FILE, HISTORY_FILE])
        assert Project.open(created.folder).state == created.state

    def test_project_file_that_is_there_is_kept_where_a_file_can_have_one_name_only(
        self, tmp_path: Path, images: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        folder = tmp_path / "p"
        make_folder = project_module._make_folder

        def unsupported(source: object, target: object) -> None:
            raise OSError(errno.ENOTSUP, "Operation not supported")

        def dropping(wanted: Path) -> bool:
            made = make_folder(wanted)
            if wanted.name == "logs":
                (folder / PROJECT_FILE).write_text("of another program")
            return made

        monkeypatch.setattr(os, "link", unsupported)
        monkeypatch.setattr(project_module, "_make_folder", dropping)
        with pytest.raises(ProjectError, match="came to hold a project"):
            Project.create(folder, images)

        assert _names(folder) == [PROJECT_FILE]
        assert (folder / PROJECT_FILE).read_text() == "of another program"

    def test_new_project_file_is_on_the_disk_before_it_takes_its_name(
        self, tmp_path: Path, images: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        done: list[str] = []
        link, fsync = os.link, os.fsync

        def synced(descriptor: int) -> None:
            is_folder = stat.S_ISDIR(os.fstat(descriptor).st_mode)
            done.append("folder synced" if is_folder else "synced")
            fsync(descriptor)

        def linked(source: Path, target: Path) -> None:
            done.append("named")
            link(source, target)

        monkeypatch.setattr(os, "fsync", synced)
        monkeypatch.setattr(os, "link", linked)
        Project.create(tmp_path / "p", images)

        assert done == ["synced", "named", "folder synced", "synced"]

    def test_report_that_fails_once_the_project_is_made_does_not_undo_it(
        self, tmp_path: Path, images: Path
    ) -> None:
        class Failing(NoProgress):
            def report(
                self, current: int, total: int, message: str, *, section: str | None = None
            ) -> None:
                if current == total:
                    raise RuntimeError("the pipe is closed")

        created = Project.create(tmp_path / "p", images, progress=Failing())

        assert Project.open(tmp_path / "p").state == created.state
        assert len(_history(tmp_path / "p")) == 1


class TestOpen:
    def test_open_gives_the_state_that_was_written(self, project: Project) -> None:
        project.mark("sharpen", "s2", "done", {"seconds": 1.5})

        assert Project.open(project.folder).state == project.state

    def test_open_reads_one_file_and_looks_at_no_other(
        self, project: Project, images: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        for image in images.iterdir():
            image.unlink()
        for folder in FOLDERS:
            (project.folder / folder).rmdir()

        def refuse(*args: object, **kwargs: object) -> None:
            raise AssertionError("a folder was listed")

        monkeypatch.setattr(os, "listdir", refuse)
        monkeypatch.setattr(os, "scandir", refuse)

        assert _stems(Project.open(project.folder)) == ["s1", "s2", "s10"]

    def test_folder_without_a_project_is_refused(self, tmp_path: Path) -> None:
        with pytest.raises(ProjectError, match="holds no project"):
            Project.open(tmp_path)

    def test_folder_that_is_a_file_holds_no_project(self, tmp_path: Path) -> None:
        (tmp_path / "p").write_text("")

        with pytest.raises(ProjectError, match="holds no project"):
            Project.open(tmp_path / "p")

    def test_project_file_that_is_a_folder_is_refused(self, tmp_path: Path) -> None:
        (tmp_path / PROJECT_FILE).mkdir()

        with pytest.raises(ProjectError, match="project.json cannot be read"):
            Project.open(tmp_path)

    def test_project_file_the_system_refuses_to_read_is_refused(
        self, project: Project, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def refuse(file: object, *args: object, **kwargs: object) -> None:
            raise PermissionError(errno.EACCES, "Permission denied", str(file))

        monkeypatch.setattr(project_module, "open", refuse, raising=False)

        with pytest.raises(ProjectError, match="project.json cannot be read.*Permission denied"):
            Project.open(project.folder)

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

    @pytest.mark.parametrize("where", ["project", "settings", "section", "step"])
    def test_unknown_field_is_refused(self, project: Project, where: str) -> None:
        project.mark("align", "s1", "done")
        path = project.folder / PROJECT_FILE
        written = json.loads(path.read_text())
        holder = {
            "project": written,
            "settings": written["settings"],
            "section": written["sections"][0],
            "step": written["sections"][0]["steps"]["align"],
        }[where]
        holder["colour"] = "red"
        path.write_text(json.dumps(written))

        with pytest.raises(ProjectError, match="colour: Extra inputs are not permitted"):
            Project.open(project.folder)

    def test_file_that_is_not_json_is_refused(self, project: Project) -> None:
        (project.folder / PROJECT_FILE).write_text("{")

        with pytest.raises(ProjectError, match="is not JSON"):
            Project.open(project.folder)

    def test_step_that_does_not_exist_is_refused(self, project: Project) -> None:
        path = project.folder / PROJECT_FILE
        written = json.loads(path.read_text())
        written["sections"][0]["steps"] = {"polish": {"status": "done"}}
        path.write_text(json.dumps(written))

        with pytest.raises(ProjectError, match="is not a project file"):
            Project.open(project.folder)

    @pytest.mark.parametrize("stem", ["../s1", "a/b", "a.b", ""])
    def test_stem_that_would_name_a_file_elsewhere_is_refused(
        self, project: Project, stem: str
    ) -> None:
        path = project.folder / PROJECT_FILE
        written = json.loads(path.read_text())
        written["sections"][0]["stem"] = stem
        path.write_text(json.dumps(written))

        with pytest.raises(ProjectError, match=r"sections\.0\.stem"):
            Project.open(project.folder)

    def test_two_sections_of_one_stem_are_refused(self, project: Project) -> None:
        path = project.folder / PROJECT_FILE
        written = json.loads(path.read_text())
        written["sections"][1]["stem"] = "s1"
        path.write_text(json.dumps(written))

        with pytest.raises(ProjectError, match="two sections have the stem 's1'"):
            Project.open(project.folder)

    def test_two_sections_whose_stems_differ_in_case_only_are_refused(
        self, project: Project
    ) -> None:
        path = project.folder / PROJECT_FILE
        written = json.loads(path.read_text())
        written["sections"][1]["stem"] = "S1"
        path.write_text(json.dumps(written))

        with pytest.raises(ProjectError, match="'s1' and 'S1' would share their outputs"):
            Project.open(project.folder)


class TestSaving:
    def test_project_file_is_strict_json_with_one_section_per_line(self, project: Project) -> None:
        project.mark("align", "s2", "done", {"overlap": 0.5})
        text = (project.folder / PROJECT_FILE).read_text()

        written = json.loads(text, parse_constant=pytest.fail)

        assert written["schema_version"] == 2
        assert [section["stem"] for section in written["sections"]] == ["s1", "s2", "s10"]
        assert text.count("\n") == 2 + len(written["sections"])

    def test_no_other_file_is_left_beside_the_project_file(self, project: Project) -> None:
        project.mark("align", "s2", "done")
        project.set_order(["s10", "s2", "s1"])

        assert _names(project.folder) == sorted([*FOLDERS, PROJECT_FILE, HISTORY_FILE])

    def test_change_that_cannot_be_written_leaves_the_file_as_it_was(
        self, project: Project, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        before = (project.folder / PROJECT_FILE).read_bytes()

        def fail(source: object, target: object) -> None:
            raise OSError("the disk is full")

        monkeypatch.setattr(os, "replace", fail)
        with pytest.raises(OSError, match="the disk is full"):
            project.mark("align", "s2", "done")

        assert (project.folder / PROJECT_FILE).read_bytes() == before
        assert _names(project.folder) == sorted([*FOLDERS, PROJECT_FILE, HISTORY_FILE])

    def test_each_write_goes_through_a_file_of_its_own_beside_the_project_file(
        self, project: Project, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        moved: list[tuple[Path, Path]] = []
        replace = os.replace

        def recording(source: Path, target: Path) -> None:
            moved.append((Path(source), Path(target)))
            replace(source, target)

        monkeypatch.setattr(os, "replace", recording)
        project.mark("align", "s1", "done")
        project.mark("align", "s2", "done")

        (first, target), (second, _) = moved
        assert target == project.folder / PROJECT_FILE
        assert first != second
        for temp in (first, second):
            assert temp.parent == project.folder
            assert temp.name.startswith(".project.json.")
            assert temp.name.endswith(".tmp")

    def test_state_is_on_the_disk_before_it_is_moved_into_place_and_so_is_the_history(
        self, project: Project, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        done: list[str] = []
        replace, fsync = os.replace, os.fsync
        sizes = {HISTORY_FILE: (project.folder / HISTORY_FILE).stat().st_size}

        def synced(descriptor: int) -> None:
            fsync(descriptor)
            status = os.fstat(descriptor)
            if stat.S_ISDIR(status.st_mode):
                assert os.path.samestat(status, os.stat(project.folder))
                done.append("folder")
            else:
                done.append("history" if status.st_size < 4 * sizes[HISTORY_FILE] else "state")

        def replaced(source: Path, target: Path) -> None:
            done.append("moved")
            replace(source, target)

        monkeypatch.setattr(os, "fsync", synced)
        monkeypatch.setattr(os, "replace", replaced)
        project.set_order(["s10", "s2", "s1"])

        assert done == ["state", "moved", "folder", "history"]

    def test_folder_is_not_flushed_where_the_platform_has_no_way_to(
        self, project: Project, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        opened: list[object] = []
        os_open = os.open

        def recording(path: object, *args: object, **kwargs: object) -> int:
            opened.append(path)
            return os_open(path, *args, **kwargs)  # type: ignore[arg-type]

        monkeypatch.setattr(project_module.os, "name", "nt")
        monkeypatch.setattr(os, "open", recording)
        atomic.sync_folder(project.folder)

        assert opened == []

    @pytest.mark.parametrize("refused", ["open", "fsync"])
    def test_change_is_made_though_the_folder_cannot_be_flushed(
        self, project: Project, monkeypatch: pytest.MonkeyPatch, refused: str
    ) -> None:
        fsync, os_open = os.fsync, os.open

        def refusing_fsync(descriptor: int) -> None:
            if stat.S_ISDIR(os.fstat(descriptor).st_mode):
                raise OSError(errno.EINVAL, "Invalid argument")
            fsync(descriptor)

        def refusing_open(path: object, flags: int, *args: object, **kwargs: object) -> int:
            if Path(str(path)) == project.folder:
                raise PermissionError(errno.EACCES, "Permission denied")
            return os_open(path, flags, *args, **kwargs)  # type: ignore[arg-type]

        if refused == "fsync":
            monkeypatch.setattr(os, "fsync", refusing_fsync)
        else:
            monkeypatch.setattr(os, "open", refusing_open)
        project.mark("align", "s2", "done")

        assert Project.open(project.folder).state.sections[1].steps["align"].status == "done"
        assert len(_history(project.folder)) == 2

    def test_move_that_is_refused_for_a_moment_is_tried_again(
        self, project: Project, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        pauses: list[float] = []
        refusals = iter([PermissionError("in use"), PermissionError("in use")])
        replace = os.replace

        def refusing(source: Path, target: Path) -> None:
            refusal = next(refusals, None)
            if refusal is not None:
                raise refusal
            replace(source, target)

        monkeypatch.setattr(os, "replace", refusing)
        monkeypatch.setattr(atomic.time, "sleep", pauses.append)
        project.mark("align", "s2", "done")

        assert len(pauses) == 2
        assert Project.open(project.folder).state.sections[1].steps["align"].status == "done"

    def test_move_that_is_refused_every_time_fails_after_five_tries_within_100_ms(
        self, project: Project, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        before = (project.folder / PROJECT_FILE).read_bytes()
        pauses: list[float] = []
        tries: list[Path] = []

        def refusing(source: Path, target: Path) -> None:
            tries.append(Path(source))
            raise PermissionError("in use")

        monkeypatch.setattr(os, "replace", refusing)
        monkeypatch.setattr(atomic.time, "sleep", pauses.append)
        with pytest.raises(PermissionError, match="in use"):
            project.mark("align", "s2", "done")

        assert len(tries) == 5
        assert len(pauses) == 4
        assert sum(pauses) <= 0.1
        assert (project.folder / PROJECT_FILE).read_bytes() == before
        assert _names(project.folder) == sorted([*FOLDERS, PROJECT_FILE, HISTORY_FILE])

    def test_both_files_are_written_as_bytes_so_that_lines_end_the_same_everywhere(
        self, tmp_path: Path, images: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        modes: list[str] = []

        def recording(file: object, mode: str = "r", *args: object, **kwargs: object) -> object:
            if Path(str(file)).parent == tmp_path / "p":
                modes.append(mode)
            return open(file, mode, *args, **kwargs)  # type: ignore[call-overload]

        monkeypatch.setattr(project_module, "open", recording, raising=False)
        monkeypatch.setattr(atomic, "open", recording, raising=False)
        created = Project.create(tmp_path / "p", images)
        created.mark("align", "s2", "done", {"note": "a\nb"})

        assert len(modes) == 4
        assert all("b" in mode for mode in modes)
        for name in (PROJECT_FILE, HISTORY_FILE):
            content = (created.folder / name).read_bytes()
            assert content.endswith(b"\n")
            assert b"\r" not in content

    def test_history_is_appended_to_and_what_it_held_is_kept(self, project: Project) -> None:
        held = (project.folder / HISTORY_FILE).read_text()

        project.mark("align", "s2", "done")
        project.set_order(["s10", "s2", "s1"])

        text = (project.folder / HISTORY_FILE).read_text()
        assert text.startswith(held)
        assert [line["event"] for line in _history(project.folder)] == [
            "created",
            "step",
            "order",
        ]

    def test_line_of_the_history_cut_short_does_not_take_the_next_one_with_it(
        self, project: Project
    ) -> None:
        with open(project.folder / HISTORY_FILE, "ab") as history:
            history.write(b'{"time": "2026-01-01T00:00:00+00:00", "event": "st')

        project.mark("align", "s2", "done")
        project.mark("align", "s1", "done")

        lines = (project.folder / HISTORY_FILE).read_text().splitlines()
        assert len(lines) == 4
        assert lines[1] == '{"time": "2026-01-01T00:00:00+00:00", "event": "st'
        assert [json.loads(line)["section"] for line in lines[2:]] == ["s2", "s1"]

    def test_history_whose_last_change_is_missing_is_appended_to_as_it_is(
        self, project: Project, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def killed(history: object, line: bytes) -> None:
            raise KeyboardInterrupt

        with monkeypatch.context() as patched:
            patched.setattr(project_module, "_append", killed)
            with pytest.raises(KeyboardInterrupt):
                project.mark("align", "s2", "done")
        Project.open(project.folder).mark("align", "s1", "done")

        assert Project.open(project.folder).step_counts()["align"]["done"] == 2
        assert [line["event"] for line in _history(project.folder)] == ["created", "step"]
        assert _history(project.folder)[-1]["section"] == "s1"

    def test_saving_looks_at_no_output(
        self, project: Project, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        looked: list[str] = []
        stat = os.stat

        def recording(path: object, *args: object, **kwargs: object) -> os.stat_result:
            looked.append(str(path))
            return stat(path, *args, **kwargs)  # type: ignore[arg-type]

        monkeypatch.setattr(os, "stat", recording)
        project.mark("align", "s2", "done")

        assert not [path for path in looked if any(f"/{folder}/" in path for folder in FOLDERS)]


class TestLinesKeptFromTheFile:
    @pytest.fixture
    def encoded(self, monkeypatch: pytest.MonkeyPatch) -> list[str]:
        """The stems of the sections encoded since the fixture was asked for."""
        stems: list[str] = []
        encode = Section.model_dump_json

        def recording(self: Section, **kwargs: Any) -> str:
            stems.append(self.stem)
            return encode(self, **kwargs)

        monkeypatch.setattr(Section, "model_dump_json", recording)
        return stems

    def test_first_save_after_an_opening_encodes_the_changed_section_alone(
        self, project: Project, encoded: list[str]
    ) -> None:
        opened = Project.open(project.folder)
        opened.mark("align", "s2", "done", {"overlap": 0.5})
        opened.set_order(["s10", "s2", "s1"])

        assert encoded == ["s2"]
        assert Project.open(project.folder).state == opened.state

    def test_held_object_that_reads_the_file_again_encodes_the_changed_section_alone(
        self, project: Project, encoded: list[str]
    ) -> None:
        Project.open(project.folder).set_order(["s10", "s2", "s1"])
        del encoded[:]

        project.mark("align", "s1", "done")

        assert encoded == ["s1"]
        assert _stems(Project.open(project.folder)) == ["s10", "s2", "s1"]

    def test_file_laid_out_by_hand_is_encoded_whole_at_its_first_save(
        self, project: Project, encoded: list[str]
    ) -> None:
        path = project.folder / PROJECT_FILE
        path.write_text(json.dumps(json.loads(path.read_text()), indent=2))

        opened = Project.open(project.folder)
        opened.mark("align", "s2", "done")

        assert sorted(encoded) == ["s1", "s10", "s2"]
        assert Project.open(project.folder).state == opened.state

    def test_file_with_as_many_lines_as_sections_and_sections_laid_out_otherwise_is_encoded_whole(
        self, project: Project, encoded: list[str]
    ) -> None:
        path = project.folder / PROJECT_FILE
        head, first, second, third, tail, _ = path.read_text().split("\n")
        halves = third.replace(',"source"', ',\n"source"', 1)
        path.write_text("\n".join([head, first + second, halves, tail, ""]))
        before = Project.open(project.folder).state.model_copy(deep=True)

        opened = Project.open(project.folder)
        opened.mark("align", "s1", "done")
        opened.mark("align", "s1", "pending")

        assert sorted(encoded) == ["s1", "s1", "s10", "s2"]
        assert Project.open(project.folder).state == before

    def test_summary_that_looks_like_the_opening_of_a_section_does_not_pass_for_one(
        self, project: Project
    ) -> None:
        project.mark("align", "s1", "done", {"stem": "s2", "source": "x"})
        path = project.folder / PROJECT_FILE
        head, first, second, third, tail, _ = path.read_text().split("\n")
        opening, summary = first.split('"summary":')
        path.write_text(
            "\n".join([head, opening + '"summary":', summary + second, third, tail, ""])
        )
        before = Project.open(project.folder).state.model_copy(deep=True)

        opened = Project.open(project.folder)
        opened.mark("detect", "s10", "done")
        opened.mark("detect", "s10", "pending")

        assert Project.open(project.folder).state == before

    def test_line_written_by_hand_in_another_spelling_is_kept_and_means_the_same(
        self, project: Project
    ) -> None:
        path = project.folder / PROJECT_FILE
        lines = path.read_text().split("\n")
        lines[2] = lines[2].replace(',"steps":{}', "").replace('"width":8', '"width": 8.0')
        path.write_text("\n".join(lines))
        before = Project.open(project.folder).state.model_copy(deep=True)

        opened = Project.open(project.folder)
        opened.set_order(["s10", "s2", "s1"])

        reopened = Project.open(project.folder)
        assert _stems(reopened) == ["s10", "s2", "s1"]
        assert reopened.state.sections[1] == before.sections[1]
        assert '"width": 8.0' in path.read_text()

    def test_stems_outside_ascii_are_found_in_their_lines(
        self, tmp_path: Path, encoded: list[str]
    ) -> None:
        images = write_folder(tmp_path / "raw", ["Gehirn_\u00e4.png", "\u8133_2.png"])
        created = Project.create(tmp_path / "p", images)
        del encoded[:]

        opened = Project.open(tmp_path / "p")
        opened.mark("align", "\u8133_2", "done")

        assert encoded == ["\u8133_2"]
        assert _stems(Project.open(tmp_path / "p")) == _stems(created)

    def test_project_without_sections_is_saved_and_read(self, tmp_path: Path) -> None:
        empty = _bare_project(tmp_path / "p", 0)

        empty.set_settings(ProjectSettings(pixel_size_um=0.65))

        assert Project.open(tmp_path / "p").state == empty.state


class TestMark:
    def test_step_that_has_not_been_run_has_no_state(self, project: Project) -> None:
        assert all(section.steps == {} for section in project.state.sections)

    def test_done_step_is_recorded_with_its_summary(self, project: Project) -> None:
        project.mark("detect", "s2", "done", {"cells": 412, "channel": "green"})

        state = Project.open(project.folder).state.sections[1].steps["detect"]
        assert state.status == "done"
        assert state.summary == {"cells": 412, "channel": "green"}

    def test_summary_takes_numpy_numbers_and_keeps_one_that_is_not_finite_as_none(
        self, project: Project
    ) -> None:
        project.mark(
            "align",
            "s1",
            "done",
            {"overlap": np.float32(0.5), "regions": np.int64(7), "error": float("nan")},
        )

        summary = Project.open(project.folder).state.sections[0].steps["align"].summary
        assert summary == {"overlap": 0.5, "regions": 7, "error": None}
        assert type(summary["regions"]) is int

    def test_summary_that_holds_more_than_numbers_and_words_is_refused(
        self, project: Project
    ) -> None:
        with pytest.raises(ProjectError, match="summary"):
            project.mark("align", "s1", "done", {"points": [1, 2]})
        with pytest.raises(ProjectError, match="summary"):
            project.mark("align", "s1", "done", {"image": np.zeros(2)})

        assert Project.open(project.folder).state.sections[0].steps == {}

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

    def test_save_writes_the_sections_marked_before_it(self, project: Project) -> None:
        project.mark("align", "s1", "done")
        project.mark("align", "s2", "failed")
        project.mark("align", "s1", "pending")
        project.set_order(["s2", "s1", "s10"])

        reopened = Project.open(project.folder)
        assert reopened.state == project.state
        assert reopened.state.sections[0].steps["align"].status == "failed"
        assert reopened.state.sections[1].steps == {}


class TestDone:
    def test_outputs_have_fixed_places_named_by_the_stem(self, project: Project) -> None:
        folder = project.folder

        assert [project.output_path(step, "s2") for step in STEPS] == [
            folder / "max" / "s2.tif",
            folder / "sharpened" / "s2.tif",
            folder / "estimates" / "estimates.json",
            folder / "annotations" / "Annotation_s2.tif",
            folder / "detections" / "s2.json",
            folder / "counts" / "count_results.csv",
        ]

    @pytest.mark.parametrize(
        ("step", "earlier"),
        [("align", "annotations/Annotation_s2.npy"), ("detect", "detections/s2.pkl")],
    )
    def test_section_done_by_an_earlier_version_is_still_done_with_the_file_it_left(
        self, project: Project, step: StepName, earlier: str
    ) -> None:
        project.mark(step, "s2", "done")
        assert not project.is_done(step, "s2")

        (project.folder / earlier).write_bytes(b"")

        assert Project.open(project.folder).is_done(step, "s2")
        assert "s2" not in project.remaining(step)
        assert project.check() == []

    def test_section_done_by_this_version_needs_no_file_of_an_earlier_one(
        self, project: Project
    ) -> None:
        project.mark("align", "s2", "done")
        project.output_path("align", "s2").write_bytes(b"")

        assert project.is_done("align", "s2") and project.check() == []

    def test_step_is_done_only_with_both_its_status_and_its_output(self, project: Project) -> None:
        output = project.output_path("sharpen", "s2")
        assert not project.is_done("sharpen", "s2")

        output.write_bytes(b"")
        assert not project.is_done("sharpen", "s2")

        project.mark("sharpen", "s2", "done")
        assert project.is_done("sharpen", "s2")

        output.unlink()
        assert not project.is_done("sharpen", "s2")

    def test_failed_step_is_not_done_though_its_output_is_there(self, project: Project) -> None:
        project.output_path("sharpen", "s2").write_bytes(b"")
        project.mark("sharpen", "s2", "failed")

        assert not project.is_done("sharpen", "s2")

    def test_remaining_sections_keep_the_order_they_were_asked_in(self, project: Project) -> None:
        project.output_path("sharpen", "s2").write_bytes(b"")
        project.mark("sharpen", "s2", "done")
        project.mark("sharpen", "s10", "done")

        assert project.remaining("sharpen") == ["s1", "s10"]
        assert project.remaining("sharpen", ["s10", "s2"]) == ["s10"]

    def test_only_the_outputs_of_the_sections_asked_about_are_looked_up(
        self, project: Project, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        for stem in ("s1", "s2", "s10"):
            project.mark("sharpen", stem, "done")
        looked: list[Path] = []
        is_file = Path.is_file

        def recording(path: Path) -> bool:
            looked.append(path)
            return is_file(path)

        def refuse(*args: object, **kwargs: object) -> None:
            raise AssertionError("a folder was listed")

        monkeypatch.setattr(Path, "is_file", recording)
        monkeypatch.setattr(os, "listdir", refuse)
        monkeypatch.setattr(os, "scandir", refuse)
        project.remaining("sharpen", ["s2"])

        assert looked == [project.folder / "sharpened" / "s2.tif"]


def _bare_project(folder: Path, count: int) -> Project:
    """A project of sections that have no image, for what does not look at images."""
    folder.mkdir()
    sections = [
        Section(
            stem=f"s{index}",
            source=str(folder / "raw" / f"s{index}.png"),
            width=8,
            height=6,
            channels=1,
            bit_depth=8,
            planes=1,
            size_bytes=100,
        )
        for index in range(count)
    ]
    state = ProjectFile(name="bare", created="2026-01-01T00:00:00+00:00", sections=sections)
    Project(folder, state)._save()
    return Project.open(folder)


class TestFailedSave:
    @pytest.fixture
    def failing_save(self, project: Project, monkeypatch: pytest.MonkeyPatch) -> None:
        def fail(source: object, target: object) -> None:
            raise OSError("the disk is full")

        monkeypatch.setattr(os, "replace", fail)

    @pytest.mark.usefixtures("failing_save")
    def test_mark_that_cannot_be_saved_leaves_the_object_as_it_was(self, project: Project) -> None:
        before = project.state.model_copy(deep=True)

        with pytest.raises(OSError, match="the disk is full"):
            project.mark("align", "s2", "done", {"overlap": 0.5})

        assert project.state == before
        assert project.state.sections[1].steps == {}

    def test_mark_over_an_earlier_state_that_cannot_be_saved_keeps_the_earlier_state(
        self, project: Project, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        project.mark("sharpen", "s2", "done")
        project.mark("align", "s2", "failed", {"error": "no tissue found"})
        before = project.state.model_copy(deep=True)

        def fail(source: object, target: object) -> None:
            raise OSError("the disk is full")

        with monkeypatch.context() as patched:
            patched.setattr(os, "replace", fail)
            with pytest.raises(OSError):
                project.mark("align", "s2", "done")
            with pytest.raises(OSError):
                project.mark("sharpen", "s2", "pending")

        assert project.state == before
        assert list(project.state.sections[1].steps) == ["sharpen", "align"]
        project.mark("detect", "s1", "done")
        assert Project.open(project.folder).state == project.state
        assert Project.open(project.folder).state.sections[1] == before.sections[1]

    @pytest.mark.usefixtures("failing_save")
    def test_order_that_cannot_be_saved_leaves_the_object_as_it_was(self, project: Project) -> None:
        with pytest.raises(OSError, match="the disk is full"):
            project.set_order(["s10", "s2", "s1"])

        assert _stems(project) == ["s1", "s2", "s10"]

    @pytest.mark.usefixtures("failing_save")
    def test_settings_that_cannot_be_saved_leave_the_object_as_it_was(
        self, project: Project
    ) -> None:
        with pytest.raises(OSError, match="the disk is full"):
            project.set_settings(ProjectSettings(pixel_size_um=0.65))

        assert project.state.settings == ProjectSettings()

    @pytest.mark.usefixtures("failing_save")
    def test_change_that_cannot_be_saved_adds_nothing_to_the_history(
        self, project: Project
    ) -> None:
        with pytest.raises(OSError):
            project.mark("align", "s2", "done")

        assert len(_history(project.folder)) == 1


class TestSeveralWriters:
    def test_held_object_marks_after_another_changed_the_order_and_both_are_kept(
        self, project: Project
    ) -> None:
        held = Project.open(project.folder)

        Project.open(project.folder).set_order(["s10", "s2", "s1"])
        held.mark("align", "s2", "done", {"overlap": 0.5})

        reopened = Project.open(project.folder)
        assert _stems(reopened) == ["s10", "s2", "s1"]
        assert reopened.state.sections[1].steps["align"].summary == {"overlap": 0.5}
        assert held.state == reopened.state

    def test_held_object_marks_after_another_changed_the_settings_and_both_are_kept(
        self, project: Project
    ) -> None:
        held = Project.open(project.folder)

        Project.open(project.folder).set_settings(ProjectSettings(pixel_size_um=0.65))
        held.mark("align", "s2", "failed")

        reopened = Project.open(project.folder)
        assert reopened.state.settings.pixel_size_um == 0.65
        assert reopened.state.sections[1].steps["align"].status == "failed"

    def test_two_held_objects_that_mark_in_turn_keep_each_other_s_marks(
        self, project: Project
    ) -> None:
        first, second = Project.open(project.folder), Project.open(project.folder)

        first.mark("align", "s1", "done")
        second.mark("align", "s2", "done")
        first.mark("detect", "s1", "done")
        second.set_order(["s2", "s1", "s10"])

        reopened = Project.open(project.folder)
        assert _stems(reopened) == ["s2", "s1", "s10"]
        assert sorted(reopened.state.sections[1].steps) == ["align", "detect"]
        assert sorted(reopened.state.sections[0].steps) == ["align"]

    def test_order_is_checked_against_the_sections_as_they_stand_on_disk(
        self, project: Project
    ) -> None:
        held = Project.open(project.folder)
        written = json.loads((project.folder / PROJECT_FILE).read_text())
        del written["sections"][2]
        (project.folder / PROJECT_FILE).write_text(json.dumps(written))

        with pytest.raises(ProjectError, match="not in the project: s10"):
            held.set_order(["s10", "s2", "s1"])

    def test_change_to_a_project_whose_file_is_gone_is_refused(self, project: Project) -> None:
        (project.folder / PROJECT_FILE).unlink()

        with pytest.raises(ProjectError, match="holds no project"):
            project.mark("align", "s1", "done")

        assert not (project.folder / PROJECT_FILE).exists()

    def test_object_that_wrote_last_does_not_read_the_file_again(
        self, project: Project, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        project.mark("align", "s1", "done")

        def refuse(folder: Path) -> None:
            raise AssertionError("the project file was read again")

        with monkeypatch.context() as patched:
            patched.setattr(project_module, "_load", refuse)
            project.mark("align", "s2", "done")

        assert Project.open(project.folder).state == project.state

    def test_threads_that_mark_through_objects_of_their_own_lose_no_mark(
        self, tmp_path: Path
    ) -> None:
        folder = _bare_project(tmp_path / "p", 40).folder
        failures: list[BaseException] = []
        start = threading.Barrier(4)

        def work(worker: int) -> None:
            try:
                own = Project.open(folder)
                start.wait(10)
                for index in range(worker, 40, 4):
                    own.mark("align", f"s{index}", "done", {"worker": worker})
            except BaseException as error:
                failures.append(error)

        threads = [threading.Thread(target=work, args=(worker,)) for worker in range(4)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(30)

        assert failures == []
        assert Project.open(folder).step_counts()["align"]["done"] == 40
        assert len(_history(folder)) == 40

    def test_one_lock_serves_a_folder_however_it_is_spelled(self, tmp_path: Path) -> None:
        (tmp_path / "p").mkdir()
        (tmp_path / "link").symlink_to(tmp_path / "p", target_is_directory=True)

        lock = project_lock(tmp_path / "p")

        assert project_lock(tmp_path / "p" / ".." / "p") is lock
        assert project_lock(tmp_path / "link") is lock
        assert project_lock(tmp_path / "q") is not lock

    def test_thread_that_holds_the_lock_can_change_the_project(self, project: Project) -> None:
        with project_lock(project.folder):
            project.mark("align", "s1", "done")

        assert project.state.sections[0].steps["align"].status == "done"


class TestOrder:
    def test_order_is_set_and_kept(self, project: Project) -> None:
        project.set_order(["s10", "s1", "s2"])

        assert _stems(Project.open(project.folder)) == ["s10", "s1", "s2"]
        assert _history(project.folder)[-1]["order"] == ["s10", "s1", "s2"]

    def test_sections_keep_what_is_known_of_them_when_they_are_moved(
        self, project: Project
    ) -> None:
        project.mark("align", "s10", "done", {"overlap": 0.5})

        project.set_order(["s10", "s1", "s2"])

        first = Project.open(project.folder).state.sections[0]
        assert first.stem == "s10"
        assert first.steps["align"].summary == {"overlap": 0.5}

    def test_order_as_it_stands_writes_nothing(self, project: Project) -> None:
        project.set_order(["s1", "s2", "s10"])

        assert len(_history(project.folder)) == 1

    @pytest.mark.parametrize(
        ("order", "problem"),
        [
            (["s1", "s2"], "left out: s10"),
            (["s1", "s2", "s10", "s11"], "not in the project: s11"),
            (["s1", "s2", "s2"], "named more than once"),
        ],
    )
    def test_order_that_is_not_every_section_once_is_refused(
        self, project: Project, order: list[str], problem: str
    ) -> None:
        with pytest.raises(ProjectError, match=problem):
            project.set_order(order)

        assert _stems(Project.open(project.folder)) == ["s1", "s2", "s10"]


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

    def test_settings_as_they_stand_write_nothing(self, project: Project) -> None:
        project.set_settings(ProjectSettings())

        assert len(_history(project.folder)) == 1

    @pytest.mark.parametrize(
        "settings",
        [
            {"pixel_size_um": 0},
            {"pixel_size_um": float("inf")},
            {"image_type": "darkfield"},
            {"hemispheres": "middle"},
            {"age": "young"},
            {"age": "p1_3"},
            {"age": {"min_days": 4, "max_days": 14}},
            {"atlas": "allen"},
        ],
    )
    def test_settings_that_do_not_fit_are_refused(self, settings: dict) -> None:
        with pytest.raises(ValueError):
            ProjectSettings.model_validate(settings)

    @pytest.mark.parametrize("age", ["adult", "p4_6", "p7_10", "p11_17", "p18_27", "p28_55"])
    def test_every_age_range_is_taken(self, age: str) -> None:
        assert ProjectSettings.model_validate({"age": age}).age == age
        assert age in get_args(AgeRange)
        assert len(get_args(AgeRange)) == 6


class TestCheck:
    def test_new_project_whose_images_are_there_has_no_mismatch(self, project: Project) -> None:
        assert project.check() == []

    def test_done_step_without_its_output_is_reported(self, project: Project) -> None:
        project.mark("sharpen", "s2", "done")

        assert project.check() == [
            Mismatch("output_missing", "s2", "sharpen", project.folder / "sharpened" / "s2.tif")
        ]

    def test_output_of_a_step_that_is_not_done_is_reported(self, project: Project) -> None:
        (project.folder / "annotations" / "Annotation_s10.tif").write_bytes(b"")
        (project.folder / "detections" / "s1.json").write_bytes(b"")
        project.mark("detect", "s1", "failed")

        assert project.check() == [
            Mismatch(
                "output_unrecorded", "s1", "detect", project.folder / "detections" / "s1.json"
            ),
            Mismatch(
                "output_unrecorded",
                "s10",
                "align",
                project.folder / "annotations" / "Annotation_s10.tif",
            ),
        ]

    def test_output_an_earlier_version_left_of_a_step_that_is_not_done_is_reported_by_its_name(
        self, project: Project
    ) -> None:
        (project.folder / "annotations" / "Annotation_s10.npy").write_bytes(b"")
        (project.folder / "detections" / "s1.pkl").write_bytes(b"")
        (project.folder / "detections" / "s2.pkl").write_bytes(b"")
        (project.folder / "detections" / "s2.json").write_bytes(b"")

        assert project.check() == [
            Mismatch("output_unrecorded", "s1", "detect", project.folder / "detections" / "s1.pkl"),
            Mismatch(
                "output_unrecorded", "s2", "detect", project.folder / "detections" / "s2.json"
            ),
            Mismatch(
                "output_unrecorded",
                "s10",
                "align",
                project.folder / "annotations" / "Annotation_s10.npy",
            ),
        ]

    def test_done_step_without_any_file_is_reported_missing_under_the_name_of_this_version(
        self, project: Project
    ) -> None:
        project.mark("detect", "s2", "done")

        assert project.check() == [
            Mismatch("output_missing", "s2", "detect", project.folder / "detections" / "s2.json")
        ]

    def test_raw_image_that_is_gone_is_reported(self, project: Project, images: Path) -> None:
        (images / "s2.png").unlink()

        assert project.check() == [Mismatch("source_missing", "s2", None, images / "s2.png")]

    def test_output_all_sections_share_is_reported_missing_and_never_unrecorded(
        self, project: Project
    ) -> None:
        project.mark("count", "s1", "done")
        project.mark("count", "s10", "done")
        project.mark("estimate", "s2", "done")
        assert project.check() == [
            Mismatch(
                "output_missing", None, "count", project.folder / "counts" / "count_results.csv"
            ),
            Mismatch(
                "output_missing", None, "estimate", project.folder / "estimates" / "estimates.json"
            ),
        ]

        (project.folder / "estimates" / "estimates.json").write_text("")

        (project.folder / "counts" / "count_results.csv").write_text("")
        assert project.check() == []

    def test_folder_of_outputs_that_is_gone_counts_as_empty(self, project: Project) -> None:
        (project.folder / "sharpened").rmdir()
        project.mark("sharpen", "s1", "done")

        assert [found.kind for found in project.check()] == ["output_missing"]

    def test_folder_that_cannot_be_listed_counts_as_empty(
        self, project: Project, images: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        project.mark("sharpen", "s1", "done")
        project.output_path("sharpen", "s1").write_bytes(b"")
        listdir = os.listdir

        def refusing(folder: str) -> list[str]:
            if folder in (str(images), str(project.folder / "sharpened")):
                raise PermissionError(errno.EACCES, "Permission denied", folder)
            return listdir(folder)

        monkeypatch.setattr(project_module.os, "listdir", refusing)

        assert [(found.kind, found.section) for found in project.check()] == [
            ("source_missing", "s1"),
            ("output_missing", "s1"),
            ("source_missing", "s2"),
            ("source_missing", "s10"),
        ]

    def test_other_files_in_the_folders_are_passed_over(self, project: Project) -> None:
        (project.folder / "annotations" / "Atlas_s1.png").write_bytes(b"")
        (project.folder / "sharpened" / "s1.tif.part").write_bytes(b"")
        (project.folder / "logs" / "run.log").write_text("")

        assert project.check() == []

    def test_each_folder_is_listed_once_and_no_file_is_looked_up(
        self, project: Project, images: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        for stem in ("s1", "s2", "s10"):
            for step in STEPS:
                project.mark(step, stem, "done")
        listed: list[str] = []
        listdir = os.listdir

        def recording(folder: str) -> list[str]:
            listed.append(folder)
            return listdir(folder)

        def refuse(*args: object, **kwargs: object) -> None:
            raise AssertionError("a file was looked up")

        monkeypatch.setattr(project_module.os, "listdir", recording)
        monkeypatch.setattr(Path, "is_file", refuse)
        monkeypatch.setattr(Path, "exists", refuse)
        monkeypatch.setattr(Path, "stat", refuse)
        project.check()

        assert sorted(listed) == sorted(
            [
                str(images),
                *(
                    str(project.folder / folder)
                    for folder in ("max", "sharpened", "estimates", "annotations", "detections")
                ),
                str(project.folder / "counts"),
            ]
        )

    def test_check_changes_nothing(self, project: Project) -> None:
        project.mark("sharpen", "s2", "done")
        state = (project.folder / PROJECT_FILE).read_bytes()
        history = (project.folder / HISTORY_FILE).read_bytes()

        project.check()

        assert (project.folder / PROJECT_FILE).read_bytes() == state
        assert (project.folder / HISTORY_FILE).read_bytes() == history
