"""Steps run in a project: fixed paths, the state of each section, and what is done again."""

from __future__ import annotations

import json
import os
import time
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest
from pydantic import ValidationError

from belljar.atlas import files as atlas_files
from belljar.cli import main
from belljar.config import BelljarConfig
from belljar.io.label_files import LEFT_SIDE, RIGHT_SIDE
from belljar.io.positions import SectionPosition, set_positions
from belljar.io.project import Project, ProjectError, ProjectFile, Section
from belljar.pipeline import detect as detect_module
from belljar.pipeline import project_run
from belljar.pipeline.estimate import _alignments_as_first_version
from belljar.pipeline.progress import NoProgress, StepCancelled
from belljar.pipeline.project_run import DEPENDS_ON, STEP_ORDER, plan, run_in_project
from belljar.pipeline.shared_models import SharedModels
from belljar.pipeline.steps import STEP_NAMES, project_params_model, step_class
from belljar.server import BelljarServer, _step_result_to_dict
from belljar.types import DetectionResult, StepResult
from tests import count_synthetic as synthetic
from tests.progress_recording import RecordingProgress
from tests.project_images import write_png, write_tiff
from tests.server_client import Client

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

SLOW_MACHINE = 5
STEMS = ["s1", "s2", "s3"]


@pytest.fixture
def stacks(tmp_path: Path) -> Path:
    """A project of three stacks of three planes."""
    raw = tmp_path / "raw"
    raw.mkdir()
    images = [write_tiff(raw / f"{stem}.tif", planes=3) for stem in STEMS]
    Project.create(tmp_path / "brain", images)
    return tmp_path / "brain"


def _run(
    name: str,
    folder: Path,
    progress: Any = None,
    make: Callable[[BelljarConfig], Any] | None = None,
    **asked: Any,
) -> StepResult:
    params = project_params_model(name).model_validate({"project": folder, **asked})
    config = BelljarConfig(home_dir=folder.parent / "home")
    return run_in_project(name, config, params, progress or NoProgress(), make or step_class(name))


def _never(config: BelljarConfig) -> Any:
    raise AssertionError("the step was made though no section was left to do")


def _outcomes(result: StepResult) -> dict[str, str]:
    assert result.sections is not None
    return {told["section"]: told["outcome"] for told in result.sections}


def _state(folder: Path, step: str, stem: str) -> Any:
    sections = {section.stem: section for section in Project.open(folder).state.sections}
    return sections[stem].steps.get(step)


def test_dependencies_name_only_steps_that_run_earlier() -> None:
    assert STEP_ORDER == STEP_NAMES
    for position, step in enumerate(STEP_ORDER):
        assert set(DEPENDS_ON[step]) <= set(STEP_ORDER[:position])


class TestSectionBySection:
    def test_step_writes_each_section_at_its_fixed_path_and_marks_it(self, stacks: Path) -> None:
        progress = RecordingProgress()

        result = _run("max_projection", stacks, progress)

        assert result.success and _outcomes(result) == dict.fromkeys(STEMS, "done")
        assert result.metrics["sections_done"] == 3
        assert progress.sections == [*STEMS, None]
        for stem in STEMS:
            assert (stacks / "max" / f"{stem}.tif").is_file()
            state = _state(stacks, "max_projection", stem)
            assert state.status == "done"
            assert (state.summary["width"], state.summary["height"]) == (8, 6)
            assert len(state.summary["digest"]) == 16

    def test_run_again_passes_over_what_is_done_without_making_the_step(self, stacks: Path) -> None:
        _run("max_projection", stacks)

        again = _run("max_projection", stacks, make=_never)

        assert again.success and _outcomes(again) == dict.fromkeys(STEMS, "skipped")

    def test_section_whose_output_is_gone_is_done_again(self, stacks: Path) -> None:
        _run("max_projection", stacks)
        (stacks / "max" / "s2.tif").unlink()

        again = _run("max_projection", stacks)

        assert _outcomes(again) == {"s1": "skipped", "s2": "done", "s3": "skipped"}

    def test_changed_parameter_makes_every_section_remaining(self, stacks: Path) -> None:
        _run("max_projection", stacks)
        _run("sharpen", stacks)
        assert _outcomes(_run("sharpen", stacks, make=_never)) == dict.fromkeys(STEMS, "skipped")

        changed = _run("sharpen", stacks, radius=5.0)

        assert _outcomes(changed) == dict.fromkeys(STEMS, "done")

    def test_step_upstream_done_again_makes_the_section_remaining(self, stacks: Path) -> None:
        _run("max_projection", stacks)
        _run("sharpen", stacks)

        _run("max_projection", stacks, sections=["s2"], force=True)
        later = time.time_ns() + 5_000_000_000
        os.utime(stacks / "max" / "s2.tif", ns=(later, later))

        assert _outcomes(_run("sharpen", stacks)) == {
            "s1": "skipped",
            "s2": "done",
            "s3": "skipped",
        }

    def test_force_does_the_sections_asked_for_again(self, stacks: Path) -> None:
        _run("max_projection", stacks)

        forced = _run("max_projection", stacks, sections=["s3", "s1"], force=True)

        assert _outcomes(forced) == {"s3": "done", "s1": "done"}

    def test_failed_section_is_recorded_and_the_run_goes_on(self, stacks: Path) -> None:
        (stacks.parent / "raw" / "s2.tif").write_bytes(b"not an image")

        result = _run("max_projection", stacks)

        assert result.success and _outcomes(result) == {"s1": "done", "s2": "failed", "s3": "done"}
        assert result.sections is not None
        told = result.sections[1]
        assert told["reason"] == "failed" and told["error"].endswith(".")
        state = _state(stacks, "max_projection", "s2")
        assert state.status == "failed" and state.summary["reason"] == "failed"
        assert not (stacks / "max" / "s2.tif").exists()
        assert plan(
            "max_projection",
            Project.open(stacks),
            BelljarConfig(),
            project_params_model("max_projection")(project=stacks),
        ).remaining == ["s2"]

    def test_section_whose_image_is_gone_fails_with_its_reason(self, stacks: Path) -> None:
        (stacks.parent / "raw" / "s2.tif").unlink()

        result = _run("max_projection", stacks)

        assert result.sections is not None
        assert result.sections[1] == {
            "section": "s2",
            "outcome": "failed",
            "reason": "input_missing",
            "error": "The image of the section is not there.",
        }

    def test_cancel_keeps_the_sections_done_and_leaves_the_next_untouched(
        self, stacks: Path
    ) -> None:
        with pytest.raises(StepCancelled) as stopped:
            _run("max_projection", stacks, RecordingProgress(cancel_at="s1"))

        assert stopped.value.sections is not None
        assert [told["outcome"] for told in stopped.value.sections] == [
            "done",
            "cancelled",
            "cancelled",
        ]
        assert _state(stacks, "max_projection", "s1").status == "done"
        assert _state(stacks, "max_projection", "s2") is None
        assert not (stacks / "max" / "s2.tif").exists()

    def test_image_that_is_no_stack_is_passed_over(self, tmp_path: Path) -> None:
        Project.create(tmp_path / "brain", [write_png(tmp_path / "s1.png")])

        result = _run("max_projection", tmp_path / "brain", make=_never)

        assert result.success and result.sections is not None
        assert (result.sections[0]["outcome"], result.sections[0]["reason"]) == (
            "skipped",
            "not_a_stack",
        )

    def test_section_the_project_has_not_is_refused(self, stacks: Path) -> None:
        with pytest.raises(ProjectError, match="no section 's9'"):
            _run("max_projection", stacks, sections=["s9"])


class TestWholeProject:
    @pytest.fixture
    def estimator(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> list[str]:
        """A stand-in for the estimator; the list names the images it was shown."""
        seen: list[str] = []

        def predict(image: Any, model: Any, config: Any) -> dict[str, Any]:
            seen.append("image")
            vectors = dict(
                zip(
                    ["ox", "oy", "oz", "ux", "uy", "uz", "vx", "vy", "vz"],
                    [0, 0, 0, 1, 0, 0, 0, 1, 0],
                    strict=True,
                )
            )
            return {
                "z_position": 300.0 + 10 * len(seen),
                "x_angle": 0.0,
                "y_angle": 0.0,
                "anchoring_vectors": {name: float(value) for name, value in vectors.items()},
            }

        target = "belljar.pipeline.estimate"
        monkeypatch.setattr(f"{target}.ensure_model", lambda **given: tmp_path / "model.pt")
        monkeypatch.setattr(f"{target}.load_model", lambda path, config: object())
        monkeypatch.setattr(f"{target}.predict_slice_position", predict)
        return seen

    def test_estimate_is_done_for_all_sections_when_one_of_them_changed(
        self, stacks: Path, estimator: list[str]
    ) -> None:
        first = _run("estimate", stacks)

        assert first.success and _outcomes(first) == dict.fromkeys(STEMS, "done")
        assert _state(stacks, "estimate", "s1").summary["unit"] == "project"
        placed = json.loads((stacks / "estimates" / "s2.json").read_text())
        assert placed["alignment"]["section_name"] == "s2"
        table = json.loads((stacks / "estimates" / "estimates.json").read_text())
        assert [row["section_name"] for row in table["alignments"]] == STEMS
        assert _outcomes(_run("estimate", stacks, make=_never)) == dict.fromkeys(STEMS, "skipped")

        later = time.time_ns() + 5_000_000_000
        os.utime(stacks.parent / "raw" / "s3.tif", ns=(later, later))
        again = _run("estimate", stacks)

        assert _outcomes(again) == dict.fromkeys(STEMS, "done")
        assert len(estimator) == 6

    @pytest.mark.parametrize(("shown", "half"), [("left", "L"), ("right", "R")])
    def test_estimate_places_the_half_of_the_image_the_project_says_its_images_show(
        self, stacks: Path, estimator: list[str], shown: str, half: str
    ) -> None:
        project = Project.open(stacks)
        project.set_settings(project.state.settings.model_copy(update={"hemispheres": shown}))

        assert _run("estimate", stacks).success

        placed = json.loads((stacks / "estimates" / "s1.json").read_text())
        table = json.loads((stacks / "estimates" / "estimates.json").read_text())
        assert placed["alignment"]["hemisphere"] == half
        assert {row["hemisphere"] for row in table["alignments"]} == {half}

    def test_estimate_run_again_keeps_an_edited_position_unless_told_to_discard(
        self, stacks: Path, estimator: list[str]
    ) -> None:
        _run("estimate", stacks)
        moved = SectionPosition(
            section="s2", ap=555.0, angle_x=1.0, angle_y=0.0, angles_linked=False
        )
        set_positions(Project.open(stacks), [moved])

        def plane() -> float:
            placed = json.loads((stacks / "estimates" / "s2.json").read_text())
            return float(placed["alignment"]["ap_position"])

        kept = _run("estimate", stacks, force=True)
        held = plane()
        discarded = _run("estimate", stacks, force=True, discard_edits=True)

        assert held == 555.0 and kept.metrics["positions_kept"] == 1
        assert "1 edited position is kept: s2" in kept.warnings
        assert plane() != 555.0 and discarded.metrics["positions_kept"] == 0
        assert json.loads((stacks / "estimates" / "review.json").read_text())["edited"] == []

    def test_first_version_estimator_keeps_each_plane_and_shares_the_mean_angles(self) -> None:
        said = [
            {"section_name": "a", "z_position": 700.0, "x_angle": 2.0, "y_angle": -1.0},
            {"section_name": "b", "z_position": 300.0, "x_angle": 4.0, "y_angle": 3.0},
        ]

        placed = _alignments_as_first_version(said, "L")

        assert [(a["ap_position"], a["x_angle"], a["y_angle"]) for a in placed] == [
            (700.0, 3.0, 1.0),
            (300.0, 3.0, 1.0),
        ]
        assert {a["hemisphere"] for a in placed} == {"L"}

    @pytest.mark.parametrize("name", ["estimate", "count"])
    def test_step_of_the_whole_project_takes_no_sections(self, stacks: Path, name: str) -> None:
        with pytest.raises(ValidationError, match="whole project"):
            project_params_model(name).model_validate({"project": stacks, "sections": ["s1"]})

    def test_count_writes_one_table_of_the_sections_that_have_their_files(
        self, stacks: Path
    ) -> None:
        for stem in ("s1", "s2"):
            for folder in ("detections", "annotations"):
                (stacks / folder).mkdir(exist_ok=True)
            synthetic.write_detections(stacks / "detections", stem, synthetic.detections())
            synthetic.write_labels(stacks / "annotations", stem, synthetic.labels())

        def make(config: BelljarConfig) -> Any:
            return step_class("count")(config, atlas_provider=synthetic.atlas())

        refused = _run("count", stacks, make=make)
        result = _run("count", stacks, make=make, pixel_size_um=synthetic.PIXEL_SIZE_UM)

        assert not refused.success and refused.reason == "pixel_size_missing"
        assert _outcomes(result) == {"s1": "done", "s2": "done", "s3": "failed"}
        assert result.sections is not None and result.sections[2]["reason"] == "input_missing"
        rows = synthetic.read_table(stacks / "counts" / "count_results.csv")
        assert {row["section"] for row in rows} == {"s1", "s2"}
        again = _run("count", stacks, make=_never, pixel_size_um=synthetic.PIXEL_SIZE_UM)
        assert _outcomes(again) == {"s1": "skipped", "s2": "skipped", "s3": "failed"}

    def test_count_tells_the_hemispheres_apart_where_the_labels_state_the_sides(
        self, stacks: Path
    ) -> None:
        sides = np.full((synthetic.HEIGHT, synthetic.WIDTH), LEFT_SIDE, np.uint8)
        sides[:, :120] = RIGHT_SIDE
        for folder in ("detections", "annotations"):
            (stacks / folder).mkdir(exist_ok=True)
        for stem, stated in (("s1", sides), ("s2", None)):
            synthetic.write_detections(stacks / "detections", stem, synthetic.detections())
            synthetic.write_labels(stacks / "annotations", stem, synthetic.labels(), stated)

        result = _run(
            "count",
            stacks,
            make=lambda config: step_class("count")(config, atlas_provider=synthetic.atlas()),
            pixel_size_um=synthetic.PIXEL_SIZE_UM,
        )

        assert _outcomes(result) == {"s1": "done", "s2": "done", "s3": "failed"}
        rows = synthetic.read_table(stacks / "counts" / "count_results.csv")
        root = {
            (row["section"], row["hemisphere"]): row["count"]
            for row in rows
            if row["acronym"] == "root" and row["channel"] == "0"
        }
        assert root == {("s1", "left"): "7", ("s1", "right"): "3", ("s2", "unknown"): "10"}

    def test_detection_keeps_its_model_in_the_holder_of_the_step_from_run_to_run(
        self, stacks: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        weights = stacks.parent / "cells.pt"
        weights.write_bytes(b"stand-in for weights")
        models = SharedModels()
        loaded: list[object] = []

        def create(path: Path, config: object) -> object:
            loaded.append(object())
            return loaded[-1]

        def detect(image: Any, model: object, config: object, channel_index: int = 0) -> Any:
            assert model is loaded[-1]
            height, width = image.shape[:2]
            return DetectionResult([[1.0, 2.0, 5.0, 6.0]], [0.9], width, height, channel_index)

        monkeypatch.setattr(detect_module, "create_detection_model", create)
        monkeypatch.setattr(detect_module, "detect_neurons", detect)

        def make(config: BelljarConfig) -> Any:
            return step_class("detect")(config, models=models)

        first = _run("detect", stacks, make=make, model_path=weights, sections=["s1"])
        second = _run("detect", stacks, make=make, model_path=weights, sections=["s2"])

        assert _outcomes(first) == {"s1": "done"} and _outcomes(second) == {"s2": "done"}
        assert len(loaded) == 1 and models.detector.held


def test_project_of_2000_sections_all_done_is_answered_without_opening_an_image(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(os, "fsync", lambda descriptor: None)
    raw, folder = tmp_path / "raw", tmp_path / "brain"
    for made in (raw, folder / "sharpened"):
        made.mkdir(parents=True)
    stems = [f"section{index:04d}" for index in range(2000)]
    for stem in stems:
        (raw / f"{stem}.tif").touch()
        (folder / "sharpened" / f"{stem}.tif").touch()
    sections = [
        Section(
            stem=stem,
            source=str(raw / f"{stem}.tif"),
            width=24000,
            height=18000,
            channels=3,
            bit_depth=16,
            planes=1,
            size_bytes=0,
        )
        for stem in stems
    ]
    state = ProjectFile(name="large", created="2026-01-01T00:00:00+00:00", sections=sections)
    project = Project(folder, state)
    project._save()
    params = project_params_model("sharpen")(project=folder)
    planned = plan("sharpen", project, BelljarConfig(), params).planned
    project.mark_many(
        "sharpen", {section.stem: ("done", {"digest": section.digest}) for section in planned}
    )

    def opened(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("an image was opened")

    monkeypatch.setattr("tifffile.imread", opened)
    monkeypatch.setattr("tifffile.TiffFile", opened)
    monkeypatch.setattr("PIL.Image.open", opened)
    times: list[float] = []
    for _ in range(3):
        started = time.perf_counter()
        result = _run("sharpen", folder, make=_never)
        times.append(time.perf_counter() - started)

    assert result.metrics["sections_skipped"] == 2000
    assert min(times) < 0.5 * SLOW_MACHINE


class TestNotReady:
    def _cannot_run(self, monkeypatch: pytest.MonkeyPatch) -> None:
        from belljar.pipeline import align

        def unready(self: Any, progress: Any) -> Any:
            cause = atlas_files.AtlasFileUnavailableError(
                "Run `belljar atlas fetch`.", atlas_files.ANNOTATION_2022
            )
            raise align._CannotRun(str(cause)) from cause

        monkeypatch.setattr(align.AlignStep, "_ready_atlas", unready)

    def test_run_in_a_project_tells_the_reason_and_keeps_the_command_for_the_cli(
        self, stacks: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        self._cannot_run(monkeypatch)
        alignments = [
            {"section_name": stem, "ap_position": 300, "x_angle": 0, "y_angle": 0} for stem in STEMS
        ]

        result = _run("align", stacks, alignments=alignments)

        assert not result.success and result.errors == ["Run `belljar atlas fetch`."]
        told = _step_result_to_dict(result)
        assert told["reason"] == "atlas_missing"
        assert told["errors"] == ["The atlas for adult brains is not ready on this machine."]
        assert {row["reason"] for row in told["sections"]} == {"atlas_missing"}
        assert _state(stacks, "align", "s1") is None

    def test_detection_without_its_model_tells_that_the_weights_are_missing(
        self, stacks: Path
    ) -> None:
        result = _run("detect", stacks)

        told = _step_result_to_dict(result)
        assert not result.success and told["reason"] == "weights_missing"
        assert told["errors"] == ["The detection model is not ready on this machine."]
        assert result.errors[0].endswith(str(stacks.parent / "home" / "models" / "chaosdruid.pt"))
        assert {row["reason"] for row in told["sections"]} == {"weights_missing"}

    def test_run_on_folders_tells_the_reason_too(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from belljar.pipeline.align import AlignStep
        from belljar.pipeline.params import AlignParams

        self._cannot_run(monkeypatch)
        write_png(tmp_path / "s1.png")
        params = AlignParams.model_validate(
            {
                "input_dir": tmp_path,
                "output_dir": tmp_path / "out",
                "alignments": [
                    {"section_name": "s1", "ap_position": 300, "x_angle": 0, "y_angle": 0}
                ],
            }
        )

        result = AlignStep(BelljarConfig(home_dir=tmp_path / "home")).run(NoProgress(), params)

        assert result.errors == ["Run `belljar atlas fetch`."]
        assert _step_result_to_dict(result)["reason"] == "atlas_missing"


class TestServer:
    @pytest.fixture
    def client(self, tmp_path: Path) -> Any:
        with Client(BelljarServer(BelljarConfig(home_dir=tmp_path / "home"))) as client:
            yield client

    def test_step_asked_for_by_project_reports_sections_and_lists_their_outcomes(
        self, client: Client, stacks: Path
    ) -> None:
        asked = client.request("pipeline.max_projection", {"project": str(stacks)})
        first = client.response()["result"]
        again = client.call("pipeline.max_projection", {"project": str(stacks)})["result"]

        assert [told["section"] for told in client.progress(asked)] == [*STEMS, None]
        assert [told["outcome"] for told in first["sections"]] == ["done"] * 3
        assert [told["outcome"] for told in again["sections"]] == ["skipped"] * 3
        assert first["output_path"] == str(stacks / "max")

    def test_folder_that_holds_no_project_and_unknown_section_are_invalid_params(
        self, client: Client, stacks: Path, tmp_path: Path
    ) -> None:
        none = client.call("pipeline.sharpen", {"project": str(tmp_path / "nothing")})
        unknown = client.call("pipeline.sharpen", {"project": str(stacks), "sections": ["s9"]})
        mixed = client.call("pipeline.sharpen", {"project": str(stacks), "input_dir": "/x"})

        assert [answer["error"]["code"] for answer in (none, unknown, mixed)] == [-32602] * 3


class TestCommandLine:
    def test_run_takes_a_project_and_runs_the_steps_in_it(
        self, stacks: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        ran: list[tuple[str, Path]] = []

        def recorded(name: str, config: Any, params: Any, *rest: Any) -> StepResult:
            ran.append((name, params.project))
            return StepResult(success=True, sections=[])

        monkeypatch.setattr(project_run, "run_in_project", recorded)

        code = main(["run", "--project", str(stacks), "--pixel-size-um", "0.65"])

        assert code == 0
        assert ran == [(name, stacks) for name in ("estimate", "align", "count", "collate")]

    def test_run_without_a_project_or_folders_is_refused(self) -> None:
        assert main(["run"]) == 1
