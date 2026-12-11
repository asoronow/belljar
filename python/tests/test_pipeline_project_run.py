"""Steps run in a project, what a cancelled run leaves behind, and the holder of the models."""

from __future__ import annotations

import gc
import json
import os
import pickle
import time
import weakref
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any
from unittest.mock import MagicMock

import numpy as np
import pytest

from belljar.atlas import files as atlas_files
from belljar.atlas.provider import AtlasProvider
from belljar.config import BelljarConfig
from belljar.io.positions import SectionPosition, set_positions
from belljar.io.project import Project
from belljar.pipeline.count import CountStep
from belljar.pipeline.estimate import _alignments_as_first_version
from belljar.pipeline.params import CountParams
from belljar.pipeline.progress import NoProgress, StepCancelled, stage
from belljar.pipeline.project_run import plan, run_in_project
from belljar.pipeline.shared_models import HeldModel
from belljar.pipeline.steps import project_params_model, step_class
from belljar.server import BelljarServer, _step_result_to_dict
from belljar.types import DetectionResult, StepResult
from tests.progress_recording import RecordingProgress
from tests.project_images import write_tiff
from tests.server_client import Client

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

STEMS = ["s1", "s2", "s3"]


@pytest.fixture
def stacks(tmp_path: Path) -> Path:
    """A project of three stacks of three planes, each the detection image of its section too."""
    raw = tmp_path / "raw"
    raw.mkdir()
    images = [write_tiff(raw / f"{stem}.tif", planes=3) for stem in STEMS]
    Project.create(tmp_path / "brain", images, detection_images=images)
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

    def test_changed_parameter_makes_every_section_remaining(self, stacks: Path) -> None:
        _run("max_projection", stacks)
        _run("sharpen", stacks)
        assert _outcomes(_run("sharpen", stacks, make=_never)) == dict.fromkeys(STEMS, "skipped")

        changed = _run("sharpen", stacks, radius=5.0)

        assert _outcomes(changed) == dict.fromkeys(STEMS, "done")

    def test_failed_section_is_recorded_and_the_run_goes_on(self, stacks: Path) -> None:
        (stacks.parent / "raw" / "s2.tif").write_bytes(b"not an image")

        result = _run("max_projection", stacks)

        assert result.success and _outcomes(result) == {"s1": "done", "s2": "failed", "s3": "done"}
        assert result.sections is not None
        told = result.sections[1]
        assert told["reason"] == "image_unreadable"
        assert told["error"] == "The image could not be read."
        state = _state(stacks, "max_projection", "s2")
        assert state.status == "failed" and state.summary["reason"] == "image_unreadable"
        assert not (stacks / "max" / "s2.tif").exists()
        assert plan(
            "max_projection",
            Project.open(stacks),
            BelljarConfig(),
            project_params_model("max_projection")(project=stacks),
        ).remaining == ["s2"]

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

    def test_cancel_stops_at_the_next_stage_of_a_section_and_leaves_it_as_it_was(
        self, stacks: Path
    ) -> None:
        class Staged:
            def run_in_project(self, progress: Any, params: Any, run: Any) -> StepResult:
                def work(planned: Any) -> dict[str, Any]:
                    stage("Refining")
                    planned.output.write_bytes(b"written")
                    return {}

                run.each(progress, "Sharpening", work)
                return run.result()

        _run("max_projection", stacks)
        with pytest.raises(StepCancelled) as stopped:
            _run("sharpen", stacks, RecordingProgress(cancel_at="s2"), make=lambda _: Staged())

        assert stopped.value.sections is not None
        assert [told["outcome"] for told in stopped.value.sections] == [
            "done",
            "cancelled",
            "cancelled",
        ]
        assert _state(stacks, "sharpen", "s2") is None
        assert not (stacks / "sharpened_detection" / "s2.tif").exists()


class TestWholeProject:
    @pytest.fixture
    def stacks(self, tmp_path: Path) -> Path:
        """A project of three flat images, which the estimator reads as they are."""
        raw = tmp_path / "raw"
        raw.mkdir()
        Project.create(tmp_path / "brain", [write_tiff(raw / f"{stem}.tif") for stem in STEMS])
        return tmp_path / "brain"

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

    def test_estimate_run_again_keeps_an_accepted_position_unless_told_to_discard(
        self, stacks: Path, estimator: list[str]
    ) -> None:
        _run("estimate", stacks)

        def plane(stem: str = "s2") -> float:
            placed = json.loads((stacks / "estimates" / f"{stem}.json").read_text())
            return float(placed["alignment"]["ap_position"])

        def region(stem: str) -> str:
            placed = json.loads((stacks / "estimates" / f"{stem}.json").read_text())
            return str(placed["alignment"]["region"])

        moved = SectionPosition(
            section="s2", ap=555.0, angle_x=1.0, angle_y=0.0, angles_linked=False, region="A"
        )
        as_estimated = SectionPosition(
            section="s1", ap=plane("s1"), angle_x=0.0, angle_y=0.0, angles_linked=True, region="C"
        )
        set_positions(Project.open(stacks), [moved, as_estimated])

        kept = _run("estimate", stacks, force=True)
        held = plane()
        assert region("s1") == "C"
        discarded = _run("estimate", stacks, force=True, discard_edits=True)

        assert held == 555.0 and kept.metrics["positions_kept"] == 2
        assert "2 accepted positions are kept: s1, s2" in kept.warnings
        assert plane() != 555.0 and discarded.metrics["positions_kept"] == 0
        review = json.loads((stacks / "estimates" / "review.json").read_text())
        assert review["edited"] == [] and review["accepted"] == []

    def test_changed_region_makes_align_due_for_that_section_alone(
        self, stacks: Path, estimator: list[str]
    ) -> None:
        _run("estimate", stacks)

        params = project_params_model("align")(project=stacks)

        def due() -> list[str]:
            return plan("align", Project.open(stacks), BelljarConfig(), params).remaining

        project = Project.open(stacks)
        for planned in plan("align", project, BelljarConfig(), params).planned:
            planned.output.parent.mkdir(parents=True, exist_ok=True)
            planned.output.write_bytes(b"labels")
            project.mark("align", planned.stem, "done", {"digest": planned.digest})
        assert due() == []
        placed = json.loads((stacks / "estimates" / "s2.json").read_text())["alignment"]

        set_positions(
            Project.open(stacks),
            [
                SectionPosition(
                    section="s2",
                    ap=placed["ap_position"],
                    angle_x=placed["x_angle"],
                    angle_y=placed["y_angle"],
                    angles_linked=placed["linked"],
                    region="NC",
                )
            ],
        )

        assert due() == ["s2"]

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
        _run("max_projection", stacks)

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
        _run("max_projection", stacks)

        result = _run("detect", stacks)

        told = _step_result_to_dict(result)
        assert not result.success and told["reason"] == "weights_missing"
        assert told["errors"] == ["The detection model is not ready on this machine."]
        assert result.errors[0].endswith(str(stacks.parent / "home" / "models" / "chaosdruid.pt"))
        assert {row["reason"] for row in told["sections"]} == {"weights_missing"}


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


def _provider() -> AtlasProvider:
    atlas = MagicMock()
    atlas.structures = {
        5: {"name": "Top", "acronym": "TOP", "structure_id_path": [997, 5], "rgb_triplet": [0] * 3}
    }
    provider = AtlasProvider("stand_in")
    provider._atlas = atlas
    return provider


def _detections_and_labels(root: Path) -> tuple[Path, Path]:
    detections, labels = root / "detections", root / "labels"
    detections.mkdir()
    labels.mkdir()
    found = DetectionResult(
        boxes=[[2.0, 2.0, 6.0, 6.0]], scores=[0.9], image_width=40, image_height=40
    )
    for name in STEMS:
        (detections / f"{name}.pkl").write_bytes(pickle.dumps([found]))
        np.save(labels / f"Annotation_{name}.npy", np.full((40, 40), 5, dtype=np.uint32))
    return detections, labels


def test_cancelled_count_writes_no_results(tmp_path: Path) -> None:
    detections, labels = _detections_and_labels(tmp_path)
    progress = RecordingProgress(cancel_at="s3")

    with pytest.raises(StepCancelled):
        CountStep(BelljarConfig(), atlas_provider=_provider()).run(
            progress,
            CountParams(
                predictions_dir=detections,
                annotations_dir=labels,
                output_dir=tmp_path / "out",
                pixel_size_um=0.65,
            ),
        )

    assert progress.sections == STEMS
    assert list((tmp_path / "out").iterdir()) == []


class Model:
    """Stands in for a model; ``device`` is where it says it is.

    It holds itself, as a module of torch does through its parameters and
    hooks, so it is gone only once it was collected.
    """

    def __init__(self, device: str = "cpu") -> None:
        self.device = device
        self.itself = self


@dataclass
class Counted:
    """Loads stand-in models and keeps count of them.

    Attributes:
        loads: How many were loaded.
        made: A weak reference to each, in order.
    """

    device: str = "cpu"
    loads: int = 0
    made: list[weakref.ref[Any]] = field(default_factory=list)

    def load(self) -> Model:
        return self.keep(Model(self.device))

    def keep(self, model: Any) -> Any:
        self.loads += 1
        self.made.append(weakref.ref(model))
        return model

    @property
    def alive_now(self) -> int:
        """How many are there at this moment, with nothing collected for the count."""
        return sum(made() is not None for made in self.made)

    @property
    def alive(self) -> int:
        gc.collect()
        return self.alive_now


class TestHolder:
    def test_model_is_loaded_once_for_a_key(self) -> None:
        held: HeldModel[Model] = HeldModel()
        counted = Counted()

        first = held.model(("weights", "cpu"), counted.load)
        second = held.model(("weights", "cpu"), counted.load)

        assert first is second
        assert counted.loads == 1
        assert held.held

    def test_release_lets_go_of_the_model_and_of_nothing_when_none_is_held(self) -> None:
        held: HeldModel[Model] = HeldModel()
        counted = Counted()
        held.model("key", counted.load)

        held.release()
        held.release()

        assert (held.held, counted.alive) == (False, 0)
