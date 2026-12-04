"""The align step over a directory of synthetic slides, with stand-ins for the loaded models."""

from __future__ import annotations

import json
import logging
import pickle
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import cv2
import numpy as np
import pytest
import torch

from belljar.atlas import files as atlas_files
from belljar.atlas.file_provider import FileAtlasProvider
from belljar.atlas.files import ensure_atlas_files
from belljar.config import AlignConfig, BelljarConfig
from belljar.pipeline import section_alignment
from belljar.pipeline.align import AlignStep
from belljar.pipeline.base import _noop_progress
from belljar.pipeline.count import CountStep
from belljar.pipeline.params import AlignParams, CountParams
from belljar.pipeline.section_alignment import section_summary
from belljar.registration import weights as registration_weights
from belljar.registration.classical import register_to_atlas
from belljar.registration.weights import MANIFEST_NAME
from belljar.types import DetectionResult, StepResult
from tests import alignment_synthetic as world
from tests import registration_synthetic as synthetic

if TYPE_CHECKING:
    from pathlib import Path

    from belljar.atlas.files import AtlasFile
    from belljar.registration.weights import WeightFile
    from tests.weights_source import LocalSource

# In the order of their alignments: a section without tissue between two that have it, one
# whose image is missing, and a brightfield image last.
ALIGNED = ["intact", "torn", "brightfield"]
NAMES = ["intact", "blank", "torn", "absent", "brightfield"]
THREADS_BEFORE, THREADS_OF_THE_STEP = 3, 2
FALLBACK = "The dense registration could not run and the classical registration ran in its place"


@dataclass
class Run:
    """One run of the step over the synthetic slides."""

    result: StepResult
    home: Path
    output_dir: Path
    models: world.StandInModels
    progress: list[tuple[int, int, str]]
    threads_after: int


def _rows(names: list[str], **stated: Any) -> list[dict[str, Any]]:
    return [{"section_name": name, **world.SLICE, **stated} for name in names]


def _write_slides(folder: Path, names: list[str]) -> Path:
    intact = synthetic.synthetic_slide(torn=False).tissue
    images = {
        "intact": intact,
        "torn": synthetic.synthetic_slide(torn=True).tissue,
        "brightfield": 255 - intact,
        "blank": np.zeros_like(intact),
    }
    folder.mkdir(parents=True, exist_ok=True)
    for name in names:
        assert cv2.imwrite(str(folder / f"{name}.png"), images[name])
    return folder


def _params(input_dir: Path, output_dir: Path, names: list[str], **more: Any) -> AlignParams:
    return AlignParams.model_validate(
        {"input_dir": input_dir, "output_dir": output_dir, "alignments": _rows(names), **more}
    )


def _report(output_dir: Path, name: str) -> dict[str, Any]:
    return json.loads((output_dir / f"Report_{name}.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def run(tmp_path_factory: pytest.TempPathFactory) -> Run:
    root = tmp_path_factory.mktemp("run")
    home = root / "home"
    world.place_weights(home)
    sections = _write_slides(root / "sections", ["intact", "blank", "torn", "brightfield"])
    progress: list[tuple[int, int, str]] = []
    config = world.config(
        home, align=AlignConfig(fetch_weights=False, torch_threads=THREADS_OF_THE_STEP)
    )
    threads_of_the_session = torch.get_num_threads()
    with pytest.MonkeyPatch.context() as patch:
        world.register_stand_in_weights(patch)
        models = world.stand_in_loaders(patch)
        torch.set_num_threads(THREADS_BEFORE)
        try:
            result = AlignStep(config, atlas_provider=world.atlas()).run(
                lambda current, total, message: progress.append((current, total, message)),
                _params(sections, root / "aligned", NAMES),
            )
            threads_after = torch.get_num_threads()
        finally:
            torch.set_num_threads(threads_of_the_session)
    return Run(result, home, root / "aligned", models, progress, threads_after)


@pytest.fixture
def stand_ins(monkeypatch: pytest.MonkeyPatch) -> world.StandInModels:
    """The stand-in weights registered and the stand-in models loaded from them."""
    world.register_stand_in_weights(monkeypatch)
    return world.stand_in_loaders(monkeypatch)


@pytest.fixture
def sections(tmp_path: Path) -> Path:
    return _write_slides(tmp_path / "sections", ["intact", "brightfield"])


class TestRun:
    def test_every_section_with_an_image_and_a_section_on_it_is_aligned(self, run: Run) -> None:
        result = run.result

        assert result.success and result.errors == []
        assert result.output_path == str(run.output_dir)
        assert result.metrics["sections_processed"] == len(ALIGNED)
        assert result.metrics["sections_total"] == len(NAMES)
        assert result.metrics["method"] == "dense"
        assert result.metrics["fallback_reason"] is None

    def test_each_aligned_section_has_its_six_files_and_the_others_none(self, run: Run) -> None:
        assert sorted(path.name for path in run.output_dir.iterdir()) == sorted(
            f"{kind}_{name}.{extension}"
            for name in ALIGNED
            for kind, extension in [
                ("Annotation", "npy"),
                ("Atlas", "png"),
                ("Label", "png"),
                ("Composite", "png"),
                ("Masks", "npz"),
                ("Report", "json"),
            ]
        )

    def test_files_of_a_section_are_on_the_grid_of_its_image(self, run: Run) -> None:
        shape = synthetic.synthetic_slide(torn=False).tissue.shape
        for name in ALIGNED:
            labels = np.load(run.output_dir / f"Annotation_{name}.npy")
            assert labels.dtype == np.uint32 and labels.shape == shape
            assert set(np.unique(labels)) <= {0, *synthetic.STRUCTURES}
            assert (labels == synthetic.STRIATUM).sum() > 1000
            atlas_on_section = cv2.imread(
                str(run.output_dir / f"Atlas_{name}.png"), cv2.IMREAD_UNCHANGED
            )
            assert atlas_on_section.shape == shape and atlas_on_section.dtype == np.uint8
            for kind in ("Label", "Composite"):
                image = cv2.imread(str(run.output_dir / f"{kind}_{name}.png"))
                assert image.shape == (*shape, 3)
            with np.load(run.output_dir / f"Masks_{name}.npz") as masks:
                assert masks["tissue"].shape == shape
                assert ("cut" in masks.files) == (name == "torn")

    def test_metrics_carry_a_row_per_aligned_section(self, run: Run) -> None:
        rows = run.result.metrics["per_section"]

        assert [row["section"] for row in rows] == ALIGNED
        for row in rows:
            assert list(row) == [
                "section",
                "method",
                "candidate",
                "check_folding",
                "check_position",
                "outline_dice",
                "seconds",
            ]
            assert row == section_summary(_report(run.output_dir, row["section"]))
            assert row["method"] == "dense"
            assert row["check_folding"] is False and row["check_position"] is False
            assert row["outline_dice"] > 0.95
            assert 0 < row["seconds"] < 60
        by_name = {row["section"]: row for row in rows}
        assert by_name["intact"]["candidate"] == "first"
        assert by_name["torn"]["candidate"] in ("cut", "cut_refit")
        json.dumps(run.result.metrics, allow_nan=False)

    def test_reports_are_strict_json_of_the_documented_layout(self, run: Run) -> None:
        def refuse(constant: str) -> None:
            raise AssertionError(f"a report holds {constant}")

        for name in ALIGNED:
            text = (run.output_dir / f"Report_{name}.json").read_text(encoding="utf-8")
            report = json.loads(text, parse_constant=refuse)
            assert list(report) == [
                "schema",
                "section",
                "belljar_version",
                "seconds",
                "method",
                "slice",
                "polarity",
                "alignment",
                "classical",
                "measures",
                "measures_mask",
                "check_folding",
                "check_position",
                "atlas",
                "weights",
                "torch_threads",
            ]
            assert report["section"] == name
            assert report["method"] == {"name": "dense", "fallback_reason": None}
            assert report["slice"] == {
                "ap_position": 4.0,
                "x_angle": 0.0,
                "y_angle": 0.0,
                "z_angle": 0.0,
                "tilt_model": "rotation",
                "hemisphere": "L",
                "region": "A",
            }
            assert report["alignment"]["refined"] is True
            assert report["classical"] is None

    def test_reports_name_the_weights_the_models_were_loaded_from(self, run: Run) -> None:
        sam, dinov2 = world.stand_in_weights()

        for name in ALIGNED:
            assert _report(run.output_dir, name)["weights"] == [
                {"name": file.name, "file_name": file.file_name, "sha256": file.sha256}
                for file in (sam, dinov2)
            ]

    def test_models_are_loaded_once_from_the_verified_weight_files(self, run: Run) -> None:
        models_dir = run.home / "models"

        assert run.models.sam_paths == [models_dir / world.SAM_FILE]
        assert run.models.dinov2_paths == [models_dir / world.DINOV2_FILE]
        recorded = json.loads((models_dir / MANIFEST_NAME).read_text())["files"]
        assert sorted(recorded) == sorted([world.SAM_FILE, world.DINOV2_FILE])

    def test_section_that_cannot_be_aligned_is_reported_and_the_others_go_on(
        self, run: Run
    ) -> None:
        failed, absent = run.result.warnings

        assert failed.startswith("Failed to register blank: none of the 49 candidate masks")
        assert absent == "No image file found for absent"
        assert NAMES.index("blank") < NAMES.index("torn") < NAMES.index("brightfield")

    def test_brightfield_image_is_aligned_as_the_same_section_with_bright_tissue(
        self, run: Run
    ) -> None:
        polarity = _report(run.output_dir, "brightfield")["polarity"]

        assert polarity["polarity"] == "brightfield" and polarity["source"] == "pixels"
        assert _report(run.output_dir, "intact")["polarity"]["polarity"] == "fluorescence"
        np.testing.assert_array_equal(
            np.load(run.output_dir / "Annotation_brightfield.npy"),
            np.load(run.output_dir / "Annotation_intact.npy"),
        )

    def test_progress_counts_the_alignments(self, run: Run) -> None:
        assert run.progress == [
            *((index, len(NAMES), f"Registering {name}") for index, name in enumerate(NAMES)),
            (len(NAMES), len(NAMES), "Done"),
        ]

    def test_torch_computes_on_the_threads_of_the_settings_and_gets_its_own_back(
        self, run: Run
    ) -> None:
        assert len(run.models.torch_threads) > len(ALIGNED)
        assert set(run.models.torch_threads) == {THREADS_OF_THE_STEP}
        assert run.threads_after == THREADS_BEFORE
        for name in ALIGNED:
            assert _report(run.output_dir, name)["torch_threads"] == THREADS_OF_THE_STEP

    def test_count_step_reads_the_labels(self, run: Run, tmp_path: Path) -> None:
        tissue = synthetic.synthetic_slide(torn=False).tissue
        height, width = tissue.shape
        # One cell in each section, where the striatum of the intact one is at its widest.
        striatum = np.load(run.output_dir / "Annotation_intact.npy") == synthetic.STRIATUM
        depth = cv2.distanceTransform(striatum.astype(np.uint8), cv2.DIST_L2, 5)
        y, x = (float(index) for index in np.unravel_index(depth.argmax(), depth.shape))
        detections = tmp_path / "detections"
        detections.mkdir()
        for name in ALIGNED:
            detection = DetectionResult(
                boxes=[[x - 2, y - 2, x + 2, y + 2]],
                scores=[0.9],
                image_width=width,
                image_height=height,
            )
            with open(detections / f"Predictions_{name}.pkl", "wb") as file:
                pickle.dump([detection], file)

        result = CountStep(world.config(run.home), atlas_provider=world.atlas()).run(
            _noop_progress,
            CountParams(
                predictions_dir=detections,
                annotations_dir=run.output_dir,
                output_dir=tmp_path / "counts",
            ),
        )

        assert result.success, result.errors
        assert result.warnings == []
        assert result.metrics["sections_counted"] == len(ALIGNED)
        assert result.metrics["total_detections_assigned"] == len(ALIGNED)
        counts = (tmp_path / "counts" / "count_results.csv").read_text()
        assert "STR,Striatum" in counts


class TestSettings:
    def test_polarity_of_the_project_decides_for_every_image(
        self, stand_ins: world.StandInModels, sections: Path, tmp_path: Path
    ) -> None:
        home = tmp_path / "home"
        world.place_weights(home)
        params = _params(sections, tmp_path / "aligned", ["brightfield"], polarity="brightfield")

        result = AlignStep(world.config(home), atlas_provider=world.atlas()).run(
            _noop_progress, params
        )

        assert result.success, result.warnings
        polarity = _report(tmp_path / "aligned", "brightfield")["polarity"]
        assert polarity["polarity"] == "brightfield" and polarity["source"] == "user"

    def test_polarity_that_does_not_exist_is_refused_before_the_step_runs(
        self, sections: Path, tmp_path: Path
    ) -> None:
        with pytest.raises(ValueError, match="'auto', 'fluorescence' or 'brightfield'"):
            _params(sections, tmp_path / "aligned", ["intact"], polarity="darkfield")
        assert AlignParams.model_fields["polarity"].default == "auto"

    def test_slice_is_cut_by_the_hemisphere_region_and_tilt_model_of_each_alignment(
        self,
        stand_ins: world.StandInModels,
        sections: Path,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        home = tmp_path / "home"
        world.place_weights(home)
        config = world.config(home)
        config.atlas.cerebrum_parent_ids = [str(synthetic.CORTEX)]
        handed: list[tuple[int, int]] = []
        align_section = section_alignment.align_section

        def recording(tissue: Any, atlas: Any, atlas_labels: Any, **arguments: Any) -> Any:
            handed.append(atlas_labels.shape)
            assert set(np.unique(atlas_labels)) == {0, synthetic.CORTEX}
            return align_section(tissue, atlas, atlas_labels, **arguments)

        monkeypatch.setattr(section_alignment, "align_section", recording)
        params = AlignParams.model_validate(
            {
                "input_dir": sections,
                "output_dir": tmp_path / "aligned",
                "alignments": _rows(["intact"], region="C", tilt_model="linear"),
            }
        )

        result = AlignStep(config, atlas_provider=world.atlas()).run(_noop_progress, params)

        assert result.success, result.warnings
        assert handed == [(160, 140)]
        stated = _report(tmp_path / "aligned", "intact")["slice"]
        assert stated["hemisphere"] == "L" and stated["region"] == "C"
        assert stated["tilt_model"] == "linear"

    def test_section_that_wants_checking_is_named_in_the_warnings(
        self,
        stand_ins: world.StandInModels,
        sections: Path,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        home = tmp_path / "home"
        world.place_weights(home)
        # No labels fit their tissue this well.
        monkeypatch.setattr(section_alignment, "MIN_OUTLINE_DICE", 0.9999)

        result = AlignStep(world.config(home), atlas_provider=world.atlas()).run(
            _noop_progress, _params(sections, tmp_path / "aligned", ["intact"])
        )

        assert result.success
        (warning,) = result.warnings
        assert warning.startswith("Check intact: its labels and its tissue overlap with a Dice of")
        (row,) = result.metrics["per_section"]
        assert row["check_position"] is True and row["check_folding"] is False
        assert _report(tmp_path / "aligned", "intact")["check_position"] is True


class TestWeights:
    def test_missing_weights_are_fetched_into_the_models_directory(
        self,
        small_registry: tuple[WeightFile, WeightFile],
        weights_source: LocalSource,
        sections: Path,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        sam, dinov2 = small_registry
        models = world.stand_in_loaders(monkeypatch)
        home = tmp_path / "home"
        progress: list[tuple[int, int, str]] = []

        result = AlignStep(
            world.config(home, align=AlignConfig(fetch_weights=True)), atlas_provider=world.atlas()
        ).run(
            lambda current, total, message: progress.append((current, total, message)),
            _params(sections, tmp_path / "aligned", ["intact"]),
        )

        assert result.success, result.warnings
        assert result.metrics["method"] == "dense"
        assert weights_source.paths == [f"/{sam.file_name}", f"/{dinov2.file_name}"]
        assert models.sam_paths == [home / "models" / sam.file_name]
        assert models.dinov2_paths == [home / "models" / dinov2.file_name]
        assert (0, sam.size, f"Downloading {sam.file_name}") in progress
        assert (dinov2.size, dinov2.size, f"Downloading {dinov2.file_name}") in progress
        assert _report(tmp_path / "aligned", "intact")["weights"][0]["sha256"] == sam.sha256

    def test_missing_weights_are_not_fetched_when_the_settings_say_so(
        self,
        small_registry: tuple[WeightFile, WeightFile],
        weights_source: LocalSource,
        sections: Path,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        models = world.stand_in_loaders(monkeypatch)
        home = tmp_path / "home"

        result = AlignStep(world.config(home), atlas_provider=world.atlas()).run(
            _noop_progress, _params(sections, tmp_path / "aligned", ["intact"])
        )

        assert result.success, result.warnings
        assert result.metrics["method"] == "classical"
        assert weights_source.requests == []
        assert models.sam_paths == [] and models.dinov2_paths == []
        assert not home.exists()

    def test_without_the_weights_every_section_goes_through_the_classical_registration(
        self,
        stand_ins: world.StandInModels,
        sections: Path,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        registered: list[tuple[int, ...]] = []

        def recording(tissue: Any, *arguments: Any) -> Any:
            registered.append(tissue.shape)
            return register_to_atlas(tissue, *arguments)

        def refuse(*_: Any, **__: Any) -> None:
            raise AssertionError("the dense registration must not run without its weights")

        monkeypatch.setattr(section_alignment, "register_to_atlas", recording)
        monkeypatch.setattr(section_alignment, "align_section", refuse)
        names = ["intact", "brightfield"]

        with caplog.at_level(logging.WARNING, logger="belljar.pipeline.align"):
            result = AlignStep(world.config(tmp_path / "home"), atlas_provider=world.atlas()).run(
                _noop_progress, _params(sections, tmp_path / "aligned", names)
            )

        assert result.success, result.warnings
        assert len(registered) == len(names)
        assert stand_ins.sam_paths == [] and stand_ins.dinov2_paths == []
        reason = result.metrics["fallback_reason"]
        assert result.metrics["method"] == "classical"
        assert f"{world.SAM_FILE} is not in {tmp_path / 'home' / 'models'}" in reason
        assert "no download was asked for" in reason
        fallbacks = [warning for warning in result.warnings if warning.startswith(FALLBACK)]
        assert fallbacks == [f"{FALLBACK}: {reason}"]
        logged = [
            record
            for record in caplog.records
            if "the classical registration runs in its place" in record.getMessage()
        ]
        assert len(logged) == 1 and logged[0].levelno == logging.WARNING
        for name in names:
            report = _report(tmp_path / "aligned", name)
            assert report["method"] == {"name": "classical", "fallback_reason": reason}
            assert report["alignment"] is None and report["weights"] == []
            assert set(report["classical"]) == {
                "mutual_information",
                "normalized_cross_correlation",
            }
            assert report["check_folding"] is None
        assert [row["method"] for row in result.metrics["per_section"]] == ["classical"] * 2
        assert sorted(path.name for path in (tmp_path / "aligned").iterdir()) == sorted(
            f"{kind}_{name}.{extension}"
            for name in names
            for kind, extension in [
                ("Annotation", "npy"),
                ("Atlas", "png"),
                ("Label", "png"),
                ("Composite", "png"),
                ("Report", "json"),
            ]
        )

    @pytest.mark.parametrize("fetch", [False, True], ids=["without fetching", "with fetching"])
    def test_without_the_weights_the_step_fails_when_the_settings_forbid_the_fallback(
        self,
        weights_source: LocalSource,
        sections: Path,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        fetch: bool,
    ) -> None:
        # Two weight files the local server does not have.
        sam = weights_source.unserved_weight(b"segmentation weights", "sam_unserved.pth")
        dinov2 = weights_source.unserved_weight(b"feature weights", "dinov2_unserved.safetensors")
        monkeypatch.setattr(registration_weights, "SAM_VIT_B", sam)
        monkeypatch.setattr(registration_weights, "DINOV2_VIT_S14", dinov2)
        monkeypatch.setattr(registration_weights, "REGISTRATION_WEIGHTS", (sam, dinov2))
        models = world.stand_in_loaders(monkeypatch)

        def refuse(*_: Any, **__: Any) -> None:
            raise AssertionError("nothing is registered when the fallback is forbidden")

        monkeypatch.setattr(section_alignment, "register_to_atlas", refuse)
        monkeypatch.setattr(section_alignment, "align_section", refuse)
        config = world.config(
            tmp_path / "home", align=AlignConfig(fetch_weights=fetch, classical_fallback=False)
        )

        result = AlignStep(config, atlas_provider=world.atlas()).run(
            _noop_progress, _params(sections, tmp_path / "aligned", ["intact"])
        )

        assert result.success is False
        (error,) = result.errors
        assert error.startswith(
            "The weights of the dense registration are unavailable, and the settings leave no "
            "other registration to run: "
        )
        assert sam.file_name in error
        assert ("could not be downloaded" if fetch else "no download was asked for") in error
        assert weights_source.paths == ([f"/{sam.file_name}"] if fetch else [])
        assert result.warnings == [] and result.metrics == {}
        assert list((tmp_path / "aligned").iterdir()) == []
        assert models.sam_paths == []

    def test_fallback_is_allowed_unless_the_settings_say_otherwise(self) -> None:
        assert BelljarConfig().align.classical_fallback is True

    @pytest.mark.parametrize("fetch", [False, True], ids=["without fetching", "with fetching"])
    def test_weight_file_that_is_not_the_registered_one_stops_the_step(
        self,
        stand_ins: world.StandInModels,
        sections: Path,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        fetch: bool,
    ) -> None:
        home = tmp_path / "home"
        world.place_weights(home)
        changed = home / "models" / world.DINOV2_FILE
        changed.write_bytes(world.DINOV2_BODY.upper())

        def refuse(*_: Any, **__: Any) -> None:
            raise AssertionError("nothing is registered once a weight file is refused")

        monkeypatch.setattr(section_alignment, "register_to_atlas", refuse)
        monkeypatch.setattr(section_alignment, "align_section", refuse)

        result = AlignStep(
            world.config(home, align=AlignConfig(fetch_weights=fetch)), atlas_provider=world.atlas()
        ).run(_noop_progress, _params(sections, tmp_path / "aligned", ["intact"]))

        assert result.success is False
        (error,) = result.errors
        assert f"{changed} is not the registered" in error
        assert "belljar models fetch" in error
        assert result.warnings == [] and result.metrics == {}
        assert list((tmp_path / "aligned").iterdir()) == []
        assert stand_ins.sam_paths == []
        assert changed.read_bytes() == world.DINOV2_BODY.upper()


class TestModels:
    """A model that cannot be loaded from its verified weight file ends the step."""

    @pytest.fixture
    def nothing_is_registered(self, monkeypatch: pytest.MonkeyPatch) -> None:
        def refuse(*_: Any, **__: Any) -> None:
            raise AssertionError("nothing is registered once a model could not be loaded")

        monkeypatch.setattr(section_alignment, "register_to_atlas", refuse)
        monkeypatch.setattr(section_alignment, "align_section", refuse)

    def _run(self, home: Path, sections: Path, output_dir: Path) -> StepResult:
        return AlignStep(world.config(home), atlas_provider=world.atlas()).run(
            _noop_progress, _params(sections, output_dir, ["intact", "brightfield"])
        )

    @pytest.mark.parametrize(
        ("loader", "what", "weights_file"),
        [
            ("load_sam_predictor", "segmentation model", world.SAM_FILE),
            ("load_feature_extractor", "feature model", world.DINOV2_FILE),
        ],
    )
    @pytest.mark.parametrize(
        "failure",
        [RuntimeError("not a checkpoint"), OSError("cannot be read"), ValueError("not weights")],
        ids=type,
    )
    def test_weights_that_verify_and_cannot_be_loaded_end_the_step_with_the_file_named(
        self,
        stand_ins: world.StandInModels,
        nothing_is_registered: None,
        sections: Path,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        loader: str,
        what: str,
        weights_file: str,
        failure: Exception,
    ) -> None:
        home = tmp_path / "home"
        world.place_weights(home)

        def broken(*_: Any) -> None:
            raise failure

        monkeypatch.setattr(f"belljar.pipeline.align.{loader}", broken)

        result = self._run(home, sections, tmp_path / "aligned")

        assert result.success is False
        assert result.errors == [
            f"The {what} of the dense registration could not be loaded. "
            f"{home / 'models' / weights_file}: {failure}"
        ]
        assert result.warnings == [] and result.metrics == {}
        assert list((tmp_path / "aligned").iterdir()) == []

    def test_message_of_a_loader_that_names_the_file_is_not_given_the_file_twice(
        self,
        stand_ins: world.StandInModels,
        nothing_is_registered: None,
        sections: Path,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        home = tmp_path / "home"
        world.place_weights(home)

        def broken(weights_path: Path) -> None:
            raise RuntimeError(f"Segment Anything weights could not be loaded from {weights_path}")

        monkeypatch.setattr("belljar.pipeline.align.load_sam_predictor", broken)

        result = self._run(home, sections, tmp_path / "aligned")

        assert result.errors == [
            "The segmentation model of the dense registration could not be loaded. Segment "
            f"Anything weights could not be loaded from {home / 'models' / world.SAM_FILE}"
        ]

    def test_library_that_is_missing_ends_the_step_with_the_library_named(
        self,
        stand_ins: world.StandInModels,
        nothing_is_registered: None,
        sections: Path,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        home = tmp_path / "home"
        world.place_weights(home)

        def without_its_library(*_: Any) -> None:
            raise ModuleNotFoundError("No module named 'timm'", name="timm")

        monkeypatch.setattr("belljar.pipeline.align.load_feature_extractor", without_its_library)

        result = self._run(home, sections, tmp_path / "aligned")

        assert result.success is False
        (error,) = result.errors
        assert error.startswith("The feature model of the dense registration needs timm, which")
        assert "No module named 'timm'" in error
        assert list((tmp_path / "aligned").iterdir()) == []

    def test_file_that_is_no_checkpoint_ends_the_step_through_the_loaders_themselves(
        self,
        nothing_is_registered: None,
        sections: Path,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # The stand-in weight files verify against their registration and hold no model.
        world.register_stand_in_weights(monkeypatch)
        home = tmp_path / "home"
        world.place_weights(home)

        result = self._run(home, sections, tmp_path / "aligned")

        assert result.success is False
        (error,) = result.errors
        assert error.startswith("The segmentation model of the dense registration")
        # Without the library of the model the import fails before the file is read.
        assert world.SAM_FILE in error or "could not be imported" in error
        assert list((tmp_path / "aligned").iterdir()) == []


class TestAtlas:
    def test_atlas_file_that_is_missing_stops_the_step_with_the_command_that_fetches_it(
        self, stand_ins: world.StandInModels, sections: Path, tmp_path: Path
    ) -> None:
        home = tmp_path / "home"
        world.place_weights(home)

        result = AlignStep(world.config(home)).run(
            _noop_progress, _params(sections, tmp_path / "aligned", ["intact"])
        )

        assert result.success is False
        (error,) = result.errors
        assert f"annotation_10.nrrd is not in {home / 'nrrd'}" in error
        assert "belljar atlas fetch" in error
        assert stand_ins.sam_paths == []

    def test_atlas_file_that_cannot_be_decoded_stops_the_step(
        self,
        small_atlas_files: tuple[AtlasFile, AtlasFile, AtlasFile],
        stand_ins: world.StandInModels,
        sections: Path,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        annotation, _, single = small_atlas_files
        # The annotation where a reference image is expected: verified, and of the wrong kind.
        monkeypatch.setattr(
            atlas_files,
            "REFERENCE_FILES",
            {"averaged_nissl": annotation, "single_brain_nissl": single},
        )
        home = tmp_path / "home"
        world.place_weights(home)
        config = world.config(home)
        ensure_atlas_files(config)

        result = AlignStep(config).run(
            _noop_progress, _params(sections, tmp_path / "aligned", ["intact"])
        )

        assert result.success is False
        (error,) = result.errors
        assert "uint32 voxels where uint8 is expected" in error
        assert stand_ins.sam_paths == []

    def test_first_decode_of_the_atlas_is_reported_through_the_progress_of_the_step(
        self,
        small_atlas_files: tuple[AtlasFile, AtlasFile, AtlasFile],
        sections: Path,
        tmp_path: Path,
    ) -> None:
        annotation, averaged, _ = small_atlas_files
        home = tmp_path / "home"
        config = world.config(home)
        ensure_atlas_files(config)
        step = AlignStep(config)
        messages: list[str] = []

        for _ in range(2):
            step.run(
                lambda current, total, message: messages.append(message),
                _params(sections, tmp_path / "aligned", ["intact"]),
            )

        assert isinstance(step.atlas_provider, FileAtlasProvider)
        decoding = [message for message in messages if message.startswith("Decoding")]
        assert decoding == [
            *[f"Decoding {annotation.file_name} into the cache"] * 2,
            *[f"Decoding {averaged.file_name} into the cache"] * 2,
        ]
        assert messages.index("Registering intact") > messages.index(decoding[-1])
        assert messages.count("Registering intact") == 2


class TestThreads:
    @pytest.mark.parametrize(
        "failure", [RuntimeError("not a checkpoint"), KeyError("an error nobody expects")], ids=type
    )
    def test_threads_of_torch_are_given_back_when_the_step_fails(
        self,
        sections: Path,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        failure: Exception,
    ) -> None:
        world.register_stand_in_weights(monkeypatch)
        home = tmp_path / "home"
        world.place_weights(home)
        threads_inside: list[int] = []

        def broken(weights_path: Path) -> None:
            threads_inside.append(torch.get_num_threads())
            raise failure

        monkeypatch.setattr("belljar.pipeline.align.load_sam_predictor", broken)
        config = world.config(
            home, align=AlignConfig(fetch_weights=False, torch_threads=THREADS_OF_THE_STEP)
        )
        step = AlignStep(config, atlas_provider=world.atlas())
        params = _params(sections, tmp_path / "aligned", ["intact"])
        threads_of_the_session = torch.get_num_threads()
        torch.set_num_threads(THREADS_BEFORE)
        try:
            if isinstance(failure, RuntimeError):
                assert step.run(_noop_progress, params).success is False
            else:
                with pytest.raises(KeyError, match="nobody expects"):
                    step.run(_noop_progress, params)
            threads_after = torch.get_num_threads()
        finally:
            torch.set_num_threads(threads_of_the_session)

        assert threads_inside == [THREADS_OF_THE_STEP]
        assert threads_after == THREADS_BEFORE

    def test_default_settings_compute_on_four_threads(self) -> None:
        assert BelljarConfig().align.torch_threads == 4


class TestInputs:
    def test_directory_without_images_fails_before_anything_is_loaded(
        self, stand_ins: world.StandInModels, tmp_path: Path
    ) -> None:
        (tmp_path / "empty").mkdir()

        result = AlignStep(world.config(tmp_path / "home"), atlas_provider=world.atlas()).run(
            _noop_progress, _params(tmp_path / "empty", tmp_path / "aligned", ["intact"])
        )

        assert result.success is False
        assert result.errors == ["No image files found in input directory"]
        assert stand_ins.sam_paths == []

    def test_run_in_which_no_section_is_aligned_does_not_succeed(
        self, stand_ins: world.StandInModels, sections: Path, tmp_path: Path
    ) -> None:
        home = tmp_path / "home"
        world.place_weights(home)
        params = AlignParams.model_validate(
            {
                "input_dir": sections,
                "output_dir": tmp_path / "aligned",
                "alignments": _rows(["intact"], hemisphere="R"),
            }
        )

        result = AlignStep(world.config(home), atlas_provider=world.atlas()).run(
            _noop_progress, params
        )

        assert result.success is False
        assert result.metrics["sections_processed"] == 0
        assert result.metrics["per_section"] == []
        (warning,) = result.warnings
        assert warning.startswith("Failed to register intact: the alignment of intact names the")
        assert result.errors == [warning]

    def test_run_in_which_every_section_fails_names_the_first_failures_as_its_errors(
        self, stand_ins: world.StandInModels, sections: Path, tmp_path: Path
    ) -> None:
        home = tmp_path / "home"
        world.place_weights(home)
        absent = [f"absent_{index}" for index in range(6)]
        params = AlignParams.model_validate(
            {
                "input_dir": sections,
                "output_dir": tmp_path / "aligned",
                "alignments": [*_rows(["intact"], hemisphere="R"), *_rows(absent)],
            }
        )

        result = AlignStep(world.config(home), atlas_provider=world.atlas()).run(
            _noop_progress, params
        )

        assert result.success is False
        assert len(result.warnings) == 7
        assert result.errors == [
            *result.warnings[:5],
            "and 2 more sections failed; the warnings name every one",
        ]
        assert result.errors[0].startswith("Failed to register intact: the alignment of intact")
        assert result.errors[1] == "No image file found for absent_0"

    def test_failures_of_some_sections_are_warnings_and_not_errors(
        self, stand_ins: world.StandInModels, sections: Path, tmp_path: Path
    ) -> None:
        home = tmp_path / "home"
        world.place_weights(home)

        result = AlignStep(world.config(home), atlas_provider=world.atlas()).run(
            _noop_progress, _params(sections, tmp_path / "aligned", ["absent", "intact"])
        )

        assert result.success and result.errors == []
        assert result.warnings == ["No image file found for absent"]

    @pytest.mark.parametrize("weights_at_hand", [True, False], ids=["dense", "classical"])
    @pytest.mark.parametrize(
        ("stated", "refusal"),
        [
            (
                {"ap_position": 99.0},
                "the position 99.0 of intact in an atlas whose planes run from 0 to 7 lies "
                "outside the atlas",
            ),
            ({"ap_position": 99.0, "tilt_model": "linear"}, "misses the brain"),
            ({"ap_position": float("nan")}, "is not a finite number"),
        ],
        ids=["outside the atlas", "plane off the brain", "not a number"],
    )
    def test_section_whose_slice_has_no_atlas_in_it_is_reported_and_nothing_is_registered(
        self,
        stand_ins: world.StandInModels,
        sections: Path,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        weights_at_hand: bool,
        stated: dict[str, Any],
        refusal: str,
    ) -> None:
        home = tmp_path / "home"
        if weights_at_hand:
            world.place_weights(home)
        registered: list[str] = []
        for name in ("align_section", "register_to_atlas"):
            register = getattr(section_alignment, name)

            def recording(*arguments: Any, _register: Any = register, **keywords: Any) -> Any:
                registered.append(_register.__name__)
                return _register(*arguments, **keywords)

            monkeypatch.setattr(section_alignment, name, recording)
        params = AlignParams.model_validate(
            {
                "input_dir": sections,
                "output_dir": tmp_path / "aligned",
                "alignments": [*_rows(["intact"], **stated), *_rows(["brightfield"])],
            }
        )

        result = AlignStep(world.config(home), atlas_provider=world.atlas()).run(
            _noop_progress, params
        )

        assert result.success
        assert [row["section"] for row in result.metrics["per_section"]] == ["brightfield"]
        failures = [warning for warning in result.warnings if warning.startswith("Failed")]
        assert len(failures) == 1
        assert failures[0].startswith("Failed to register intact: the position")
        assert refusal in failures[0]
        assert registered == ["align_section" if weights_at_hand else "register_to_atlas"]
        written = sorted(path.name for path in (tmp_path / "aligned").iterdir())
        assert written and all("_brightfield." in name for name in written)

    def test_section_whose_name_holds_a_path_is_reported_and_writes_nothing(
        self, stand_ins: world.StandInModels, sections: Path, tmp_path: Path
    ) -> None:
        home = tmp_path / "home"
        world.place_weights(home)
        output_dir = tmp_path / "run" / "aligned"
        # An image the name would find if it were followed out of the input directory.
        _write_slides(tmp_path / "elsewhere", ["intact"])
        params = AlignParams.model_validate(
            {
                "input_dir": sections,
                "output_dir": output_dir,
                "alignments": _rows(["../elsewhere/intact", "..", "intact"]),
            }
        )

        result = AlignStep(world.config(home), atlas_provider=world.atlas()).run(
            _noop_progress, params
        )

        assert result.success
        assert [row["section"] for row in result.metrics["per_section"]] == ["intact"]
        refused = [warning for warning in result.warnings if "cannot name the files" in warning]
        assert len(refused) == 2
        assert refused[0].startswith("Failed to register ../elsewhere/intact: the section name")
        assert all("_intact." in path.name for path in output_dir.iterdir())
        assert sorted(path.name for path in (tmp_path / "run").iterdir()) == ["aligned"]
        assert sorted(path.name for path in (tmp_path / "elsewhere").iterdir()) == ["intact.png"]


KINDS = {
    "Annotation": "npy",
    "Atlas": "png",
    "Composite": "png",
    "Label": "png",
    "Masks": "npz",
    "Report": "json",
}


def _files_of(name: str, masks: bool = True) -> list[str]:
    return sorted(
        f"{kind}_{name}.{extension}"
        for kind, extension in KINDS.items()
        if masks or kind != "Masks"
    )


def _names(folder: Path) -> list[str]:
    return sorted(path.name for path in folder.iterdir())


class TestFilesOfARun:
    """The files of a section are all of the latest run that named it, or are not there."""

    @pytest.fixture
    def home(self, tmp_path: Path) -> Path:
        home = tmp_path / "home"
        world.place_weights(home)
        return home

    def _run(self, home: Path, sections: Path, output_dir: Path, rows: list[dict]) -> StepResult:
        params = AlignParams.model_validate(
            {"input_dir": sections, "output_dir": output_dir, "alignments": rows}
        )
        return AlignStep(world.config(home), atlas_provider=world.atlas()).run(
            _noop_progress, params
        )

    def test_section_that_fails_in_a_later_run_loses_the_files_of_the_earlier_one(
        self, stand_ins: world.StandInModels, home: Path, sections: Path, tmp_path: Path
    ) -> None:
        aligned = tmp_path / "aligned"
        first = self._run(home, sections, aligned, _rows(["intact", "brightfield"]))
        assert first.success and first.warnings == []
        assert _names(aligned) == sorted([*_files_of("intact"), *_files_of("brightfield")])
        earlier = (aligned / "Report_brightfield.json").stat().st_mtime_ns

        second = self._run(
            home,
            sections,
            aligned,
            [*_rows(["intact"], hemisphere="R"), *_rows(["brightfield"])],
        )

        assert second.success
        assert [row["section"] for row in second.metrics["per_section"]] == ["brightfield"]
        assert _names(aligned) == _files_of("brightfield")
        assert (aligned / "Report_brightfield.json").stat().st_mtime_ns > earlier

    def test_section_whose_image_is_gone_in_a_later_run_loses_its_files(
        self, stand_ins: world.StandInModels, home: Path, sections: Path, tmp_path: Path
    ) -> None:
        aligned = tmp_path / "aligned"
        self._run(home, sections, aligned, _rows(["intact", "brightfield"]))
        (sections / "intact.png").unlink()

        second = self._run(home, sections, aligned, _rows(["intact", "brightfield"]))

        assert second.success
        assert "No image file found for intact" in second.warnings
        assert _names(aligned) == _files_of("brightfield")

    def test_section_no_alignment_of_a_later_run_names_keeps_its_files(
        self, stand_ins: world.StandInModels, home: Path, sections: Path, tmp_path: Path
    ) -> None:
        aligned = tmp_path / "aligned"
        self._run(home, sections, aligned, _rows(["intact", "brightfield"]))
        earlier = {name: (aligned / name).read_bytes() for name in _files_of("intact")}

        second = self._run(home, sections, aligned, _rows(["brightfield"]))

        assert second.success
        assert {name: (aligned / name).read_bytes() for name in _files_of("intact")} == earlier

    def test_failure_after_the_images_of_a_section_are_in_place_leaves_nothing_of_it(
        self,
        stand_ins: world.StandInModels,
        home: Path,
        sections: Path,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        aligned = tmp_path / "aligned"
        replace = section_alignment.os.replace
        in_place_at_the_failure: list[str] = []

        def failing_at_the_report(source: Path, destination: Path) -> None:
            if destination.name == "Report_brightfield.json":
                in_place_at_the_failure.extend(_names(aligned))
                raise OSError("no space left on device")
            replace(source, destination)

        monkeypatch.setattr(section_alignment.os, "replace", failing_at_the_report)

        result = self._run(home, sections, aligned, _rows(["intact", "brightfield"]))

        assert result.success
        assert "Atlas_brightfield.png" in in_place_at_the_failure
        assert "Annotation_brightfield.npy" not in in_place_at_the_failure
        assert result.warnings == ["Failed to register brightfield: no space left on device"]
        assert [row["section"] for row in result.metrics["per_section"]] == ["intact"]
        # The section aligned before it in the same run keeps every file.
        assert _names(aligned) == _files_of("intact")

    def test_masks_of_a_dense_run_do_not_outlive_a_classical_run(
        self, stand_ins: world.StandInModels, home: Path, sections: Path, tmp_path: Path
    ) -> None:
        aligned = tmp_path / "aligned"
        dense = self._run(home, sections, aligned, _rows(["intact", "brightfield"]))
        assert dense.metrics["method"] == "dense"
        assert "Masks_intact.npz" in _names(aligned)

        without_weights = tmp_path / "home_without_weights"
        classical = self._run(without_weights, sections, aligned, _rows(["intact"]))

        assert classical.success and classical.metrics["method"] == "classical"
        assert _report(aligned, "intact")["method"]["name"] == "classical"
        # The section the classical run did not name keeps the files of the dense run.
        assert _names(aligned) == sorted(
            [*_files_of("intact", masks=False), *_files_of("brightfield")]
        )

    def test_count_step_pairs_only_the_sections_that_have_all_their_files(
        self, stand_ins: world.StandInModels, home: Path, sections: Path, tmp_path: Path
    ) -> None:
        aligned = tmp_path / "aligned"
        self._run(home, sections, aligned, _rows(["intact", "brightfield"]))
        self._run(home, sections, aligned, _rows(["intact"], hemisphere="R"))
        detections = tmp_path / "detections"
        detections.mkdir()
        for name in ("intact", "brightfield"):
            detection = DetectionResult(
                boxes=[[100.0, 100.0, 104.0, 104.0]],
                scores=[0.9],
                image_width=250,
                image_height=270,
            )
            with open(detections / f"Predictions_{name}.pkl", "wb") as file:
                pickle.dump([detection], file)

        result = CountStep(world.config(home), atlas_provider=world.atlas()).run(
            _noop_progress,
            CountParams(
                predictions_dir=detections,
                annotations_dir=aligned,
                output_dir=tmp_path / "counts",
            ),
        )

        # The labels of the failed section are gone, so count does not take stale ones for it.
        assert result.success is False
        assert "prediction files with no annotation: intact" in result.errors[0]
