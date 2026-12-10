"""Tests for the belljar command-line interface."""

import csv
import dataclasses
import json
import pickle
from pathlib import Path
from unittest.mock import patch

import cv2
import pytest
import torch
from pydantic import ValidationError

from belljar.atlas.files import AtlasFile
from belljar.cli import build_step_params, main, parse_args
from belljar.config import AtlasConfig, BelljarConfig
from belljar.pipeline.params import AlignParams, CollateParams, CountParams, DetectParams
from belljar.registration.weights import MANIFEST_NAME, WeightFile
from belljar.types import (
    ADULT_POSITION_ATLAS,
    DetectionResult,
    PositionAtlas,
    SliceAlignment,
    StepResult,
)
from tests.atlas_source import BrainGlobe
from tests.weights_source import LocalSource

CONSTANT_OUTPUT = [0.5, 0.5, 0.05, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0]
STEMS = ["sec_a", "sec_b"]


@pytest.fixture
def constant_model(tmp_path: Path) -> Path:
    from belljar.estimation.predictor import SliceEstimator

    model = SliceEstimator(num_outputs=9, dropout_rate=0.2, orthogonalize=True)
    with torch.no_grad():
        model.fc.weight.zero_()
        model.fc.bias.copy_(torch.tensor(CONSTANT_OUTPUT))
    model_path = tmp_path / "constant_model.pt"
    torch.save({"model_state_dict": model.state_dict()}, str(model_path))
    return model_path


@pytest.fixture
def sections(tmp_path: Path, structured_tissue) -> Path:
    img_dir = tmp_path / "sections"
    img_dir.mkdir()
    for stem in STEMS:
        cv2.imwrite(str(img_dir / f"{stem}.png"), structured_tissue)
    return img_dir


@pytest.fixture
def detections(tmp_path: Path) -> Path:
    pred_dir = tmp_path / "detections"
    pred_dir.mkdir()
    for stem in STEMS:
        result = DetectionResult(
            boxes=[[10.0, 10.0, 20.0, 20.0], [100.0, 200.0, 110.0, 210.0]],
            scores=[0.9, 0.9],
            image_width=256,
            image_height=256,
        )
        with open(pred_dir / f"{stem}.pkl", "wb") as f:
            pickle.dump([result], f)
    return pred_dir


@pytest.fixture
def fast_config(tmp_path: Path) -> Path:
    config = BelljarConfig(home_dir=tmp_path / "home")
    config.registration.processing_resolution = 128
    config.registration.rigid_iterations = 5
    config.registration.affine_iterations = 5
    config.registration.bspline_iterations = 5
    config.registration.bspline_grid_size = 3
    path = tmp_path / "config.json"
    config.save(path)
    return path


class TestParamConstruction:
    def test_count_args_build_count_params(self) -> None:
        args = parse_args(
            [
                "count",
                "--predictions-dir", "/p",
                "--annotations-dir", "/a",
                "--output-dir", "/o",
                "--pixel-size-um", "0.65",
                "--include-layers",
            ]
        )
        params = build_step_params(args)
        assert params == CountParams(
            predictions_dir="/p",
            annotations_dir="/a",
            output_dir="/o",
            pixel_size_um=0.65,
            include_layers=True,
        )

    def test_count_without_a_pixel_size_is_refused_by_the_params_model(self) -> None:
        args = parse_args(
            ["count", "--predictions-dir", "/p", "--annotations-dir", "/a", "--output-dir", "/o"]
        )

        with pytest.raises(ValidationError) as refused:
            build_step_params(args)

        assert [(error["loc"], error["type"]) for error in refused.value.errors()] == [
            (("pixel_size_um",), "missing")
        ]

    def test_count_takes_the_colocalization_rule_and_its_threshold(self) -> None:
        args = parse_args(
            [
                "count",
                "--predictions-dir",
                "/p",
                "--annotations-dir",
                "/a",
                "--output-dir",
                "/o",
                "--pixel-size-um",
                "0.65",
                "--colocalization",
                "iou",
                "--colocalization-threshold",
                "0.3",
            ]
        )

        params = build_step_params(args)

        assert isinstance(params, CountParams)
        assert (params.colocalization_method, params.colocalization_threshold) == ("iou", 0.3)

    def test_count_without_a_colocalization_rule_takes_that_of_the_params_model(self) -> None:
        args = parse_args(
            [
                "count",
                "--predictions-dir",
                "/p",
                "--annotations-dir",
                "/a",
                "--output-dir",
                "/o",
                "--pixel-size-um",
                "0.65",
            ]
        )

        params = build_step_params(args)

        assert isinstance(params, CountParams)
        assert params.colocalization_method == "centroid_distance"
        assert params.colocalization_threshold is None
        assert params.colocalization_threshold_in_use == 10.0

    @pytest.mark.parametrize(
        ("options", "field"),
        [
            (["--colocalization", "nearest"], "colocalization_method"),
            (
                ["--colocalization", "iou", "--colocalization-threshold", "0.01"],
                "colocalization_threshold",
            ),
            (
                ["--colocalization", "centroid_in_box", "--colocalization-threshold", "3"],
                "colocalization_threshold",
            ),
        ],
    )
    def test_colocalization_options_are_checked_by_the_params_model(
        self, options: list[str], field: str, caplog
    ) -> None:
        code = main(
            [
                "count",
                "--predictions-dir",
                "/p",
                "--annotations-dir",
                "/a",
                "--output-dir",
                "/o",
                "--pixel-size-um",
                "0.65",
                *options,
            ]
        )

        assert code == 1
        assert any(
            "Invalid arguments" in record.getMessage() and field in record.getMessage()
            for record in caplog.records
        )

    def test_run_passes_the_colocalization_options_to_the_count_step(self, tmp_path: Path) -> None:
        counted: list[CountParams] = []

        def execute(step, params) -> bool:
            if isinstance(params, CountParams):
                counted.append(params)
            return True

        with (
            patch("belljar.cli._execute", side_effect=execute),
            patch("belljar.cli._load_estimates", return_value={"alignments": []}),
        ):
            code = main(
                [
                    "run",
                    "--input-dir",
                    str(tmp_path),
                    "--output-dir",
                    str(tmp_path / "out"),
                    "--detections-dir",
                    str(tmp_path),
                    "--pixel-size-um",
                    "0.65",
                    "--colocalization",
                    "centroid_in_box",
                ]
            )

        assert code == 0
        (params,) = counted
        assert params.colocalization_method == "centroid_in_box"
        assert params.colocalization_threshold_in_use is None

    def test_collate_takes_one_count_file_or_several(self) -> None:
        one = parse_args(["collate", "--input-csv", "/a.csv", "--output-dir", "/o"])
        two = parse_args(["collate", "--input-csv", "/a.csv", "/b.csv", "--output-dir", "/o"])

        assert build_step_params(one) == CollateParams(input_csv=["/a.csv"], output_dir="/o")
        assert build_step_params(two) == CollateParams(
            input_csv=["/a.csv", "/b.csv"], output_dir="/o"
        )

    def test_detect_args_build_detect_params(self) -> None:
        args = parse_args(
            ["detect", "--input-dir", "/i", "--output-dir", "/o", "--model-path", "/m.pt"]
        )
        params = build_step_params(args)
        assert params == DetectParams(input_dir="/i", output_dir="/o", model_path="/m.pt")
        assert params.save_visualizations is True

    def test_detect_requires_model_path(self, capsys) -> None:
        with pytest.raises(SystemExit):
            parse_args(["detect", "--input-dir", "/i", "--output-dir", "/o"])
        assert "--model-path" in capsys.readouterr().err

    @pytest.fixture
    def estimates(self, tmp_path: Path) -> Path:
        path = tmp_path / "estimates.json"
        row = {"section_name": "s0", "ap_position": 10, "x_angle": 0.0, "y_angle": 0.0}
        path.write_text(json.dumps({"alignments": [row]}))
        return path

    def test_align_args_build_align_params_that_leave_the_polarity_to_each_image(
        self, estimates: Path
    ) -> None:
        args = parse_args(
            ["align", "--input-dir", "/i", "--output-dir", "/o", "--estimates", str(estimates)]
        )

        params = build_step_params(args)

        assert isinstance(params, AlignParams)
        assert params.polarity == "auto"
        assert params.pixel_size_um is None
        assert [row.section_name for row in params.alignments] == ["s0"]
        assert args.no_fetch is False

    def test_align_hands_on_the_pixel_size_it_is_given(self, estimates: Path) -> None:
        args = parse_args(
            [
                "align",
                "--input-dir", "/i",
                "--output-dir", "/o",
                "--estimates", str(estimates),
                "--pixel-size-um", "0.65",
            ]
        )

        params = build_step_params(args)

        assert isinstance(params, AlignParams) and params.pixel_size_um == 0.65

    def test_estimates_that_name_no_atlas_are_handed_on_without_one(self, estimates: Path) -> None:
        args = parse_args(
            ["align", "--input-dir", "/i", "--output-dir", "/o", "--estimates", str(estimates)]
        )

        params = build_step_params(args)

        assert isinstance(params, AlignParams)
        assert params.positions_atlas is None

    def test_align_reads_the_atlas_the_estimates_are_stated_in(self, tmp_path: Path) -> None:
        estimates = tmp_path / "estimates.json"
        row = {"section_name": "s0", "ap_position": 300, "x_angle": 0.0, "y_angle": 0.0}
        stated = {
            "name": "demba_allen_seg_dev_mouse_p4_20um",
            "planes": 705,
            "first_plane": 69,
            "last_plane": 575,
        }
        estimates.write_text(
            json.dumps({"alignments": [row], "positions_atlas": stated, "metadata": {}})
        )
        args = parse_args(
            ["align", "--input-dir", "/i", "--output-dir", "/o", "--estimates", str(estimates)]
        )

        params = build_step_params(args)

        assert isinstance(params, AlignParams)
        assert params.positions_atlas == PositionAtlas(
            "demba_allen_seg_dev_mouse_p4_20um", 705, 69, 575
        )
        assert params.alignments[0].ap_position == 300.0

    def test_estimates_with_an_atlas_that_cannot_be_read_are_refused(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        estimates = tmp_path / "estimates.json"
        estimates.write_text(json.dumps({"alignments": [], "positions_atlas": {"planes": 705}}))
        (tmp_path / "sections").mkdir()

        with caplog.at_level("ERROR", logger="belljar.cli"):
            code = main(
                [
                    "align",
                    "--input-dir", str(tmp_path / "sections"),
                    "--output-dir", str(tmp_path / "out"),
                    "--estimates", str(estimates),
                ]
            )

        assert code == 1
        assert "positions_atlas" in caplog.text
        assert not (tmp_path / "out").exists()

    @pytest.mark.parametrize("polarity", ["fluorescence", "brightfield"])
    def test_align_takes_the_polarity_of_the_project(self, estimates: Path, polarity: str) -> None:
        args = parse_args(
            [
                "align",
                "--input-dir", "/i",
                "--output-dir", "/o",
                "--estimates", str(estimates),
                "--polarity", polarity,
            ]
        )

        assert build_step_params(args) == AlignParams(
            input_dir="/i",
            output_dir="/o",
            alignments=[SliceAlignment("s0", 10.0, 0.0, 0.0)],
            polarity=polarity,
        )

    def test_align_refuses_a_polarity_that_does_not_exist(self, estimates: Path, capsys) -> None:
        with pytest.raises(SystemExit):
            parse_args(
                [
                    "align",
                    "--input-dir", "/i",
                    "--output-dir", "/o",
                    "--estimates", str(estimates),
                    "--polarity", "darkfield",
                ]
            )
        assert "--polarity" in capsys.readouterr().err

    @pytest.mark.parametrize(
        ("flags", "fetches", "falls_back"),
        [
            ([], True, True),
            (["--no-fetch"], False, True),
            (["--no-fallback"], True, False),
            (["--no-fetch", "--no-fallback"], False, False),
        ],
    )
    def test_align_fetches_missing_weights_and_falls_back_unless_told_not_to(
        self, tmp_path: Path, estimates: Path, flags: list[str], fetches: bool, falls_back: bool
    ) -> None:
        ran_with: list[BelljarConfig] = []

        def run(step, progress, params) -> StepResult:
            ran_with.append(step.config)
            return StepResult(success=True)

        (tmp_path / "sections").mkdir()
        with patch("belljar.pipeline.align.AlignStep.run", autospec=True, side_effect=run):
            code = main(
                [
                    "align",
                    "--input-dir", str(tmp_path / "sections"),
                    "--output-dir", str(tmp_path / "out"),
                    "--estimates", str(estimates),
                    *flags,
                ]
            )

        assert code == 0
        (config,) = ran_with
        assert config.align.fetch_weights is fetches
        assert config.align.classical_fallback is falls_back

    @pytest.mark.parametrize(
        ("flags", "age_range", "atlas_name"),
        [
            ([], "adult", "allen_ccfv3_2022_10um"),
            (["--age-range", "p18_27"], "p18_27", "demba_allen_seg_dev_mouse_p21_20um"),
        ],
    )
    def test_align_runs_on_the_atlas_of_the_age_range(
        self, tmp_path: Path, estimates: Path, flags: list[str], age_range: str, atlas_name: str
    ) -> None:
        ran_with: list[BelljarConfig] = []

        def run(step, progress, params) -> StepResult:
            ran_with.append(step.config)
            return StepResult(success=True)

        (tmp_path / "sections").mkdir()
        with patch("belljar.pipeline.align.AlignStep.run", run):
            code = main(
                [
                    "align",
                    "--input-dir", str(tmp_path / "sections"),
                    "--output-dir", str(tmp_path / "out"),
                    "--estimates", str(estimates),
                    *flags,
                ]
            )

        assert code == 0
        (config,) = ran_with
        assert config.atlas.age_range == age_range
        assert config.atlas.selected_atlas_name == atlas_name

    def test_run_hands_the_adult_positions_of_its_estimates_to_the_atlas_of_the_age_range(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        aligned_with: list[tuple[BelljarConfig, AlignParams]] = []
        row = {"section_name": "s0", "ap_position": 660.0, "x_angle": 0.0, "y_angle": 0.0}

        def estimate(step, progress, params) -> StepResult:
            params.output_dir.mkdir(parents=True)
            positions_atlas = dataclasses.asdict(ADULT_POSITION_ATLAS)
            written = {"alignments": [row], "positions_atlas": positions_atlas}
            (params.output_dir / "estimates.json").write_text(json.dumps(written))
            return StepResult(success=True)

        def align(step, progress, params) -> StepResult:
            aligned_with.append((step.config, params))
            return StepResult(success=False, errors=["stopped by the test"])

        (tmp_path / "sections").mkdir()
        with (
            patch("belljar.pipeline.estimate.EstimateStep.run", estimate),
            patch("belljar.pipeline.align.AlignStep.run", align),
            caplog.at_level("WARNING", logger="belljar.cli"),
        ):
            code = main(
                [
                    "run",
                    "--input-dir", str(tmp_path / "sections"),
                    "--output-dir", str(tmp_path / "out"),
                    "--detections-dir", str(tmp_path),
                    "--age-range", "p4_6",
                    "--pixel-size-um", "0.65",
                ]
            )

        assert code == 1
        ((config, params),) = aligned_with
        assert config.atlas.selected_atlas_name == "demba_allen_seg_dev_mouse_p4_20um"
        assert params.positions_atlas == ADULT_POSITION_ATLAS
        assert params.alignments[0].ap_position == 660.0
        assert [record for record in caplog.records if record.levelname == "WARNING"] == []

    def test_count_missing_dir_fails_validation(self, tmp_path: Path) -> None:
        code = main(
            [
                "count",
                "--predictions-dir", str(tmp_path / "nope"),
                "--annotations-dir", str(tmp_path),
                "--output-dir", str(tmp_path / "out"),
            ]
        )
        assert code == 1

    def test_stale_config_key_is_an_error(self, tmp_path: Path) -> None:
        path = tmp_path / "config.json"
        path.write_text(json.dumps({"registration": {"rigid_learning_rate": 1.0}}))
        code = main(["--config", str(path), "count", "--predictions-dir", "/p",
                     "--annotations-dir", "/a", "--output-dir", "/o"])
        assert code == 1

class TestServerConfig:
    def test_server_subcommand_serves_on_stdio_with_the_config_file(self, tmp_path: Path) -> None:
        config = BelljarConfig()
        config.registration.rigid_iterations = 7
        path = tmp_path / "config.json"
        config.save(path)
        served: list = []

        with patch("belljar.server.serve_stdio", side_effect=served.append):
            code = main(["--config", str(path), "server"])

        assert code == 0
        (server,) = served
        assert server.config.registration.rigid_iterations == 7

    def test_server_subcommand_rejects_bad_config(self, tmp_path: Path) -> None:
        path = tmp_path / "config.json"
        path.write_text(json.dumps({"registration": {"rigid_learning_rate": 1.0}}))
        with patch("belljar.server.serve_stdio") as serve:
            assert main(["--config", str(path), "server"]) == 1
        serve.assert_not_called()


class TestRunInputErrors:
    def test_estimates_without_alignments_exits_1(
        self, tmp_path: Path, sections, detections, caplog
    ) -> None:
        from unittest.mock import patch

        from belljar.types import StepResult

        output_dir = tmp_path / "run_out"
        (output_dir / "estimates").mkdir(parents=True)
        estimates = output_dir / "estimates" / "estimates.json"
        estimates.write_text(json.dumps({"metadata": {}}))
        model_path = tmp_path / "model.pt"
        model_path.touch()

        with patch(
            "belljar.pipeline.estimate.EstimateStep.run",
            return_value=StepResult(success=True, output_path=str(estimates)),
        ):
            code = main(
                [
                    "run",
                    "--input-dir", str(sections),
                    "--output-dir", str(output_dir),
                    "--model-path", str(model_path),
                    "--detections-dir", str(detections),
                    "--pixel-size-um", "0.65",
                ]
            )
        assert code == 1
        assert any("estimates.json" in record.getMessage() for record in caplog.records)

    def test_run_without_a_pixel_size_exits_1_before_any_step_and_writes_nothing(
        self, tmp_path: Path, sections, detections, caplog
    ) -> None:
        with patch("belljar.pipeline.estimate.EstimateStep.run") as estimate:
            code = main(
                [
                    "run",
                    "--input-dir",
                    str(sections),
                    "--output-dir",
                    str(tmp_path / "run_out"),
                    "--model-path",
                    str(tmp_path / "model.pt"),
                    "--detections-dir",
                    str(detections),
                ]
            )

        assert code == 1
        estimate.assert_not_called()
        assert any("pixel_size_um" in record.getMessage() for record in caplog.records)
        assert not (tmp_path / "run_out").exists()


class TestRunPipeline:
    def test_run_end_to_end_with_prepared_detections(
        self, tmp_path, sections, detections, constant_model, fast_config, structured_provider
    ) -> None:
        output_dir = tmp_path / "run_out"
        with patch(
            "belljar.pipeline.base.create_atlas_provider", return_value=structured_provider
        ):
            code = main(
                [
                    "--config", str(fast_config),
                    "run",
                    "--input-dir", str(sections),
                    "--output-dir", str(output_dir),
                    "--model-path", str(constant_model),
                    "--detections-dir", str(detections),
                    "--pixel-size-um", "0.65",
                    "--no-fetch",
                ]
            )
        assert code == 0

        estimates = json.loads((output_dir / "estimates" / "estimates.json").read_text())
        assert {a["section_name"] for a in estimates["alignments"]} == set(STEMS)
        for stem in STEMS:
            report = json.loads((output_dir / "aligned" / f"Report_{stem}.json").read_text())
            assert report["method"]["name"] == "classical"
            assert "no download was asked for" in report["method"]["fallback_reason"]
        assert not (tmp_path / "home").exists()

        with open(output_dir / "counts" / "count_results.csv", newline="") as file:
            counts = list(csv.DictReader(file))
        assert {row["section"] for row in counts} == set(STEMS)
        assert (output_dir / "counts" / "colocalization.csv").is_file()

        with open(output_dir / "results" / "collated_results.csv", newline="") as file:
            collated = list(csv.DictReader(file))
        assert {row["rollup"] for row in collated} == {"full"}
        assert {row["sections"] for row in collated} == {str(len(STEMS))}
        total = sum(int(row["count"]) for row in collated)
        assert total == 2 * len(STEMS)


class TestAlignWithoutWeights:
    def test_align_that_may_not_fall_back_fails_and_says_why(
        self, tmp_path: Path, sections: Path, structured_provider, caplog
    ) -> None:
        home = tmp_path / "home"
        config = tmp_path / "config.json"
        BelljarConfig(home_dir=home).save(config)
        estimates = tmp_path / "estimates.json"
        row = {"section_name": STEMS[0], "ap_position": 50, "x_angle": 0.0, "y_angle": 0.0}
        estimates.write_text(json.dumps({"alignments": [row]}))

        with patch(
            "belljar.pipeline.base.create_atlas_provider", return_value=structured_provider
        ):
            code = main(
                [
                    "--config", str(config),
                    "align",
                    "--input-dir", str(sections),
                    "--output-dir", str(tmp_path / "aligned"),
                    "--estimates", str(estimates),
                    "--no-fetch",
                    "--no-fallback",
                ]
            )

        assert code == 1
        errors = [record.getMessage() for record in caplog.records if record.levelname == "ERROR"]
        assert any("weights of the dense registration are unavailable" in e for e in errors)
        assert any("no download was asked for" in error for error in errors)
        assert list((tmp_path / "aligned").iterdir()) == []
        assert not home.exists()


class TestModels:
    @pytest.fixture
    def home(self, tmp_path: Path) -> Path:
        return tmp_path / "home"

    @pytest.fixture
    def config(self, tmp_path: Path, home: Path) -> str:
        path = tmp_path / "config.json"
        BelljarConfig(home_dir=home).save(path)
        return str(path)

    def test_status_lists_missing_files_without_fetching_them(
        self,
        small_registry: tuple[WeightFile, WeightFile],
        weights_source: LocalSource,
        config: str,
        home: Path,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        assert main(["--config", config, "models", "status"]) == 0

        lines = capsys.readouterr().out.splitlines()
        assert lines[0] == f"Models directory: {home / 'models'}"
        assert lines[1].split(maxsplit=4) == [
            "sam_small.pth",
            "missing",
            "0.0",
            "MB",
            "Test weights sam_small.pth (Apache-2.0)",
        ]
        assert lines[2].split()[:2] == ["dinov2_small.safetensors", "missing"]
        assert len(lines) == 3
        assert weights_source.requests == []
        assert not home.exists()

    def test_status_tells_a_file_that_was_checked_from_one_that_was_not(
        self,
        small_registry: tuple[WeightFile, WeightFile],
        weights_source: LocalSource,
        config: str,
        home: Path,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        sam, dinov2 = small_registry
        (home / "models").mkdir(parents=True)
        (home / "models" / sam.file_name).write_bytes(bytes(sam.size))
        (home / "models" / dinov2.file_name).write_bytes(bytes(3_400_000))

        assert main(["--config", config, "models", "status"]) == 0

        lines = capsys.readouterr().out.splitlines()
        assert lines[1].split()[:2] == ["sam_small.pth", "unverified"]
        assert lines[2].startswith("dinov2_small.safetensors     wrong size (3.4 MB on disk)")
        assert not (home / "models" / MANIFEST_NAME).exists()

    def test_fetch_downloads_what_is_missing_and_shows_progress(
        self,
        small_registry: tuple[WeightFile, WeightFile],
        weights_source: LocalSource,
        config: str,
        home: Path,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        sam, dinov2 = small_registry

        assert main(["--config", config, "models", "fetch"]) == 0

        captured = capsys.readouterr()
        assert (home / "models" / sam.file_name).stat().st_size == sam.size
        assert (home / "models" / dinov2.file_name).stat().st_size == dinov2.size
        assert weights_source.paths == ["/sam_small.pth", "/dinov2_small.safetensors"]
        assert [line.split()[1] for line in captured.out.splitlines()[1:]] == ["verified"] * 2
        assert "[  0.0%] sam_small.pth 0.0 MB of 0.0 MB" in captured.err
        assert "[100.0%] dinov2_small.safetensors 0.0 MB of 0.0 MB\n" in captured.err

    def test_fetch_leaves_verified_files_alone(
        self,
        small_registry: tuple[WeightFile, WeightFile],
        weights_source: LocalSource,
        config: str,
    ) -> None:
        main(["--config", config, "models", "fetch"])
        requests = len(weights_source.requests)

        assert main(["--config", config, "models", "fetch"]) == 0
        assert len(weights_source.requests) == requests

    def test_fetch_reports_a_file_it_could_not_get_and_fetches_the_others(
        self,
        weights_source: LocalSource,
        monkeypatch: pytest.MonkeyPatch,
        config: str,
        home: Path,
        capsys: pytest.CaptureFixture[str],
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        from belljar.registration import weights

        absent = weights_source.unserved_weight(b"not served", "absent.pth")
        served = weights_source.weight(b"served", "served.safetensors")
        monkeypatch.setattr(weights, "REGISTRATION_WEIGHTS", (absent, served))

        with caplog.at_level("ERROR", logger="belljar.cli"):
            code = main(["--config", config, "models", "fetch"])

        assert code == 1
        assert "absent.pth could not be downloaded" in caplog.text
        assert (home / "models" / "served.safetensors").read_bytes() == b"served"
        states = [line.split()[1] for line in capsys.readouterr().out.splitlines()[1:]]
        assert states == ["missing", "verified"]

    def test_models_needs_a_subcommand(self, capsys: pytest.CaptureFixture[str]) -> None:
        with pytest.raises(SystemExit) as exit_info:
            main(["models"])

        assert exit_info.value.code == 2


class TestAtlas:
    @pytest.fixture
    def home(self, tmp_path: Path) -> Path:
        return tmp_path / "home"

    @staticmethod
    def _config(tmp_path: Path, home: Path, atlas: AtlasConfig) -> str:
        path = tmp_path / "config.json"
        BelljarConfig(home_dir=home, atlas=atlas).save(path)
        return str(path)

    @pytest.fixture
    def config(self, tmp_path: Path, home: Path) -> str:
        return self._config(tmp_path, home, AtlasConfig(atlas_name="allen_ccfv3_2022_10um"))

    def test_status_lists_the_files_of_the_configured_reference_without_fetching(
        self,
        small_atlas_files: tuple[AtlasFile, AtlasFile, AtlasFile],
        weights_source: LocalSource,
        config: str,
        home: Path,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        assert main(["--config", config, "atlas", "status"]) == 0

        lines = capsys.readouterr().out.splitlines()
        assert lines[0] == f"Atlas files directory: {home / 'nrrd'}"
        assert lines[1].split(maxsplit=4) == [
            "annotation_small.nrrd",
            "missing",
            "0.0",
            "MB",
            "Test atlas annotation_small.nrrd (CC-BY-4.0)",
        ]
        assert lines[2].split()[:2] == ["averaged_small.nrrd", "missing"]
        assert lines[3] == f"Atlas cache directory: {home / 'atlas_cache'}"
        assert [line.split(maxsplit=1) for line in lines[4:6]] == [
            ["annotation_small.nrrd", "not decoded"],
            ["averaged_small.nrrd", "not decoded"],
        ]
        assert weights_source.requests == []
        assert not home.exists()

    def test_status_prints_the_credit_of_a_file_that_has_one(
        self,
        small_atlas_files: tuple[AtlasFile, AtlasFile, AtlasFile],
        monkeypatch: pytest.MonkeyPatch,
        config: str,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        from belljar.atlas import files as atlas_files

        _, averaged, single = small_atlas_files
        credited = dataclasses.replace(averaged, credit="Made by A and B, CC BY 4.0, cut to size.")
        monkeypatch.setattr(
            atlas_files,
            "REFERENCE_FILES",
            {"averaged_nissl": credited, "single_brain_nissl": single},
        )

        assert main(["--config", config, "atlas", "status"]) == 0

        lines = capsys.readouterr().out.splitlines()
        assert [line.split()[0] for line in lines[1:3]] == [
            "annotation_small.nrrd",
            "averaged_small.nrrd",
        ]
        assert lines[3] == "    Made by A and B, CC BY 4.0, cut to size."

    def test_status_follows_the_reference_of_the_settings(
        self,
        small_atlas_files: tuple[AtlasFile, AtlasFile, AtlasFile],
        tmp_path: Path,
        home: Path,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        config = self._config(
            tmp_path,
            home,
            AtlasConfig(atlas_name="allen_ccfv3_2022_10um", reference_name="single_brain_nissl"),
        )

        assert main(["--config", config, "atlas", "status"]) == 0

        lines = capsys.readouterr().out.splitlines()
        assert [line.split()[0] for line in lines[1:3]] == [
            "annotation_small.nrrd",
            "single_small.nrrd",
        ]
        assert [line.split()[0] for line in lines[4:6]] == [
            "annotation_small.nrrd",
            "single_small.nrrd",
        ]

    def test_fetch_downloads_what_is_missing_and_shows_progress(
        self,
        small_atlas_files: tuple[AtlasFile, AtlasFile, AtlasFile],
        weights_source: LocalSource,
        config: str,
        home: Path,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        annotation, averaged, _ = small_atlas_files

        assert main(["--config", config, "atlas", "fetch"]) == 0

        captured = capsys.readouterr()
        assert (home / "nrrd" / annotation.file_name).stat().st_size == annotation.size
        assert (home / "nrrd" / averaged.file_name).stat().st_size == averaged.size
        assert weights_source.paths == ["/annotation_small.nrrd", "/averaged_small.nrrd"]
        lines = captured.out.splitlines()
        assert [line.split()[1] for line in lines[1:3]] == ["verified"] * 2
        assert "[  0.0%] annotation_small.nrrd 0.0 MB of 0.0 MB" in captured.err
        assert "[100.0%] averaged_small.nrrd 0.0 MB of 0.0 MB\n" in captured.err

    def test_fetch_decodes_the_volumes_and_says_so(
        self,
        small_atlas_files: tuple[AtlasFile, AtlasFile, AtlasFile],
        config: str,
        home: Path,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        assert main(["--config", config, "atlas", "fetch"]) == 0

        captured = capsys.readouterr()
        lines = captured.out.splitlines()
        assert lines[3] == f"Atlas cache directory: {home / 'atlas_cache'}"
        assert [line.split(maxsplit=1) for line in lines[4:6]] == [
            ["annotation_small.nrrd", "decoded"],
            ["averaged_small.nrrd", "decoded"],
        ]
        assert "[  0.0%] Decoding annotation_small.nrrd into the cache" in captured.err
        assert "[100.0%] Decoding averaged_small.nrrd into the cache\n" in captured.err
        assert len(list((home / "atlas_cache").iterdir())) == 2

    def test_fetch_of_a_ready_atlas_downloads_and_decodes_nothing(
        self,
        small_atlas_files: tuple[AtlasFile, AtlasFile, AtlasFile],
        weights_source: LocalSource,
        config: str,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        main(["--config", config, "atlas", "fetch"])
        requests = len(weights_source.requests)
        capsys.readouterr()

        assert main(["--config", config, "atlas", "fetch"]) == 0

        captured = capsys.readouterr()
        assert len(weights_source.requests) == requests
        assert "Decoding" not in captured.err

    def test_fetch_reports_a_file_that_verifies_and_cannot_be_decoded(
        self,
        small_atlas_files: tuple[AtlasFile, AtlasFile, AtlasFile],
        weights_source: LocalSource,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
        config: str,
        home: Path,
        capsys: pytest.CaptureFixture[str],
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        import numpy as np

        from belljar.atlas import files as atlas_files
        from tests.atlas_source import nrrd_bytes, served_atlas_file

        _, _, single = small_atlas_files
        signed = nrrd_bytes(np.zeros((7, 5, 6), dtype=np.int16), tmp_path)
        undecodable = served_atlas_file(weights_source, signed, "signed.nrrd")
        monkeypatch.setattr(
            atlas_files,
            "REFERENCE_FILES",
            {"averaged_nissl": undecodable, "single_brain_nissl": single},
        )

        with caplog.at_level("ERROR", logger="belljar.cli"):
            code = main(["--config", config, "atlas", "fetch"])

        assert code == 1
        assert "signed.nrrd cannot be decoded: its type is 'int16'" in caplog.text
        lines = capsys.readouterr().out.splitlines()
        assert [line.split()[1] for line in lines[1:3]] == ["verified", "verified"]
        assert [line.split(maxsplit=1)[1] for line in lines[4:6]] == ["decoded", "not decoded"]

    def test_fetch_checks_files_that_are_there_and_downloads_nothing(
        self,
        small_atlas_files: tuple[AtlasFile, AtlasFile, AtlasFile],
        weights_source: LocalSource,
        config: str,
        home: Path,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        main(["--config", config, "atlas", "fetch"])
        (home / "nrrd" / MANIFEST_NAME).unlink()
        requests = len(weights_source.requests)
        capsys.readouterr()

        assert main(["--config", config, "atlas", "fetch"]) == 0

        assert len(weights_source.requests) == requests
        states = [line.split()[1] for line in capsys.readouterr().out.splitlines()[1:3]]
        assert states == ["verified", "verified"]

    def test_fetch_reports_a_file_it_could_not_get_and_fetches_the_others(
        self,
        small_atlas_files: tuple[AtlasFile, AtlasFile, AtlasFile],
        weights_source: LocalSource,
        monkeypatch: pytest.MonkeyPatch,
        config: str,
        home: Path,
        capsys: pytest.CaptureFixture[str],
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        from belljar.atlas import files as atlas_files
        from tests.atlas_source import atlas_file

        absent = atlas_file(b"not served", "absent.nrrd", weights_source.url("absent.nrrd"))
        monkeypatch.setattr(atlas_files, "ANNOTATION_2022", absent)

        with caplog.at_level("ERROR", logger="belljar.cli"):
            code = main(["--config", config, "atlas", "fetch"])

        assert code == 1
        assert "absent.nrrd could not be downloaded" in caplog.text
        assert "belljar atlas fetch" in caplog.text
        lines = capsys.readouterr().out.splitlines()
        assert [line.split()[1] for line in lines[1:3]] == ["missing", "verified"]
        assert [line.split(maxsplit=1)[1] for line in lines[4:6]] == ["not decoded"] * 2
        assert not (home / "atlas_cache").exists()

    def test_brainglobe_atlas_has_no_files_to_list_and_is_fetched_through_brainglobe(
        self,
        weights_source: LocalSource,
        brainglobe: BrainGlobe,
        tmp_path: Path,
        home: Path,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        config = self._config(tmp_path, home, AtlasConfig(atlas_name="allen_mouse_10um"))

        assert main(["--config", config, "atlas", "status"]) == 0
        assert brainglobe.loaded == []
        assert main(["--config", config, "atlas", "fetch"]) == 0

        lines = capsys.readouterr().out.splitlines()
        assert lines[0] == f"Atlas files directory: {home / 'nrrd'}"
        assert "allen_mouse_10um is served by BrainGlobe" in lines[1]
        assert brainglobe.downloaded == ["allen_mouse_10um"]
        assert weights_source.requests == []
        assert not home.exists()

    def test_status_tells_for_every_age_range_whether_its_atlas_is_on_disk(
        self,
        small_atlas_files: tuple[AtlasFile, AtlasFile, AtlasFile],
        brainglobe: BrainGlobe,
        config: str,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        brainglobe.place("demba_allen_seg_dev_mouse_p14_20um")

        assert main(["--config", config, "atlas", "status"]) == 0

        lines = capsys.readouterr().out.splitlines()
        table = lines[lines.index("Atlases by age range:") + 1 :]
        assert [(line.split()[0], "not on disk" not in line) for line in table] == [
            ("adult", False),
            ("p28_55", False),
            ("p18_27", False),
            ("p11_17", True),
            ("p7_10", False),
            ("p4_6", False),
        ]
        assert table[3].split()[-1] == "demba_allen_seg_dev_mouse_p14_20um"
        assert "P11 to P17" in table[3]
        assert brainglobe.loaded == []

    def test_fetch_with_an_age_range_downloads_its_atlas_through_brainglobe(
        self,
        weights_source: LocalSource,
        brainglobe: BrainGlobe,
        config: str,
        home: Path,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        assert main(["--config", config, "atlas", "fetch", "--age-range", "p4_6"]) == 0

        assert brainglobe.downloaded == ["demba_allen_seg_dev_mouse_p4_20um"]
        lines = capsys.readouterr().out.splitlines()
        assert "demba_allen_seg_dev_mouse_p4_20um is served by BrainGlobe" in lines[1]
        assert [line for line in lines if line.startswith("p4_6")][0].split()[4:6] == ["on", "disk"]
        assert weights_source.requests == []
        assert not home.exists()

    def test_fetch_that_cannot_reach_brainglobe_names_the_atlas_and_the_command(
        self,
        brainglobe: BrainGlobe,
        config: str,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        brainglobe.online = False

        with caplog.at_level("ERROR", logger="belljar.cli"):
            code = main(["--config", config, "atlas", "fetch", "--age-range", "p7_10"])

        assert code == 1
        assert "demba_allen_seg_dev_mouse_p8_20um is not on this machine" in caplog.text
        assert "belljar atlas fetch --age-range p7_10" in caplog.text

    def test_age_range_beside_a_named_atlas_is_refused(
        self, tmp_path: Path, home: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        config = self._config(tmp_path, home, AtlasConfig(atlas_name="allen_mouse_10um"))

        with caplog.at_level("ERROR", logger="belljar.cli"):
            code = main(["--config", config, "atlas", "fetch", "--age-range", "p4_6"])

        assert code == 1
        assert "age_range is 'p4_6'" in caplog.text
        assert "atlas_name is 'allen_mouse_10um'" in caplog.text

    def test_age_range_that_does_not_exist_is_refused_by_the_parser(self) -> None:
        with pytest.raises(SystemExit) as exit_info:
            main(["atlas", "fetch", "--age-range", "p1_3"])

        assert exit_info.value.code == 2

    def test_atlas_needs_a_subcommand(self) -> None:
        with pytest.raises(SystemExit) as exit_info:
            main(["atlas"])

        assert exit_info.value.code == 2
