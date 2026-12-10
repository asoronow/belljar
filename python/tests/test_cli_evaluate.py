"""The ``belljar evaluate`` commands: their arguments, what they print and write, their codes."""

from __future__ import annotations

import csv
import json
from typing import TYPE_CHECKING, Any

import pytest

from belljar import cli
from belljar.atlas import factory as atlas_factory
from belljar.cli import main, parse_args
from belljar.config import AtlasConfig, BelljarConfig
from belljar.evaluation.align_run import GROUND_TRUTH_COLUMNS, SECTION_COLUMNS
from tests import alignment_synthetic as world
from tests import evaluation_synthetic as syn

if TYPE_CHECKING:
    from pathlib import Path

    from tests.atlas_source import BrainGlobe


def _errors(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [record.getMessage() for record in caplog.records if record.levelname == "ERROR"]


@pytest.fixture
def config(tmp_path: Path) -> str:
    """A configuration whose home directory is empty; the commands read nothing from it."""
    path = tmp_path / "config.json"
    BelljarConfig(home_dir=tmp_path / "home").save(path)
    return str(path)


@pytest.fixture
def brainglobe_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> str:
    """A configuration that names a BrainGlobe atlas, which cannot be loaded.

    The provider of the atlas is replaced by one that fails as a download
    without a network does, so nothing is asked of BrainGlobe.
    """

    class Unreachable:
        @property
        def structure_map(self) -> dict[int, dict[str, Any]]:
            raise ConnectionError("no route to the atlas server")

    monkeypatch.setattr(atlas_factory, "create_atlas_provider", lambda config: Unreachable())
    path = tmp_path / "brainglobe.json"
    BelljarConfig(
        home_dir=tmp_path / "home", atlas=AtlasConfig(atlas_name="allen_mouse_10um")
    ).save(path)
    return str(path)


@pytest.fixture
def synthetic_structures(monkeypatch: pytest.MonkeyPatch) -> None:
    """The structures of the synthetic cortex in the place of those of the configured atlas."""
    monkeypatch.setattr(cli, "_structure_map", lambda config: syn.synthetic_structure_map())


class TestArguments:
    def test_align_takes_the_run_alone_and_leaves_the_rest_out(self) -> None:
        args = parse_args(["evaluate", "align", "--align-dir", "/a"])

        assert (args.command, args.evaluate_command) == ("evaluate", "align")
        assert str(args.align_dir) == "/a"
        for omitted in ("input_dir", "ground_truth", "tissue_masks", "pixel_size_um", "compare"):
            assert getattr(args, omitted) is None, omitted
        assert args.output is None and args.recompute is False and args.polarity == "auto"

    def test_align_takes_every_input_it_scores_against(self) -> None:
        args = parse_args(
            [
                "evaluate",
                "align",
                "--align-dir",
                "/a",
                "--input-dir",
                "/i",
                "--ground-truth",
                "/g",
                "--tissue-masks",
                "/m",
                "--pixel-size-um",
                "0.65",
                "--compare",
                "/b",
                "--recompute",
                "--polarity",
                "brightfield",
                "--output",
                "/o",
            ]
        )

        assert [str(args.input_dir), str(args.ground_truth), str(args.tissue_masks)] == [
            "/i",
            "/g",
            "/m",
        ]
        assert args.pixel_size_um == 0.65 and str(args.compare) == "/b"
        assert args.recompute is True and args.polarity == "brightfield"
        assert str(args.output) == "/o"

    def test_align_needs_the_run(self, capsys: pytest.CaptureFixture[str]) -> None:
        with pytest.raises(SystemExit):
            parse_args(["evaluate", "align"])
        assert "--align-dir" in capsys.readouterr().err

    def test_count_needs_both_files(self, capsys: pytest.CaptureFixture[str]) -> None:
        with pytest.raises(SystemExit):
            parse_args(["evaluate", "count", "--counts", "/c.csv"])
        assert "--hand-counts" in capsys.readouterr().err

    def test_evaluate_needs_a_subcommand(self) -> None:
        with pytest.raises(SystemExit):
            parse_args(["evaluate"])

    @pytest.mark.parametrize("command", ["align", "count"])
    def test_help_says_that_a_brainglobe_atlas_of_the_configuration_is_loaded(
        self, command: str, capsys: pytest.CaptureFixture[str]
    ) -> None:
        with pytest.raises(SystemExit):
            parse_args(["evaluate", command, "--help"])

        said = " ".join(capsys.readouterr().out.split())
        assert (
            "a BrainGlobe atlas named there is loaded, and fetched by BrainGlobe when it is "
            "not on this machine"
        ) in said

    def test_help_of_align_says_that_a_pickle_is_read_as_an_array_and_nothing_else(
        self, capsys: pytest.CaptureFixture[str]
    ) -> None:
        with pytest.raises(SystemExit):
            parse_args(["evaluate", "align", "--help"])

        said = " ".join(capsys.readouterr().out.split())
        assert (
            "A .pkl file is read as an array and nothing else: one that names anything a "
            "pickle could run is passed over."
        ) in said
        assert "Its .pkl files are read as arrays and nothing else, like those of the run" in said

    def test_help_of_count_says_which_columns_the_hand_counts_need(
        self, capsys: pytest.CaptureFixture[str]
    ) -> None:
        with pytest.raises(SystemExit):
            parse_args(["evaluate", "count", "--help"])

        said = " ".join(capsys.readouterr().out.split())
        assert "'Region Acronym' or 'Region ID' for the region" in said
        assert "'Count' or 'Total Count' for the cells counted" in said
        assert "Totals table" in said


class TestStructuresOfABrainGlobeAtlas:
    @staticmethod
    def _config(tmp_path: Path) -> BelljarConfig:
        return BelljarConfig(
            home_dir=tmp_path / "home", atlas=AtlasConfig(atlas_name="allen_mouse_25um")
        )

    def test_atlas_that_is_not_on_this_machine_is_fetched_for_its_structures(
        self, brainglobe: BrainGlobe, tmp_path: Path
    ) -> None:
        structures = cli._structure_map(self._config(tmp_path))

        assert list(structures) == [0]
        assert brainglobe.downloaded == ["allen_mouse_25um"]

    def test_atlas_on_this_machine_is_read_without_a_download(
        self, brainglobe: BrainGlobe, tmp_path: Path
    ) -> None:
        brainglobe.place("allen_mouse_25um")
        brainglobe.online = False

        assert list(cli._structure_map(self._config(tmp_path))) == [0]
        assert brainglobe.loaded == ["allen_mouse_25um"] and brainglobe.downloaded == []

    def test_atlas_that_cannot_be_fetched_is_named_with_the_command_that_fetches_it(
        self, brainglobe: BrainGlobe, tmp_path: Path
    ) -> None:
        brainglobe.online = False

        with pytest.raises(cli.InputError) as raised:
            cli._structure_map(self._config(tmp_path))

        message = str(raised.value)
        assert "The structures of the atlas allen_mouse_25um could not be loaded" in message
        assert "whose atlas_name is allen_mouse_25um" in message


class TestEvaluateAlign:
    def test_run_with_reports_is_printed_and_written_with_the_atlas_of_the_settings(
        self,
        synthetic_align_run: world.Run,
        config: str,
        tmp_path: Path,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        output = tmp_path / "scores"

        code = main(
            [
                "--config",
                config,
                "evaluate",
                "align",
                "--align-dir",
                str(synthetic_align_run.output_dir),
                "--output",
                str(output),
            ]
        )

        assert code == 0
        printed = capsys.readouterr().out
        lines = printed.splitlines()
        assert [line.split()[0] for line in lines[1:4]] == sorted(world.ALIGNED)
        assert "3 sections scored inside tissue_reference_mask: 3 from their reports" in printed
        assert sorted(path.name for path in output.iterdir()) == ["sections.csv", "summary.json"]
        with open(output / "sections.csv", newline="", encoding="utf-8") as file:
            header, *rows = list(csv.reader(file))
        assert header == list(SECTION_COLUMNS) and len(rows) == len(world.ALIGNED)
        summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
        assert summary["sections"]["scored"] == len(world.ALIGNED)
        assert summary["align_dir"] == str(synthetic_align_run.output_dir)
        assert not (tmp_path / "home").exists()

    def test_nothing_is_written_without_an_output_directory(
        self,
        synthetic_align_run: world.Run,
        config: str,
        tmp_path: Path,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        before = sorted(path.name for path in synthetic_align_run.output_dir.iterdir())

        code = main(
            [
                "--config",
                config,
                "evaluate",
                "align",
                "--align-dir",
                str(synthetic_align_run.output_dir),
            ]
        )

        assert code == 0 and "sections scored" in capsys.readouterr().out
        assert sorted(path.name for path in synthetic_align_run.output_dir.iterdir()) == before
        assert sorted(path.name for path in tmp_path.iterdir()) == ["config.json"]

    def test_run_is_scored_against_hand_drawn_labels_and_compared_with_another(
        self,
        synthetic_structures: None,
        config: str,
        tmp_path: Path,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        names = ["s1", "s2"]
        here = syn.write_labels(tmp_path / "here", dict.fromkeys(names, 2))
        there = syn.write_labels(tmp_path / "there", dict.fromkeys(names, 6), pickled=True)
        output = tmp_path / "scores"

        code = main(
            [
                "--config",
                config,
                "evaluate",
                "align",
                "--align-dir",
                str(here),
                "--input-dir",
                str(syn.write_images(tmp_path / "images", names)),
                "--ground-truth",
                str(syn.write_hand_labels(tmp_path / "hand", names)),
                "--pixel-size-um",
                "2.5",
                "--compare",
                str(there),
                "--polarity",
                "fluorescence",
                "--output",
                str(output),
            ]
        )

        assert code == 0
        printed = capsys.readouterr().out
        assert f"compared with {there} on 2 sections in both" in printed
        assert sorted(path.name for path in output.iterdir()) == [
            "sections.csv",
            "sections_compared.csv",
            "summary.json",
        ]
        with open(output / "sections.csv", newline="", encoding="utf-8") as file:
            rows = list(csv.DictReader(file))
        assert list(rows[0]) == [*SECTION_COLUMNS, *GROUND_TRUTH_COLUMNS]
        assert float(rows[0]["dice_ctx_layer_4"]) == pytest.approx((20 - 2) / 20)
        assert float(rows[0]["hausdorff95_um_ctx_layer_4"]) == pytest.approx(2 * 2.5)
        summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
        assert summary["scored_against"]["pixel_size_um"] == 2.5
        assert summary["comparison"]["measures"]["mean_dice"]["a_wins"] == 2

    def test_section_that_cannot_be_scored_is_reported_and_the_code_is_still_0(
        self,
        synthetic_structures: None,
        config: str,
        tmp_path: Path,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        aligned = syn.write_labels(tmp_path / "aligned", {"s1": 0, "lost": 0})
        images = syn.write_images(tmp_path / "images", ["s1"])

        code = main(
            [
                "--config",
                config,
                "evaluate",
                "align",
                "--align-dir",
                str(aligned),
                "--input-dir",
                str(images),
                "--output",
                str(tmp_path / "scores"),
            ]
        )

        assert code == 0
        assert f"skipped lost: no image named lost in {images}" in capsys.readouterr().out
        summary = json.loads((tmp_path / "scores" / "summary.json").read_text(encoding="utf-8"))
        assert summary["sections"]["scored"] == 1
        assert list(summary["sections"]["skipped"]) == ["lost"]

    def test_run_of_which_no_section_can_be_scored_ends_with_1(
        self,
        synthetic_structures: None,
        config: str,
        tmp_path: Path,
        capsys: pytest.CaptureFixture[str],
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        aligned = syn.write_labels(tmp_path / "app", {"s1": 0}, pickled=True)

        code = main(["--config", config, "evaluate", "align", "--align-dir", str(aligned)])

        assert code == 1
        assert "skipped s1: the measures of the section have to be computed" in (
            capsys.readouterr().out
        )
        assert _errors(caplog) == [f"No section of {aligned} could be scored"]

    @pytest.mark.parametrize("size", ["inf", "nan", "0", "-2"])
    def test_pixel_size_that_is_no_finite_number_above_zero_ends_with_1(
        self,
        size: str,
        synthetic_align_run: world.Run,
        config: str,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        code = main(
            [
                "--config",
                config,
                "evaluate",
                "align",
                "--align-dir",
                str(synthetic_align_run.output_dir),
                f"--pixel-size-um={size}",
            ]
        )

        assert code == 1
        (error,) = _errors(caplog)
        assert error.startswith("the pixel size has to be a finite number above zero")

    def test_atlas_that_cannot_be_loaded_ends_with_1_and_is_named(
        self,
        synthetic_align_run: world.Run,
        brainglobe_config: str,
        capsys: pytest.CaptureFixture[str],
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        code = main(
            [
                "--config",
                brainglobe_config,
                "evaluate",
                "align",
                "--align-dir",
                str(synthetic_align_run.output_dir),
            ]
        )

        assert code == 1
        assert _errors(caplog) == [
            "The structures of the atlas allen_mouse_10um could not be loaded: "
            "ConnectionError: no route to the atlas server"
        ]
        assert capsys.readouterr().out == ""

    @pytest.mark.parametrize("made", [False, True], ids=["not there", "without labels"])
    def test_directory_that_is_no_align_run_ends_with_1_and_says_why(
        self,
        made: bool,
        config: str,
        tmp_path: Path,
        capsys: pytest.CaptureFixture[str],
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        aligned = tmp_path / "aligned"
        if made:
            aligned.mkdir()

        code = main(
            [
                "--config",
                config,
                "evaluate",
                "align",
                "--align-dir",
                str(aligned),
                "--output",
                str(tmp_path / "scores"),
            ]
        )

        assert code == 1
        (error,) = _errors(caplog)
        assert error.startswith(
            f"{aligned} holds the labels of no section" if made else f"not a directory: {aligned}"
        )
        assert capsys.readouterr().out == ""
        assert not (tmp_path / "scores").exists()


class TestEvaluateCount:
    COUNTS = (
        "s1\nRegion Acronym,Region Name,Area (px),Channel #0\nSS,Somatosensory,900,5\n"
        "MO,Somatomotor,400,3\n\n"
        "Totals\nRegion Acronym,Region Name,Count\nMO,Somatomotor,3\nSS,Somatosensory,5\n\n"
        "Colocalization Matrix (by Section)\ns1,Channel #0\nChannel #0,100.0\n"
    )
    COUNT_TABLE = (
        "section,region_id,acronym,name,parent_acronym,depth,is_leaf,channel,count,area_px,"
        "area_um2,density_per_mm2\n"
        "s1,453,SS,Somatosensory,,1,true,0,5,900,380.25,13149.2\n"
        "s1,500,MO,Somatomotor,,1,true,0,3,400,169,17751.5\n"
        "s1,0,outside,Outside tissue,,,,0,7,100,42.25,165680\n"
    )

    @pytest.fixture(params=[COUNTS, COUNT_TABLE], ids=["layout of earlier versions", "table"])
    def counts(self, request: pytest.FixtureRequest, tmp_path: Path) -> Path:
        path = tmp_path / "count_results.csv"
        path.write_text(request.param, encoding="utf-8")
        return path

    def test_counts_are_compared_printed_and_written(
        self, counts: Path, config: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        hand_counts = tmp_path / "hand.csv"
        hand_counts.write_text("Region Acronym,Count\nSS,4\nVIS,2\n", encoding="utf-8")

        code = main(
            [
                "--config",
                config,
                "evaluate",
                "count",
                "--counts",
                str(counts),
                "--hand-counts",
                str(hand_counts),
                "--output",
                str(tmp_path / "scores"),
            ]
        )

        assert code == 0
        printed = capsys.readouterr().out.splitlines()
        assert printed[1].split()[-4:] == ["5", "4", "1", "25.0%"]
        assert printed[-3:] == [
            "1 regions in both files",
            "only in the counts: MO (3)",
            "only in the hand counts: VIS (2)",
        ]
        with open(tmp_path / "scores" / "count_comparison.csv", newline="") as file:
            rows = list(csv.reader(file))
        assert [row[0] for row in rows] == ["Region Acronym", "SS", "MO", "VIS", "Total"]
        assert [row[-2] for row in rows[1:4]] == ["both", "counts", "hand counts"]

    def test_hand_counts_by_id_are_looked_up_in_the_atlas_of_the_settings(
        self, counts: Path, config: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        # 322 is the primary somatosensory area of the Allen atlas, acronym SSp.
        hand_counts = tmp_path / "hand.csv"
        hand_counts.write_text("Region ID,Count\n322,4\n", encoding="utf-8")

        code = main(
            [
                "--config",
                config,
                "evaluate",
                "count",
                "--counts",
                str(counts),
                "--hand-counts",
                str(hand_counts),
            ]
        )

        assert code == 0
        assert "only in the hand counts: SSp (4)" in capsys.readouterr().out
        assert sorted(path.name for path in tmp_path.iterdir()) == [
            "config.json",
            "count_results.csv",
            "hand.csv",
        ]

    def test_atlas_is_not_loaded_for_files_that_name_their_regions_by_acronym(
        self,
        counts: Path,
        brainglobe_config: str,
        tmp_path: Path,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        hand_counts = tmp_path / "hand.csv"
        hand_counts.write_text("Region Acronym,Count\nss,4\n", encoding="utf-8")

        code = main(
            [
                "--config",
                brainglobe_config,
                "evaluate",
                "count",
                "--counts",
                str(counts),
                "--hand-counts",
                str(hand_counts),
            ]
        )

        assert code == 0
        printed = capsys.readouterr().out.splitlines()
        # The name is the one the file of the count step gives the region.
        assert printed[1].split()[:2] == ["SS", "Somatosensory"]
        assert "matched whatever their case: SS (ss by hand)" in printed

    def test_atlas_that_cannot_be_loaded_for_ids_ends_with_1_and_is_named(
        self,
        counts: Path,
        brainglobe_config: str,
        tmp_path: Path,
        capsys: pytest.CaptureFixture[str],
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        hand_counts = tmp_path / "hand.csv"
        hand_counts.write_text("Region ID,Count\n322,4\n", encoding="utf-8")

        code = main(
            [
                "--config",
                brainglobe_config,
                "evaluate",
                "count",
                "--counts",
                str(counts),
                "--hand-counts",
                str(hand_counts),
                "--output",
                str(tmp_path / "scores"),
            ]
        )

        assert code == 1
        assert _errors(caplog) == [
            "The structures of the atlas allen_mouse_10um could not be loaded: "
            "ConnectionError: no route to the atlas server"
        ]
        assert capsys.readouterr().out == ""
        assert not (tmp_path / "scores").exists()

    def test_hand_counts_without_their_columns_end_with_1_and_name_what_is_missing(
        self, counts: Path, config: str, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        hand_counts = tmp_path / "hand.csv"
        hand_counts.write_text("Region,Cells\nSS,4\n", encoding="utf-8")

        code = main(
            [
                "--config",
                config,
                "evaluate",
                "count",
                "--counts",
                str(counts),
                "--hand-counts",
                str(hand_counts),
                "--output",
                str(tmp_path / "scores"),
            ]
        )

        assert code == 1
        assert _errors(caplog) == [
            "hand.csv has no column named Region Acronym or Region ID and no column named "
            "Count or Total Count; its columns are Region, Cells"
        ]
        assert not (tmp_path / "scores").exists()

    def test_file_that_is_not_there_ends_with_1(
        self, counts: Path, config: str, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        code = main(
            [
                "--config",
                config,
                "evaluate",
                "count",
                "--counts",
                str(counts),
                "--hand-counts",
                str(tmp_path / "nowhere.csv"),
            ]
        )

        assert code == 1
        assert "nowhere.csv" in _errors(caplog)[0]
