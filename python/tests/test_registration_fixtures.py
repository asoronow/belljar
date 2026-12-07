"""Tests for the registration fixture loader, on a miniature fixture folder."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from tests.registration_fixtures import (
    FIXTURES_ENV,
    Floors,
    Tear,
    Tolerances,
    fixtures_dir,
    iter_sections,
    load_exact_labels,
    load_manifest,
    load_section,
    load_structure_map,
    registration_fixtures_dir,
)

FLOORS = {
    "allen_mean_dice_min": 0.77,
    "allen_plate_dice_below_v10_max": 0.005,
    "allen_jaggedness_max_px": 0.2,
    "r309_mean_outline_min": 0.97,
    "r309_damaged_cut_outline_min": 0.98,
    "r309_coverage_min_every_section": 0.9,
    "brains_mean_outline_min": 0.97,
    "brains_outline_below_v10_max": 0.0,
    "untouched_plates_cut_on_vs_off_dice_within": 0.003,
    "cut_fires_on_no_untouched_plate_except": ["382"],
    "torn_mean_dice_cut_below_no_cut_max": 0.003,
    "torn_plates_without_cut_max": 0,
    "torn_labels_on_channel_share_max": 0.2,
}
TOLERANCES = {
    "repeat_run_changed_px_intact_max": 0.02,
    "repeat_run_changed_px_damaged_max": 0.05,
    "repeat_run_mean_dice_within": 0.001,
}
TORN_ROW = {
    "set": "torn",
    "file": "torn/281.npz",
    "source": "allen_281",
    "shift": {"dy": 16, "dx": 23, "px": 28},
    "channel_px": 3667,
}


def _image(value: int, dtype: type = np.uint8) -> np.ndarray:
    return np.full((6, 4), value, dtype=dtype)


@pytest.fixture
def fixture_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A fixtures folder with one Allen plate, one torn, two brain sections and one exact entry."""
    root = tmp_path / "fixtures"
    registration = root / "registration"
    (registration / "allen").mkdir(parents=True)
    (registration / "torn").mkdir()
    (registration / "brains" / "R219").mkdir(parents=True)
    (registration / "exact").mkdir()

    np.savez_compressed(
        registration / "allen" / "281.npz",
        tissue=_image(1),
        atlas=_image(2),
        labels=_image(3, np.uint32),
        hand_labels=_image(4, np.uint32),
    )
    np.savez_compressed(
        registration / "torn" / "281.npz",
        tissue=_image(5),
        atlas=_image(2),
        labels=_image(3, np.uint32),
        hand_labels=_image(6, np.uint32),
        channel=_image(1, np.bool_),
    )
    for stem, value in (("R219_s010", 10), ("R219_s011", 20)):
        np.savez_compressed(
            registration / "brains" / "R219" / f"{stem}.npz",
            tissue=_image(value),
            atlas=_image(value + 1),
            labels=_image(value + 2, np.uint32),
            tissue_mask=_image(1, np.bool_),
        )
    np.savez_compressed(registration / "exact" / "281.npz", labels=_image(9, np.uint32))

    manifest = {
        "sections": {
            "allen_281": {"set": "allen", "file": "allen/281.npz", "v10": {"dice": 0.7}},
            "R219_R219_s010": {"set": "R219", "file": "brains/R219/R219_s010.npz"},
            "R219_R219_s011": {"set": "R219", "file": "brains/R219/R219_s011.npz"},
            "torn_281": TORN_ROW,
        },
        "floors": FLOORS,
        "tolerances": TOLERANCES,
        "exact": {"281": {"section": "allen_281", "scores": {"outline": 0.975}}},
    }
    (registration / "manifest.json").write_text(json.dumps(manifest))
    structure_map = {
        "997": {"name": "root", "acronym": "root", "id_path": "997"},
        "315": {"name": "Isocortex", "acronym": "Isocortex", "id_path": "997/8/315"},
    }
    (registration / "structure_map.json").write_text(json.dumps(structure_map))

    monkeypatch.setenv(FIXTURES_ENV, str(root))
    return root


class TestFixturesDir:
    def test_defaults_to_the_home_folder(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv(FIXTURES_ENV, raising=False)
        assert fixtures_dir() == Path.home() / ".belljar" / "fixtures"

    def test_environment_variable_overrides(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv(FIXTURES_ENV, str(tmp_path / "elsewhere"))
        assert fixtures_dir() == tmp_path / "elsewhere"

    def test_registration_folder(self, fixture_root: Path) -> None:
        assert registration_fixtures_dir() == fixture_root / "registration"


class TestMissingFixtures:
    @pytest.fixture(autouse=True)
    def _absent_folder(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        self.missing = tmp_path / "nowhere"
        monkeypatch.setenv(FIXTURES_ENV, str(self.missing))

    def test_every_loader_names_the_missing_folder(self) -> None:
        expected = str(self.missing / "registration")
        loaders = (
            registration_fixtures_dir,
            load_manifest,
            load_structure_map,
            lambda: load_section("allen_281"),
            lambda: iter_sections("allen"),
            lambda: load_exact_labels("281"),
        )
        for loader in loaders:
            with pytest.raises(FileNotFoundError) as raised:
                loader()
            assert expected in str(raised.value)
            assert FIXTURES_ENV in str(raised.value)

    def test_folder_without_a_manifest(self) -> None:
        (self.missing / "registration").mkdir(parents=True)
        with pytest.raises(FileNotFoundError, match="manifest.json"):
            load_manifest()


class TestLoadStructureMap:
    def test_keys_are_ints(self, fixture_root: Path) -> None:
        structure_map = load_structure_map()
        assert set(structure_map) == {997, 315}
        assert structure_map[315]["name"] == "Isocortex"
        assert structure_map[315]["id_path"] == "997/8/315"


class TestLoadManifest:
    def test_floors_and_tolerances_are_typed(self, fixture_root: Path) -> None:
        manifest = load_manifest()

        assert isinstance(manifest.floors, Floors)
        assert manifest.floors.allen_mean_dice_min == 0.77
        assert manifest.floors.allen_plate_dice_below_v10_max == 0.005
        assert manifest.floors.allen_jaggedness_max_px == 0.2
        assert manifest.floors.r309_mean_outline_min == 0.97
        assert manifest.floors.r309_damaged_cut_outline_min == 0.98
        assert manifest.floors.r309_coverage_min_every_section == 0.9
        assert manifest.floors.brains_mean_outline_min == 0.97
        assert manifest.floors.brains_outline_below_v10_max == 0.0
        assert manifest.floors.untouched_plates_cut_on_vs_off_dice_within == 0.003
        assert manifest.floors.cut_fires_on_no_untouched_plate_except == ("382",)
        assert manifest.floors.torn_mean_dice_cut_below_no_cut_max == 0.003
        assert manifest.floors.torn_plates_without_cut_max == 0
        assert manifest.floors.torn_labels_on_channel_share_max == 0.2

        assert isinstance(manifest.tolerances, Tolerances)
        assert manifest.tolerances.repeat_run_changed_px_intact_max == 0.02
        assert manifest.tolerances.repeat_run_changed_px_damaged_max == 0.05
        assert manifest.tolerances.repeat_run_mean_dice_within == 0.001

    def test_sections_and_exact_entries(self, fixture_root: Path) -> None:
        manifest = load_manifest()
        assert list(manifest.sections) == [
            "allen_281",
            "R219_R219_s010",
            "R219_R219_s011",
            "torn_281",
        ]
        assert manifest.sections["allen_281"]["v10"] == {"dice": 0.7}
        assert manifest.set_names == ("allen", "R219", "torn")
        assert list(manifest.exact) == ["281"]
        assert manifest.exact["281"].section == "allen_281"
        assert manifest.exact["281"].scores == {"outline": 0.975}

    @staticmethod
    def _restate(fixture_root: Path, block: str, change: dict[str, Any]) -> None:
        """Write the manifest again with keys of a block changed, or left out where None."""
        path = fixture_root / "registration" / "manifest.json"
        manifest = json.loads(path.read_text())
        for name, value in change.items():
            if value is None:
                del manifest[block][name]
            else:
                manifest[block][name] = value
        path.write_text(json.dumps(manifest))

    @pytest.mark.parametrize(
        ("block", "name"),
        [
            ("floors", "allen_mean_dice_min"),
            ("floors", "cut_fires_on_no_untouched_plate_except"),
            ("floors", "torn_labels_on_channel_share_max"),
            ("tolerances", "repeat_run_mean_dice_within"),
        ],
    )
    def test_a_missing_floor_or_tolerance_is_refused_by_its_name(
        self, fixture_root: Path, block: str, name: str
    ) -> None:
        self._restate(fixture_root, block, {name: None})

        with pytest.raises(ValueError, match=f"the manifest states no {name} under {block}"):
            load_manifest()

    @pytest.mark.parametrize(
        ("block", "name", "stated", "expected"),
        [
            ("floors", "torn_plates_without_cut_max", 1.0, "a whole number"),
            ("floors", "torn_plates_without_cut_max", True, "a whole number"),
            ("floors", "allen_mean_dice_min", True, "a finite number"),
            ("floors", "allen_mean_dice_min", "0.77", "a finite number"),
            ("floors", "brains_outline_below_v10_max", float("nan"), "a finite number"),
            ("floors", "cut_fires_on_no_untouched_plate_except", "382", "a list of names"),
            ("floors", "cut_fires_on_no_untouched_plate_except", [382], "a list of names"),
            ("tolerances", "repeat_run_mean_dice_within", False, "a finite number"),
        ],
    )
    def test_a_floor_or_tolerance_of_another_kind_than_its_field_is_refused(
        self, fixture_root: Path, block: str, name: str, stated: Any, expected: str
    ) -> None:
        self._restate(fixture_root, block, {name: stated})

        with pytest.raises(ValueError) as raised:
            load_manifest()

        assert str(raised.value).startswith(f"{block}.{name} of the manifest is ")
        assert str(raised.value).endswith(f", where {expected} is expected")

    def test_whole_numbers_are_numbers_and_the_count_stays_whole(self, fixture_root: Path) -> None:
        self._restate(fixture_root, "floors", {"brains_outline_below_v10_max": 0})

        floors = load_manifest().floors

        assert floors.brains_outline_below_v10_max == 0
        assert type(floors.torn_plates_without_cut_max) is int


class TestSections:
    def test_allen_plate_carries_hand_labels(self, fixture_root: Path) -> None:
        section = load_section("allen_281")

        assert section.key == "allen_281"
        assert section.set_name == "allen"
        assert section.stem == "281"
        assert section.manifest_row["v10"] == {"dice": 0.7}
        assert section.tissue.dtype == np.uint8
        assert np.all(section.tissue == 1)
        assert np.all(section.atlas == 2)
        assert np.all(section.labels == 3)
        assert section.hand_labels is not None
        assert np.all(section.hand_labels == 4)
        assert section.tissue_mask is None
        assert section.channel is None and section.tear is None

    def test_torn_plate_carries_hand_labels_its_channel_and_its_tear(
        self, fixture_root: Path
    ) -> None:
        section = load_section("torn_281")

        assert section.set_name == "torn"
        assert section.stem == "281"
        assert np.all(section.tissue == 5)
        assert np.all(section.atlas == 2)
        assert np.all(section.labels == 3)
        assert section.hand_labels is not None
        assert np.all(section.hand_labels == 6)
        assert section.tissue_mask is None
        assert section.channel is not None
        assert section.channel.dtype == bool and section.channel.all()
        assert section.tear == Tear(
            source="allen_281",
            shift_rows=16,
            shift_columns=23,
            shift_px=28,
            channel_px=3667,
        )
        assert [section.key for section in iter_sections("torn")] == ["torn_281"]

    def test_torn_plate_whose_row_does_not_state_its_tear_is_refused(
        self, fixture_root: Path
    ) -> None:
        path = fixture_root / "registration" / "manifest.json"
        manifest = json.loads(path.read_text())
        del manifest["sections"]["torn_281"]["shift"]
        path.write_text(json.dumps(manifest))

        with pytest.raises(KeyError, match="shift"):
            load_section("torn_281")

    def test_brain_section_carries_a_tissue_mask(self, fixture_root: Path) -> None:
        section = load_section("R219_R219_s010")

        assert section.set_name == "R219"
        assert section.stem == "R219_s010"
        assert section.hand_labels is None
        assert section.channel is None and section.tear is None
        assert section.tissue_mask is not None
        assert section.tissue_mask.dtype == bool
        assert section.tissue_mask.all()

    def test_unknown_section(self, fixture_root: Path) -> None:
        with pytest.raises(KeyError, match="allen_999"):
            load_section("allen_999")

    def test_iterates_one_set_in_manifest_order(self, fixture_root: Path) -> None:
        sections = list(iter_sections("R219"))
        assert [section.key for section in sections] == ["R219_R219_s010", "R219_R219_s011"]
        assert [int(section.tissue[0, 0]) for section in sections] == [10, 20]
        assert [section.key for section in iter_sections("allen")] == ["allen_281"]

    def test_unknown_set_lists_the_known_ones(self, fixture_root: Path) -> None:
        with pytest.raises(ValueError, match=r"R236.*allen.*R219.*torn"):
            iter_sections("R236")

    def test_missing_section_file_is_named(self, fixture_root: Path) -> None:
        (fixture_root / "registration" / "allen" / "281.npz").unlink()
        with pytest.raises(FileNotFoundError, match="281.npz"):
            load_section("allen_281")


class TestExactLabels:
    def test_loads_the_labels(self, fixture_root: Path) -> None:
        labels = load_exact_labels("281")
        assert labels.dtype == np.uint32
        assert np.all(labels == 9)

    def test_unknown_stem_is_named(self, fixture_root: Path) -> None:
        with pytest.raises(FileNotFoundError, match="R999.npz"):
            load_exact_labels("R999")
