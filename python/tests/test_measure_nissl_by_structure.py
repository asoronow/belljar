"""``scripts/measure_nissl_by_structure.py`` on small volumes, and the table it made."""

from __future__ import annotations

import importlib.util
import json
import sys
from importlib import resources
from pathlib import Path
from typing import TYPE_CHECKING, Any

import nrrd
import numpy as np
import pytest

from belljar.atlas import files as atlas_files
from belljar.atlas.painted_reference import structure_intensities

if TYPE_CHECKING:
    from types import ModuleType

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "measure_nissl_by_structure.py"
TABLE = "data/allen_ccfv3_2022_nissl_by_structure.json"
CREDIT = "data/allen_ccfv3_2022_nissl_by_structure.txt"


@pytest.fixture(scope="module")
def script() -> ModuleType:
    spec = importlib.util.spec_from_file_location("measure_nissl_by_structure", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _volumes() -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]:
    annotation = np.zeros((3, 4, 5), np.uint32)
    annotation[0, :2] = 7
    annotation[1:, :, :2] = 614454277
    annotation[2, 3, 4] = 7
    nissl = np.arange(60, dtype=np.uint8).reshape(3, 4, 5)
    return annotation, nissl


class TestMeanByStructure:
    def test_mean_is_taken_over_every_voxel_of_an_id_and_none_over_the_background(
        self, script: ModuleType
    ) -> None:
        annotation, nissl = _volumes()

        means = script.mean_by_structure(annotation, nissl)

        assert list(means) == [7, 614454277]
        assert means[7] == round(float(nissl[annotation == 7].mean()), 4)
        assert means[614454277] == round(float(nissl[annotation == 614454277].mean()), 4)

    def test_volumes_on_different_grids_are_refused(self, script: ModuleType) -> None:
        annotation, nissl = _volumes()

        with pytest.raises(ValueError, match="same grid"):
            script.mean_by_structure(annotation, nissl[:, :, :4])


class TestCommand:
    @staticmethod
    def _files(folder: Path) -> tuple[Path, Path]:
        annotation, nissl = _volumes()
        nrrd.write(str(folder / "annotation.nrrd"), annotation)
        nrrd.write(str(folder / "nissl.nrrd"), nissl)
        return folder / "annotation.nrrd", folder / "nissl.nrrd"

    def test_table_is_written_where_asked_and_nowhere_else(
        self, script: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        home = tmp_path / "home"
        home.mkdir()
        monkeypatch.setenv("HOME", str(home))
        volumes = tmp_path / "volumes"
        volumes.mkdir()
        annotation, nissl = self._files(volumes)
        output = tmp_path / "out" / "table.json"
        output.parent.mkdir()

        code = script.main(
            ["--annotation", str(annotation), "--nissl", str(nissl), "--output", str(output)]
            + ["--any-file"]
        )

        assert code == 0
        labels, grey = _volumes()
        assert json.loads(output.read_text(encoding="utf-8")) == {
            "7": round(float(grey[labels == 7].mean()), 4),
            "614454277": round(float(grey[labels == 614454277].mean()), 4),
        }
        assert list(home.iterdir()) == []
        assert [path.name for path in output.parent.iterdir()] == ["table.json"]

    def test_file_that_is_not_the_registered_one_is_refused(
        self, script: ModuleType, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        annotation, nissl = self._files(tmp_path)
        output = tmp_path / "table.json"

        code = script.main(
            ["--annotation", str(annotation), "--nissl", str(nissl), "--output", str(output)]
        )

        assert code == 1
        assert "is not annotation_10.nrrd as it is registered" in capsys.readouterr().err
        assert not output.exists()


class TestPackagedTable:
    def test_credit_travels_beside_the_table(self) -> None:
        data = resources.files("belljar.atlas")
        credit = data.joinpath(CREDIT).read_text(encoding="utf-8")

        assert data.joinpath(TABLE).is_file()
        assert "https://doi.org/10.5281/zenodo.14034334" in credit
        assert "Creative Commons Attribution 4.0 International" in credit
        assert "https://alleninstitute.org/terms-of-use/" in credit
        assert atlas_files.AVERAGED_NISSL.sha256 in credit
        assert atlas_files.ANNOTATION_2022.sha256 in credit
        assert "divided by the number of those voxels" in credit

    @pytest.mark.slow
    def test_script_makes_the_packaged_table_from_the_registered_files(
        self, script: ModuleType, tmp_path: Path
    ) -> None:
        source = Path.home() / ".belljar" / "nrrd"
        files = [
            source / file.file_name
            for file in (atlas_files.ANNOTATION_2022, atlas_files.AVERAGED_NISSL)
        ]
        if not all(path.is_file() for path in files):
            pytest.skip(f"atlas files not in {source}")
        output = tmp_path / "table.json"

        code = script.main(
            ["--annotation", str(files[0]), "--nissl", str(files[1]), "--output", str(output)]
        )

        assert code == 0
        packaged = resources.files("belljar.atlas").joinpath(TABLE).read_text(encoding="utf-8")
        assert output.read_text(encoding="utf-8") == packaged
        assert {int(key) for key in json.loads(packaged)} == set(structure_intensities())
