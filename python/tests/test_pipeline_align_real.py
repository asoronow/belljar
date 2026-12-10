"""The align step with the real atlas and the real models, against the registration fixtures.

Two sections, one intact and one damaged, go through the whole step from an image
file to the files in the output directory, and come out close to what was recorded
for them.

These tests need the fixture folder, the atlas files in ``~/.belljar/nrrd``, the
weights of both models and their libraries. They are skipped without any of them,
never download, and write only under the temporary directories of the test run.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import cv2
import numpy as np
import pytest
import torch

from belljar.config import AlignConfig, BelljarConfig, DenseRegistrationConfig
from belljar.evaluation.measures import tissue_reference_mask
from belljar.io.label_files import read_labels
from belljar.pipeline.align import AlignStep
from belljar.pipeline.params import AlignParams
from belljar.pipeline.progress import NoProgress
from belljar.registration.weights import REGISTRATION_WEIGHTS
from belljar.types import SliceAlignment, StepResult
from tests import registration_fixtures as fixtures
from tests import registration_recorded as recorded_runs

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = pytest.mark.slow

# An intact section and a damaged one, both among those whose exact labels were recorded.
INTACT, DAMAGED = "281", "R219_s010"
STEMS = (INTACT, DAMAGED)
SETTINGS = DenseRegistrationConfig(exact=True)
SETTINGS_OF_THE_CUT = recorded_runs.RECORDED_CUT_SETTINGS

# The step registers against the slice it cuts from the 8-bit file, a few grey levels off the
# slice the labels were recorded with, and builds of torch round the features of the model in
# their last bits. Every fit moves a little with both, as it does in the tests that align the
# same sections from the recorded slices, which hold them to these shares. Measured here:
# 0.024 of the labelled pixels of the intact section and 0.058 of those of the damaged one.
MAX_DIFFERING_SHARE_OF_LABELLED = {INTACT: 0.03, DAMAGED: 0.07}

# The measures of the report against the recorded ones. Both are taken inside the tissue
# thresholded from the image, so they are not equal only because the labels are not. The
# widest gaps measured
# are 0.0003 for the outline, 0.0004 for the coverage, 0.050 for the step, 0.003 for the layer
# 4 band, none for its offset, which moves in whole percents, 0.001 for the granule layer,
# 0.006 for the pooled layer contrast, 0.010 for the variance explained and 0.002 for the edge
# alignment.
MAX_MEASURE_DIFFERENCE = {
    "outline": 0.005,
    "coverage": 0.005,
    "step": 0.1,
    "l4_band": 0.02,
    "l4_offset": 1.0,
    "granule": 0.05,
    "l23_l1": 0.03,
    "variance_explained": 0.03,
    "edge_alignment": 0.02,
}


def _alignment(name: str, row: dict[str, Any]) -> SliceAlignment:
    """The alignment a manifest row states; the offset it names is already in the Nissl file."""
    stated = row["slice"]
    return SliceAlignment(
        section_name=name,
        ap_position=stated["ap"],
        x_angle=stated["x_angle"],
        y_angle=stated["y_angle"],
        region=stated["region"],
        hemisphere=stated["hemisphere"],
        tilt_model=stated["tilt"],
    )


@pytest.fixture(scope="module")
def manifest() -> fixtures.RegistrationManifest:
    return recorded_runs.manifest()


@dataclass(frozen=True, eq=False)
class Run:
    """The step run over the two sections."""

    result: StepResult
    output_dir: Path
    sections: dict[str, fixtures.FixtureSection]
    threads_before: int
    threads_after: int

    def report(self, stem: str) -> dict[str, Any]:
        text = (self.output_dir / f"Report_{stem}.json").read_text(encoding="utf-8")
        return json.loads(text)

    def labels(self, stem: str) -> np.ndarray:
        return read_labels(self.output_dir / f"Annotation_{stem}.tif")


class TestStep:
    @pytest.fixture(scope="class")
    def run(
        self,
        real_atlas_home: Path,
        manifest: fixtures.RegistrationManifest,
        tmp_path_factory: pytest.TempPathFactory,
    ) -> Run:
        pytest.importorskip("segment_anything", exc_type=ImportError)
        pytest.importorskip("timm", exc_type=ImportError)
        models_dir = real_atlas_home / "models"
        models_dir.mkdir(exist_ok=True)
        for weight in REGISTRATION_WEIGHTS:
            link = models_dir / weight.file_name
            if not link.is_symlink():
                link.symlink_to(recorded_runs.weights_file(weight).resolve())

        folder = tmp_path_factory.mktemp("step")
        (folder / "sections").mkdir()
        sections = {
            stem: fixtures.load_section(manifest.exact[stem].section, manifest) for stem in STEMS
        }
        for stem, section in sections.items():
            assert cv2.imwrite(str(folder / "sections" / f"{stem}.png"), section.tissue)
        params = AlignParams(
            input_dir=folder / "sections",
            output_dir=folder / "aligned",
            alignments=[
                _alignment(stem, section.manifest_row) for stem, section in sections.items()
            ],
        )
        config = BelljarConfig(
            home_dir=real_atlas_home,
            dense_registration=SETTINGS,
            atlas_cut=SETTINGS_OF_THE_CUT,
            align=AlignConfig(fetch_weights=False),
        )

        threads_before = torch.get_num_threads()
        result = AlignStep(config).run(NoProgress(), params)
        return Run(
            result=result,
            output_dir=folder / "aligned",
            sections=sections,
            threads_before=threads_before,
            threads_after=torch.get_num_threads(),
        )

    def test_both_sections_are_aligned_by_the_dense_registration(self, run: Run) -> None:
        result = run.result

        assert result.success and result.errors == []
        assert result.warnings == []
        assert result.metrics["sections_processed"] == result.metrics["sections_total"] == 2
        assert result.metrics["method"] == "dense"
        assert [row["section"] for row in result.metrics["per_section"]] == list(STEMS)
        assert run.threads_after == run.threads_before

    @pytest.mark.parametrize("stem", STEMS)
    def test_recorded_labels_are_reproduced(self, run: Run, stem: str) -> None:
        labels, recorded = run.labels(stem), fixtures.load_exact_labels(stem)
        assert labels.dtype == np.uint32 and recorded.any()

        differing = labels != recorded
        labelled = (labels > 0) | (recorded > 0)
        assert differing.sum() <= MAX_DIFFERING_SHARE_OF_LABELLED[stem] * labelled.sum()

    @pytest.mark.parametrize("stem", STEMS)
    def test_recorded_measures_are_reproduced_by_the_report(
        self, run: Run, manifest: fixtures.RegistrationManifest, stem: str
    ) -> None:
        section, recorded = run.sections[stem], manifest.exact[stem].scores
        # A plate of the Allen set was scored inside the mask thresholded from its image, and a
        # section of a brain inside the mask stored with it, which is the same mask.
        if section.tissue_mask is not None:
            np.testing.assert_array_equal(
                section.tissue_mask, tissue_reference_mask(section.tissue)
            )

        measures = run.report(stem)["measures"]

        for name, bound in MAX_MEASURE_DIFFERENCE.items():
            assert measures[name] == pytest.approx(recorded[name], abs=bound), name
        # Every piece of the tissue is labelled: the two coverages are of two masks, and both
        # are high.
        assert measures["coverage"] > 0.95
        assert run.report(stem)["alignment"]["tissue_coverage"] > 0.95
