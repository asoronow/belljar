"""The align step with the real atlas and the real models, against the registration fixtures.

    slices  Every section of the fixtures names the plane its atlas slice was
            cut along. The slice the step cuts for it from the atlas files
            must carry the fixture's labels exactly and its reference within
            the rounding of the file.
    step    Two sections, one intact and one damaged, go through the whole
            step from an image file to the files in the output directory, and
            come out close to what was recorded for them.

These tests need the fixture folder, the atlas files in ``~/.belljar/nrrd``,
and for the step the weights of both models and their libraries. They are
skipped without any of them, never download, and write only under the
temporary directories of the test run.
"""

from __future__ import annotations

import dataclasses
import json
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import cv2
import numpy as np
import pytest
import torch

from belljar.atlas.file_provider import FileAtlasProvider
from belljar.atlas.files import ANNOTATION_2022, AVERAGED_NISSL
from belljar.atlas.section_slice import slice_for_alignment
from belljar.config import AlignConfig, BelljarConfig, DenseRegistrationConfig
from belljar.evaluation.measures import section_measures, tissue_reference_mask
from belljar.evaluation.structures import StructureGroups
from belljar.io.label_files import read_labels
from belljar.pipeline import section_alignment
from belljar.pipeline.align import AlignStep
from belljar.pipeline.params import AlignParams
from belljar.pipeline.progress import NoProgress
from belljar.pipeline.section_alignment import section_summary
from belljar.registration.atlas_cut import Candidate, clear_gaps
from belljar.registration.labels import sample_labels, smooth_labels
from belljar.registration.refine import sample_image
from belljar.registration.weights import REGISTRATION_WEIGHTS
from belljar.types import ADULT_POSITION_ATLAS, SliceAlignment, StepResult
from tests import registration_fixtures as fixtures
from tests import registration_recorded as recorded_runs

if TYPE_CHECKING:
    from pathlib import Path

    from belljar.atlas.section_slice import AtlasSlice
    from belljar.registration.section import SectionAlignment

pytestmark = pytest.mark.slow

# The file holds the averaged Nissl in 8 bits and the fixture slices were stretched from the
# 16-bit volume, so a stretched slice differs from its fixture by the rounding of the file and
# no more: by 1.5 grey levels on average at most, and by 4 at most on any pixel.
MAX_MEAN_GREY_DIFFERENCE = 2.0
MAX_GREY_DIFFERENCE = 5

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


class TestSlices:
    @pytest.fixture(scope="class")
    def differences(
        self, real_atlas_home: Path, manifest: fixtures.RegistrationManifest
    ) -> dict[str, dict[str, Any]]:
        """Per section: whether its labels are the fixture's, and how far its reference is off."""
        config = BelljarConfig(home_dir=real_atlas_home)
        atlas = FileAtlasProvider(config)
        measured: dict[str, dict[str, Any]] = {}
        for key, row in manifest.sections.items():
            section = fixtures.load_section(key, manifest)
            cut = slice_for_alignment(atlas, _alignment(key, row), config.atlas.cerebrum_parent_ids)
            same_grid = cut.labels.shape == section.labels.shape
            grey = np.abs(cut.reference.astype(int) - section.atlas.astype(int))
            measured[key] = {
                "stated": row["slice"],
                "labels_identical": same_grid and np.array_equal(cut.labels, section.labels),
                "mean_grey_difference": float(grey.mean()),
                "max_grey_difference": int(grey.max()),
            }
        return measured

    def test_fixtures_hold_tilted_sections_and_sections_restricted_to_a_region(
        self, differences: dict[str, dict[str, Any]]
    ) -> None:
        stated = [row["stated"] for row in differences.values()]

        assert len(stated) > 80
        assert {row["tilt"] for row in stated} == {"linear"}
        assert sum(row["x_angle"] != 0 or row["y_angle"] != 0 for row in stated) > 40
        assert sum(row["y_angle"] != 0 for row in stated) > 10
        assert {row["region"] for row in stated} == {"A", "C"}

    def test_label_slice_of_every_section_is_the_one_of_its_fixture(
        self, differences: dict[str, dict[str, Any]]
    ) -> None:
        assert [key for key, row in differences.items() if not row["labels_identical"]] == []

    def test_reference_slice_of_every_section_is_within_a_few_grey_levels_of_its_fixture(
        self, differences: dict[str, dict[str, Any]]
    ) -> None:
        too_far = {
            key: (row["mean_grey_difference"], row["max_grey_difference"])
            for key, row in differences.items()
            if row["mean_grey_difference"] >= MAX_MEAN_GREY_DIFFERENCE
            or row["max_grey_difference"] > MAX_GREY_DIFFERENCE
        }

        assert too_far == {}


def _cut_of(alignment: SectionAlignment) -> np.ndarray:
    """The atlas pixels erased from the slice the labels of an alignment were looked up in.

    None when the atlas was not cut, or was and the registration to the whole
    atlas was kept.
    """
    if alignment.cut is None or alignment.report.candidate is Candidate.FIRST:
        return np.zeros(alignment.registration.atlas.shape, bool)
    return alignment.cut


@dataclass(frozen=True, eq=False)
class Run:
    """The step run over the two sections."""

    result: StepResult
    output_dir: Path
    sections: dict[str, fixtures.FixtureSection]
    slices: dict[str, AtlasSlice]
    alignments: dict[str, SectionAlignment]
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

        # The alignments are kept as the step makes them: the files hold the labels and the
        # atlas image, and not the map both came through.
        made: list[SectionAlignment] = []
        align_section = section_alignment.align_section

        def keeping(*arguments: Any, **keywords: Any) -> SectionAlignment:
            made.append(align_section(*arguments, **keywords))
            return made[-1]

        threads_before = torch.get_num_threads()
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(section_alignment, "align_section", keeping)
            result = AlignStep(config).run(NoProgress(), params)
        atlas = FileAtlasProvider(config)
        slices = {
            row.section_name: slice_for_alignment(atlas, row, config.atlas.cerebrum_parent_ids)
            for row in params.alignments
        }
        return Run(
            result=result,
            output_dir=folder / "aligned",
            sections=sections,
            slices=slices,
            alignments=dict(zip(STEMS, made, strict=True)),
            threads_before=threads_before,
            threads_after=torch.get_num_threads(),
        )

    @pytest.fixture(scope="class")
    def groups(self) -> StructureGroups:
        return StructureGroups.from_structure_map(fixtures.load_structure_map())

    def test_both_sections_are_aligned_by_the_dense_registration(self, run: Run) -> None:
        result = run.result

        assert result.success and result.errors == []
        assert result.warnings == []
        assert result.metrics["sections_processed"] == result.metrics["sections_total"] == 2
        assert result.metrics["method"] == "dense"
        assert [row["section"] for row in result.metrics["per_section"]] == list(STEMS)
        assert run.threads_after == run.threads_before

    def test_every_file_of_both_sections_is_written(self, run: Run) -> None:
        assert sorted(path.name for path in run.output_dir.iterdir()) == sorted(
            f"{kind}_{stem}.{extension}"
            for stem in STEMS
            for kind, extension in [
                ("Annotation", "npy"),
                ("Atlas", "png"),
                ("Label", "png"),
                ("Composite", "png"),
                ("Masks", "npz"),
                ("Report", "json"),
            ]
        )

    @pytest.mark.parametrize("stem", STEMS)
    def test_recorded_labels_are_reproduced(self, run: Run, stem: str) -> None:
        labels, recorded = run.labels(stem), fixtures.load_exact_labels(stem)
        assert labels.dtype == np.uint32 and recorded.any()

        differing = labels != recorded
        labelled = (labels > 0) | (recorded > 0)
        assert differing.sum() <= MAX_DIFFERING_SHARE_OF_LABELLED[stem] * labelled.sum()

    @pytest.mark.parametrize("stem", STEMS)
    def test_labels_are_taken_from_the_recorded_registration_and_refined(
        self, run: Run, stem: str
    ) -> None:
        info = json.loads(recorded_runs.recorded_file(stem, "info.json").read_text("utf-8"))
        alignment = run.report(stem)["alignment"]

        assert alignment["candidate"] == (info["cut_used"] or "first")
        assert (alignment["cut_px"] > 0) == bool(info["cut_px"])
        assert alignment["refined"] is True
        assert alignment["used_affine_fallback"] is False
        assert alignment["final_folding"] < SETTINGS.folding_check

    def test_atlas_was_cut_for_the_damaged_section_alone(self, run: Run) -> None:
        with np.load(run.output_dir / f"Masks_{INTACT}.npz") as masks:
            assert sorted(masks.files) == ["gaps", "outline", "tissue"]
        with np.load(run.output_dir / f"Masks_{DAMAGED}.npz") as masks:
            assert sorted(masks.files) == ["cut", "gaps", "outline", "tissue"]
            assert masks["cut"].shape == run.sections[DAMAGED].labels.shape
            assert masks["cut"].sum() == run.report(DAMAGED)["alignment"]["cut_px"]
            assert masks["tissue"].shape == run.sections[DAMAGED].tissue.shape
            assert masks["gaps"].sum() > 0.05 * masks["tissue"].sum()
        damage = {stem: run.report(stem)["alignment"]["damage"] for stem in STEMS}
        assert damage[INTACT] < SETTINGS_OF_THE_CUT.min_damage <= damage[DAMAGED]

    @pytest.mark.parametrize("stem", STEMS)
    def test_measures_of_the_report_are_taken_inside_the_tissue_thresholded_from_the_image(
        self, run: Run, groups: StructureGroups, stem: str
    ) -> None:
        report, tissue = run.report(stem), run.sections[stem].tissue
        with np.load(run.output_dir / f"Masks_{stem}.npz") as masks:
            found_by_the_registration = masks["tissue"]

        # The image is a fluorescence image of 8 bits, so it is registered as it is stored.
        assert report["polarity"]["polarity"] == "fluorescence"
        assert report["measures_mask"] == "tissue_reference_mask"
        assert report["measures"] == section_measures(
            tissue, run.labels(stem), tissue_reference_mask(tissue), groups
        ).to_dict()
        assert report["measures"] != section_measures(
            tissue, run.labels(stem), found_by_the_registration, groups
        ).to_dict()
        assert report["check_folding"] is False and report["check_position"] is False
        assert section_summary(report) in run.result.metrics["per_section"]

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

    @pytest.mark.parametrize("stem", STEMS)
    def test_atlas_image_is_the_reference_slice_through_the_final_map(
        self, run: Run, stem: str
    ) -> None:
        alignment, cut_slice = run.alignments[stem], run.slices[stem]
        written = cv2.imread(str(run.output_dir / f"Atlas_{stem}.png"), cv2.IMREAD_UNCHANGED)
        # The slice the labels were looked up in: the one the step cut, less the atlas cut.
        reference = np.where(_cut_of(alignment), 0, cut_slice.reference).astype(np.uint8)
        np.testing.assert_array_equal(alignment.registration.atlas, reference)

        np.testing.assert_array_equal(written, sample_image(reference, alignment.positions))

        # The slice laid on the image without the map, and through a map a few pixels off,
        # are other images.
        tissue = alignment.masks.tissue
        unwarped = cv2.resize(reference, written.shape[::-1], interpolation=cv2.INTER_LINEAR)
        shifted = sample_image(reference, alignment.positions + np.float32(4.0))
        assert (written[tissue] != unwarped[tissue]).mean() > 0.9
        assert (written[tissue] != shifted[tissue]).mean() > 0.9

    @pytest.mark.parametrize("stem", STEMS)
    def test_labels_were_looked_up_through_the_same_map_as_the_atlas_image(
        self, run: Run, groups: StructureGroups, stem: str
    ) -> None:
        alignment = run.alignments[stem]
        assert alignment.report.refined is True

        looked_up = sample_labels(alignment.registration.atlas_labels, alignment.positions)
        labels = clear_gaps(
            smooth_labels(looked_up, SETTINGS.label_vote_sigma),
            alignment.masks.gaps,
            groups.ventricles,
        )

        np.testing.assert_array_equal(run.labels(stem), labels)
        np.testing.assert_array_equal(
            alignment.registration.atlas_labels > 0,
            (run.slices[stem].labels > 0) & ~_cut_of(alignment),
        )

    @pytest.mark.parametrize("stem", STEMS)
    def test_report_names_what_the_section_was_aligned_with(
        self, run: Run, manifest: fixtures.RegistrationManifest, stem: str
    ) -> None:
        report = run.report(stem)
        stated = run.sections[stem].manifest_row["slice"]

        assert report["method"] == {"name": "dense", "fallback_reason": None}
        assert report["slice"] == {
            "ap_position": float(stated["ap"]),
            "x_angle": stated["x_angle"],
            "y_angle": stated["y_angle"],
            "z_angle": 0.0,
            "tilt_model": "linear",
            "hemisphere": "L",
            "region": "A",
            "positions_atlas": dataclasses.asdict(ADULT_POSITION_ATLAS),
            "converted_from": None,
        }
        assert report["atlas"] == {
            "name": "allen_ccfv3_2022_10um",
            "version": None,
            "reference": "averaged_nissl",
            "age_range": "adult",
            "files": [
                {"name": file.name, "file_name": file.file_name, "sha256": file.sha256}
                for file in (ANNOTATION_2022, AVERAGED_NISSL)
            ],
            "missing_structure_groups": [],
        }
        assert report["weights"] == [
            {"name": weight.name, "file_name": weight.file_name, "sha256": weight.sha256}
            for weight in REGISTRATION_WEIGHTS
        ]
        assert report["seconds"] > 1
        assert report["torch_threads"] == BelljarConfig().align.torch_threads
