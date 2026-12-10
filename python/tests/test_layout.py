"""Align writes the flat per-section files that count pairs by stem.

The step runs here without the weights of the dense registration, so every
section goes through the classical one.
"""

import pickle
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import pytest

from belljar.atlas.intensity import rescale_slice
from belljar.atlas.section_slice import slice_for_alignment
from belljar.config import AlignConfig, BelljarConfig
from belljar.io.label_files import read_labels
from belljar.pipeline.align import AlignStep
from belljar.pipeline.count import CountStep
from belljar.pipeline.params import AlignParams, CountParams
from belljar.pipeline.progress import NoProgress
from belljar.registration.classical import register_to_atlas
from belljar.types import DetectionResult, SliceAlignment

STEMS = ["sec_a", "sec_b"]


# The atlas of the ``structured_provider`` fixture.
POSITIONS_ATLAS = {"name": "test_atlas", "planes": 100, "first_plane": 0, "last_plane": 99}


@pytest.fixture
def fast_config(tmp_path: Path) -> BelljarConfig:
    config = BelljarConfig(home_dir=tmp_path / "home", align=AlignConfig(fetch_weights=False))
    config.registration.processing_resolution = 128
    config.registration.rigid_iterations = 5
    config.registration.affine_iterations = 5
    config.registration.bspline_iterations = 5
    config.registration.bspline_grid_size = 3
    return config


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
            boxes=[[10.0, 10.0, 20.0, 20.0], [120.0, 120.0, 130.0, 130.0]],
            scores=[0.9, 0.9],
            image_width=256,
            image_height=256,
        )
        with open(pred_dir / f"{stem}.pkl", "wb") as f:
            pickle.dump([result], f)
    return pred_dir


def _count(config, provider, predictions_dir: Path, annotations_dir: Path, out: Path):
    step = CountStep(config, atlas_provider=provider)
    params = CountParams(
        predictions_dir=predictions_dir,
        annotations_dir=annotations_dir,
        output_dir=out,
        pixel_size_um=0.65,
    )
    return step.run(NoProgress(), params)


class TestAlignThenCount:
    def test_align_writes_flat_files_count_can_pair(
        self, tmp_path, sections, detections, fast_config, structured_provider
    ) -> None:
        aligned = tmp_path / "aligned"
        step = AlignStep(fast_config, atlas_provider=structured_provider)
        alignments = [
            {"section_name": stem, "ap_position": 50.0, "x_angle": 0.0, "y_angle": 0.0}
            for stem in STEMS
        ]
        params = AlignParams.model_validate(
            {
                "input_dir": sections,
                "output_dir": aligned,
                "positions_atlas": POSITIONS_ATLAS,
                "alignments": alignments,
            }
        )
        result = step.run(NoProgress(), params)
        assert result.success, result.errors

        names = sorted(p.name for p in aligned.iterdir())
        assert names == sorted(
            f"{prefix}_{stem}.{ext}"
            for stem in STEMS
            for prefix, ext in [
                ("Annotation", "tif"),
                ("Atlas", "png"),
                ("Label", "png"),
                ("Composite", "png"),
                ("Report", "json"),
            ]
        )
        labels = read_labels(aligned / "Annotation_sec_a.tif")
        assert labels.dtype == np.uint32
        assert labels.shape == (256, 256)
        assert set(np.unique(labels)) <= {0, 1, 2, 3}
        assert cv2.imread(str(aligned / "Composite_sec_a.png")).shape == (256, 256, 3)

        count = _count(fast_config, structured_provider, detections, aligned, tmp_path / "out")
        assert count.success, count.errors
        assert count.metrics["sections_counted"] == len(STEMS)
        assert count.metrics["total_detections_assigned"] == 2 * len(STEMS)

    def test_label_image_shows_each_structure_in_the_colour_the_atlas_gives_it(
        self, tmp_path, sections, fast_config, structured_provider
    ) -> None:
        aligned = tmp_path / "aligned"
        params = AlignParams.model_validate(
            {
                "input_dir": sections,
                "output_dir": aligned,
                "positions_atlas": POSITIONS_ATLAS,
                "alignments": [
                    {"section_name": STEMS[0], "ap_position": 50.0, "x_angle": 0.0, "y_angle": 0.0}
                ],
            }
        )

        result = AlignStep(fast_config, atlas_provider=structured_provider).run(
            NoProgress(), params
        )

        assert result.success, result.errors
        labels = read_labels(aligned / f"Annotation_{STEMS[0]}.tif")
        red_green_blue = cv2.imread(str(aligned / f"Label_{STEMS[0]}.png"))[..., ::-1]
        composite = cv2.imread(str(aligned / f"Composite_{STEMS[0]}.png"))[..., ::-1]
        for structure_id, colour in ((1, (255, 0, 0)), (2, (0, 255, 0)), (3, (0, 0, 255))):
            # Away from its boundary, where the colours of two structures blend.
            inside = cv2.erode((labels == structure_id).astype(np.uint8), np.ones((15, 15)))
            assert inside.any()
            assert (red_green_blue[inside > 0] == colour).all()
            assert (composite[inside > 0].argmax(axis=1) == np.argmax(colour)).all()

    def test_align_registers_against_the_atlas_slice_stretched_by_its_own_range(
        self, tmp_path, sections, fast_config, structured_provider
    ) -> None:
        registered_against: list[np.ndarray] = []

        def recording(tissue, atlas_slice, annotation_slice, structure_map, config, sides):
            registered_against.append(atlas_slice)
            return register_to_atlas(
                tissue, atlas_slice, annotation_slice, structure_map, config, sides
            )

        params = AlignParams.model_validate(
            {
                "input_dir": sections,
                "output_dir": tmp_path / "aligned",
                "positions_atlas": POSITIONS_ATLAS,
                "alignments": [
                    {"section_name": STEMS[0], "ap_position": 50.0, "x_angle": 0.0, "y_angle": 0.0}
                ],
            }
        )
        with patch(
            "belljar.pipeline.section_alignment.register_to_atlas", side_effect=recording
        ):
            result = AlignStep(fast_config, atlas_provider=structured_provider).run(
                NoProgress(), params
            )

        assert result.success, result.errors
        (atlas_slice,) = registered_against
        plane = structured_provider.reference[50]
        assert atlas_slice.dtype == np.uint8
        np.testing.assert_array_equal(atlas_slice, rescale_slice(plane))
        assert not np.array_equal(atlas_slice, plane)

    @pytest.mark.parametrize(
        ("stated", "shape", "ids"),
        [
            ({"hemisphere": "L"}, (64, 32), {1, 2, 3}),
            ({"region": "C"}, (64, 64), {0, 3}),
            ({"tilt_model": "linear"}, (64, 64), {1, 2, 3}),
        ],
        ids=["left hemisphere", "cerebrum only", "linear tilt model"],
    )
    def test_align_registers_against_the_slice_the_alignment_states(
        self, tmp_path, sections, fast_config, structured_provider, stated, shape, ids
    ) -> None:
        registered_against: list[tuple[np.ndarray, np.ndarray]] = []

        def recording(tissue, atlas_slice, annotation_slice, structure_map, config, sides):
            registered_against.append((atlas_slice, annotation_slice))
            return register_to_atlas(
                tissue, atlas_slice, annotation_slice, structure_map, config, sides
            )

        # The disc stands in for the cerebrum.
        fast_config.atlas.cerebrum_parent_ids = ["3"]
        row = {
            "section_name": STEMS[0],
            "ap_position": 50.0,
            "x_angle": 4.0,
            "y_angle": 2.0,
            **stated,
        }
        params = AlignParams.model_validate(
            {
                "input_dir": sections,
                "output_dir": tmp_path / "aligned",
                "positions_atlas": POSITIONS_ATLAS,
                "alignments": [row],
            }
        )
        with patch(
            "belljar.pipeline.section_alignment.register_to_atlas", side_effect=recording
        ):
            result = AlignStep(fast_config, atlas_provider=structured_provider).run(
                NoProgress(), params
            )

        assert result.success, result.warnings
        ((reference, labels),) = registered_against
        expected = slice_for_alignment(structured_provider, SliceAlignment(**row), ["3"])
        np.testing.assert_array_equal(reference, expected.reference)
        np.testing.assert_array_equal(labels, expected.labels)
        assert labels.shape == shape
        assert set(np.unique(labels)) == ids

    def test_legacy_pickle_annotations_still_count(
        self, tmp_path, detections, fast_config, structured_provider
    ) -> None:
        aligned = tmp_path / "legacy"
        aligned.mkdir()
        annotation = np.zeros((256, 256), dtype=np.uint32)
        annotation[:128] = 1
        annotation[128:] = 2
        for stem in STEMS:
            with open(aligned / f"Annotation_{stem}.pkl", "wb") as f:
                pickle.dump(annotation, f)

        count = _count(fast_config, structured_provider, detections, aligned, tmp_path / "out")
        assert count.success, count.errors
        assert count.metrics["total_detections_assigned"] == 2 * len(STEMS)
