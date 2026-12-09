"""The label file of a section: what it holds, what it says of itself and what it refuses."""

from __future__ import annotations

import io
import json
from typing import TYPE_CHECKING

import numpy as np
import pytest
import tifffile

from belljar.io.label_files import (
    LABEL_SCHEMA,
    LabelDescription,
    encode_label_file,
    read_label_description,
    read_labels,
)

if TYPE_CHECKING:
    from pathlib import Path

# Structure ids of the 2022 Allen annotation; the last three do not fit a signed 32-bit integer.
REAL_IDS = [0, 1, 997, 312782546, 2147483647, 2147483648, 3000000000, 4294967295, 614454277]

DESCRIBED = LabelDescription(
    atlas_name="allen_ccfv3_2022_10um",
    atlas_version=None,
    source_width=1300,
    source_height=700,
    hemisphere="W",
    pixel_size_um=0.65,
)


def _labels(height: int = 700, width: int = 1300) -> np.ndarray:
    ids = np.array(REAL_IDS, dtype=np.uint32)
    return ids[np.random.default_rng(4).integers(0, len(ids), size=(height, width))]


def _written(tmp_path: Path, labels: np.ndarray, described: LabelDescription = DESCRIBED) -> Path:
    path = tmp_path / "Annotation_s1.tif"
    path.write_bytes(encode_label_file(labels, described))
    return path


class TestLabels:
    def test_ids_above_two_to_the_31_come_back_as_they_went_in(self, tmp_path: Path) -> None:
        labels = _labels()
        assert int(labels.max()) == 4294967295 and (labels > 2**31).any()

        read = read_labels(_written(tmp_path, labels))

        assert read.dtype == np.uint32
        np.testing.assert_array_equal(read, labels)

    def test_file_holds_the_array_an_npy_file_of_the_labels_holds(self, tmp_path: Path) -> None:
        labels = _labels()
        np.save(tmp_path / "Annotation_s1.npy", labels)

        read = read_labels(_written(tmp_path, labels))

        earlier = np.load(tmp_path / "Annotation_s1.npy")
        assert read.dtype == earlier.dtype and read.shape == earlier.shape
        assert read.tobytes() == earlier.tobytes()

    def test_image_is_tiled_and_compressed_without_loss(self, tmp_path: Path) -> None:
        labels = _labels()
        path = _written(tmp_path, labels)

        with tifffile.TiffFile(path) as file:
            page = file.pages.first
            assert len(file.pages) == 1
            assert page.is_tiled and (page.tilewidth, page.tilelength) == (512, 512)
            assert page.compression == tifffile.COMPRESSION.ADOBE_DEFLATE
            assert (page.dtype, page.shape) == (np.uint32, labels.shape)
        assert path.stat().st_size < labels.nbytes

    def test_one_tile_is_read_without_the_others(self, tmp_path: Path) -> None:
        labels = _labels()
        data = encode_label_file(labels, DESCRIBED)

        with tifffile.TiffFile(io.BytesIO(data)) as file:
            page = file.pages.first
            offset, count = page.dataoffsets[3], page.databytecounts[3]
            tile, _, _ = page.decode(data[offset : offset + count], 3)

        assert tile is not None
        row, column = 1, 0
        expected = labels[row * 512 : (row + 1) * 512, column * 512 : (column + 1) * 512]
        np.testing.assert_array_equal(
            np.squeeze(tile)[: expected.shape[0], : expected.shape[1]], expected
        )

    @pytest.mark.parametrize(
        "labels",
        [
            np.zeros((4, 5), np.int32),
            np.zeros((4, 5), np.uint16),
            np.zeros((4, 5), np.float32),
            np.zeros((2, 4, 5), np.uint32),
        ],
        ids=["int32", "uint16", "float32", "three axes"],
    )
    def test_array_that_is_no_uint32_image_is_not_written(self, labels: np.ndarray) -> None:
        with pytest.raises(ValueError, match="2-D array of uint32"):
            encode_label_file(labels, DESCRIBED)

    def test_tiff_of_another_type_is_no_label_file(self, tmp_path: Path) -> None:
        tifffile.imwrite(tmp_path / "Annotation_s1.tif", np.zeros((4, 5), np.uint16))

        with pytest.raises(ValueError, match="Annotation_s1.tif is not a label file"):
            read_labels(tmp_path / "Annotation_s1.tif")

    def test_file_that_is_no_tiff_is_named(self, tmp_path: Path) -> None:
        (tmp_path / "Annotation_s1.tif").write_bytes(b"not a tiff at all")

        with pytest.raises(ValueError, match="Annotation_s1.tif could not be read as a TIFF"):
            read_labels(tmp_path / "Annotation_s1.tif")


class TestDescription:
    def test_file_names_its_atlas_its_source_image_and_its_hemisphere(
        self, tmp_path: Path
    ) -> None:
        described = LabelDescription("demba_allen_seg_dev_mouse_p4_20um", "1.0", 1300, 700, "L")
        path = _written(tmp_path, _labels(), described)

        assert read_label_description(path) == described
        with tifffile.TiffFile(path) as file:
            stated = json.loads(file.pages.first.description)
        assert stated == {
            "format": "belljar-labels",
            "schema": LABEL_SCHEMA,
            "atlas": {"name": "demba_allen_seg_dev_mouse_p4_20um", "version": "1.0"},
            "source": {"width": 1300, "height": 700},
            "hemisphere": "L",
            "pixel_size_um": None,
        }

    def test_pixel_size_is_in_the_resolution_tags_in_pixels_per_centimetre(
        self, tmp_path: Path
    ) -> None:
        path = _written(tmp_path, _labels())

        with tifffile.TiffFile(path) as file:
            page = file.pages.first
            across, down = page.tags["XResolution"].value, page.tags["YResolution"].value
            assert page.tags["ResolutionUnit"].value == tifffile.RESUNIT.CENTIMETER
        assert across[0] / across[1] == pytest.approx(10_000 / 0.65, rel=1e-6)
        assert down == across
        description = read_label_description(path)
        assert description is not None and description.pixel_size_um == 0.65

    def test_file_without_a_pixel_size_states_no_unit_of_resolution(self, tmp_path: Path) -> None:
        described = LabelDescription("allen_ccfv3_2022_10um", None, 1300, 700, "W")
        path = _written(tmp_path, _labels(), described)

        with tifffile.TiffFile(path) as file:
            assert file.pages.first.tags["ResolutionUnit"].value == tifffile.RESUNIT.NONE

    def test_tiff_from_elsewhere_has_no_description(self, tmp_path: Path) -> None:
        tifffile.imwrite(tmp_path / "hand.tif", np.zeros((4, 5), np.uint32), description="mine")

        assert read_label_description(tmp_path / "hand.tif") is None
        np.testing.assert_array_equal(read_labels(tmp_path / "hand.tif"), np.zeros((4, 5)))

    def test_description_that_lacks_a_key_is_refused(self, tmp_path: Path) -> None:
        tifffile.imwrite(
            tmp_path / "cut.tif",
            np.zeros((4, 5), np.uint32),
            description=json.dumps({"format": "belljar-labels", "schema": 1}),
            metadata=None,
        )

        with pytest.raises(ValueError, match="the description of cut.tif lacks"):
            read_label_description(tmp_path / "cut.tif")
