"""The label file of a section: what it holds, what it says of itself and what it refuses."""

from __future__ import annotations

import dataclasses
import io
import json
import tracemalloc
import zlib
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest
import tifffile

from belljar.io import label_files
from belljar.io.label_files import (
    LABEL_SCHEMA,
    LABEL_SCHEMA_WITH_SIDES,
    LEFT_SIDE,
    RIGHT_SIDE,
    UNKNOWN_SIDE,
    LabelDescription,
    encode_label_file,
    read_label_description,
    read_labels,
    read_sides,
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


def _refuse_to_decode(*args: object, **kwargs: object) -> np.ndarray:
    raise AssertionError("the image was decoded")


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

        with pytest.raises(ValueError, match="Annotation_s1.tif could not be decoded as a label"):
            read_labels(tmp_path / "Annotation_s1.tif")
        with pytest.raises(ValueError, match="Annotation_s1.tif could not be read as a TIFF"):
            read_label_description(tmp_path / "Annotation_s1.tif")

    def test_file_that_is_not_there_is_an_error_of_the_file_system(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError):
            read_labels(tmp_path / "Annotation_s1.tif")

    @pytest.mark.parametrize("order", ["<", ">"])
    def test_ids_are_read_in_either_byte_order(self, tmp_path: Path, order: str) -> None:
        ids = np.array([REAL_IDS], dtype=np.uint32)
        tifffile.imwrite(tmp_path / "Annotation_s1.tif", ids, byteorder=order)

        read = read_labels(tmp_path / "Annotation_s1.tif")

        assert read.dtype == np.dtype("=u4")
        assert read.tolist() == [REAL_IDS]

    @pytest.mark.parametrize(
        "image",
        [
            np.zeros((4, 5), np.int32),
            np.zeros((4, 5), np.uint64),
            np.zeros((4, 5), np.float32),
            np.zeros((4, 5, 3), np.uint32),
            np.zeros((3, 4, 5), np.uint32),
        ],
        ids=["int32", "uint64", "float32", "three samples", "three images"],
    )
    def test_tiff_that_is_not_one_image_of_uint32_is_refused_by_its_tags(
        self, tmp_path: Path, image: np.ndarray, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        tifffile.imwrite(tmp_path / "Annotation_s1.tif", image)
        monkeypatch.setattr(tifffile.TiffPage, "asarray", _refuse_to_decode)

        with pytest.raises(ValueError, match="Annotation_s1.tif is not a label file"):
            read_labels(tmp_path / "Annotation_s1.tif")

    def test_label_file_with_an_image_added_to_it_is_refused(self, tmp_path: Path) -> None:
        path = _written(tmp_path, _labels(8, 8))
        tifffile.imwrite(path, np.zeros((8, 8), np.uint32), append=True)

        with pytest.raises(ValueError, match="its image 2 is of uint32"):
            read_labels(path)

    def test_label_file_with_two_images_added_to_it_is_refused(self, tmp_path: Path) -> None:
        path = _written(tmp_path, _labels(8, 8))
        for _ in range(2):
            tifffile.imwrite(path, np.zeros((8, 8), np.uint8), append=True)

        with pytest.raises(ValueError, match="it holds 3 images"):
            read_labels(path)

    def test_image_of_more_pixels_than_a_label_file_may_hold_is_refused_undecoded(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        path = _written(tmp_path, _labels(40, 50))
        monkeypatch.setattr(label_files, "_MAX_PIXELS", 40 * 50 - 1)
        monkeypatch.setattr(tifffile.TiffPage, "asarray", _refuse_to_decode)

        with pytest.raises(ValueError, match="states an image of 50 by 40 pixels"):
            read_labels(path)

    @pytest.mark.parametrize(
        "written",
        [
            {"compression": "lzw"},
            {"compression": "zstd"},
            {"compression": "packbits"},
            {"compression": "zlib", "predictor": True},
        ],
        ids=["lzw", "zstd", "packbits", "predictor"],
    )
    def test_image_stored_another_way_than_a_label_file_is_refused_by_its_tags(
        self, tmp_path: Path, written: dict[str, Any]
    ) -> None:
        tifffile.imwrite(tmp_path / "Annotation_s1.tif", _labels(64, 64), **written)

        with pytest.raises(ValueError, match="Annotation_s1.tif is not a label file"):
            read_labels(tmp_path / "Annotation_s1.tif")

    def test_jpeg_image_is_refused(self, tmp_path: Path) -> None:
        grey = np.zeros((64, 64), np.uint8)
        tifffile.imwrite(tmp_path / "Annotation_s1.tif", grey, compression="jpeg")

        with pytest.raises(ValueError, match="Annotation_s1.tif is not a label file"):
            read_labels(tmp_path / "Annotation_s1.tif")

    @pytest.mark.parametrize("compression", [None, "zlib"])
    def test_tile_of_more_pixels_than_a_tile_may_hold_is_refused_by_its_tags(
        self, tmp_path: Path, compression: str | None
    ) -> None:
        tifffile.imwrite(
            tmp_path / "Annotation_s1.tif",
            np.zeros((16, 16), np.uint32),
            tile=(2064, 2064),
            compression=compression,
        )

        with pytest.raises(ValueError, match="in tiles or strips of 2064 by 2064 pixels"):
            read_labels(tmp_path / "Annotation_s1.tif")

    def test_compressed_strip_of_more_pixels_than_one_may_hold_is_refused(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(label_files, "_MAX_SEGMENT_PIXELS", 64 * 16 - 1)
        tifffile.imwrite(
            tmp_path / "Annotation_s1.tif", _labels(64, 64), compression="zlib", rowsperstrip=16
        )

        with pytest.raises(ValueError, match="in tiles or strips of 64 by 16 pixels"):
            read_labels(tmp_path / "Annotation_s1.tif")

    @pytest.mark.parametrize("order", ["<", ">"])
    @pytest.mark.parametrize(
        "written",
        [
            {},
            {"rowsperstrip": 7},
            {"tile": (16, 32)},
            {"compression": "zlib"},
            {"compression": "zlib", "rowsperstrip": 7},
            {"compression": "zlib", "tile": (32, 16)},
            {"compression": "adobe_deflate", "tile": (16, 16)},
        ],
        ids=["one strip", "strips", "tiles", "deflate", "deflate strips", "deflate tiles", "adobe"],
    )
    def test_every_layout_a_label_file_may_have_is_read_as_tifffile_reads_it(
        self, tmp_path: Path, order: str, written: dict[str, Any]
    ) -> None:
        labels = _labels(45, 70)
        tifffile.imwrite(tmp_path / "Annotation_s1.tif", labels, byteorder=order, **written)

        read = read_labels(tmp_path / "Annotation_s1.tif")

        assert read.dtype == np.dtype("=u4") and read.flags.writeable
        np.testing.assert_array_equal(read, labels)
        np.testing.assert_array_equal(read, tifffile.imread(tmp_path / "Annotation_s1.tif"))

    def test_image_larger_than_a_strip_may_be_is_read_when_it_is_not_compressed(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(label_files, "_MAX_SEGMENT_PIXELS", 16)
        labels = _labels(45, 70)
        tifffile.imwrite(tmp_path / "Annotation_s1.tif", labels)

        np.testing.assert_array_equal(read_labels(tmp_path / "Annotation_s1.tif"), labels)

    def test_tile_that_decompresses_to_more_than_its_size_is_refused_at_that_size(
        self, tmp_path: Path
    ) -> None:
        path = _written(tmp_path, np.zeros((512, 512), np.uint32))
        with tifffile.TiffFile(path) as file:
            page = file.pages.first
            offset, length = page.dataoffsets[0], page.databytecounts[0]
            count = page.tags["TileByteCounts"]
        bomb = zlib.compress(b"\0" * (1 << 30), 9)
        whole = bytearray(path.read_bytes())
        end = len(whole)
        whole += bomb
        whole[count.valueoffset : count.valueoffset + 4] = len(bomb).to_bytes(4, "little")
        offsets = tifffile.TiffFile(path).pages.first.tags["TileOffsets"]
        whole[offsets.valueoffset : offsets.valueoffset + 4] = end.to_bytes(4, "little")
        path.write_bytes(whole)
        assert (offset, length) != (end, len(bomb))
        tracemalloc.start()

        with pytest.raises(ValueError, match="not of the 1048576 bytes its size calls for"):
            read_labels(path)

        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        assert peak < 16 << 20

    def test_file_cut_short_is_refused_by_name(self, tmp_path: Path) -> None:
        path = _written(tmp_path, _labels())
        whole = path.read_bytes()

        for kept in (len(whole) // 2, 64, 9):
            path.write_bytes(whole[:kept])
            with pytest.raises(ValueError, match="Annotation_s1.tif"):
                read_labels(path)

    def test_tile_that_does_not_decompress_is_refused_by_name(self, tmp_path: Path) -> None:
        path = _written(tmp_path, _labels())
        with tifffile.TiffFile(path) as file:
            offset = file.pages.first.dataoffsets[0]
        spoiled = bytearray(path.read_bytes())
        spoiled[offset : offset + 64] = b"\xff" * 64
        path.write_bytes(spoiled)

        with pytest.raises(ValueError, match="Annotation_s1.tif could not be decoded"):
            read_labels(path)


class TestDescription:
    def test_file_names_its_atlas_its_source_image_and_its_hemisphere(self, tmp_path: Path) -> None:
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

        with pytest.raises(ValueError, match="the description of cut.tif is not what a label"):
            read_label_description(tmp_path / "cut.tif")

    @pytest.mark.parametrize(
        ("at", "value"),
        [
            (("source", "width"), True),
            (("source", "width"), "1300"),
            (("source", "width"), 1300.0),
            (("source", "width"), 0),
            (("source", "height"), -700),
            (("source", "height"), None),
            (("source",), [1300, 700]),
            (("pixel_size_um",), "0.65"),
            (("pixel_size_um",), True),
            (("pixel_size_um",), 0),
            (("pixel_size_um",), -0.65),
            (("pixel_size_um",), float("nan")),
            (("pixel_size_um",), float("inf")),
            (("atlas", "name"), 5),
            (("atlas", "name"), ""),
            (("atlas", "version"), 3),
            (("atlas",), "allen_ccfv3_2022_10um"),
            (("hemisphere",), None),
            (("hemisphere",), ""),
            (("hemisphere",), "X"),
            (("pixel_size_um",), 10**400),
            (("source", "width"), 10**400),
        ],
    )
    def test_value_that_is_not_of_the_type_its_key_states_is_refused(
        self, tmp_path: Path, at: tuple[str, ...], value: Any
    ) -> None:
        stated = json.loads(DESCRIBED.to_json())
        inner = stated
        for key in at[:-1]:
            inner = inner[key]
        inner[at[-1]] = value
        tifffile.imwrite(
            tmp_path / "odd.tif",
            np.zeros((4, 5), np.uint32),
            description=json.dumps(stated),
            metadata=None,
        )

        with pytest.raises(ValueError, match="the description of odd.tif is not what a label"):
            read_label_description(tmp_path / "odd.tif")

    @pytest.mark.parametrize("schema", [3, 0, "1", True, 1.0, None])
    def test_description_of_another_schema_is_refused_by_its_number(
        self, tmp_path: Path, schema: Any
    ) -> None:
        stated = {**json.loads(DESCRIBED.to_json()), "schema": schema}
        tifffile.imwrite(
            tmp_path / "odd.tif",
            np.zeros((4, 5), np.uint32),
            description=json.dumps(stated),
            metadata=None,
        )

        with pytest.raises(ValueError, match="this version reads the schemas 1, 2"):
            read_label_description(tmp_path / "odd.tif")

    @pytest.mark.parametrize(
        "change",
        [
            {"pixel_size_um": 0.0},
            {"pixel_size_um": -0.65},
            {"pixel_size_um": float("nan")},
            {"pixel_size_um": float("inf")},
            {"pixel_size_um": "0.65"},
            {"pixel_size_um": True},
            {"pixel_size_um": 10**400},
            {"pixel_size_um": 1_000_001},
            {"source_width": 10**400},
            {"hemisphere": "X"},
            {"hemisphere": "left"},
            {"hemisphere": ["W"]},
            {"source_width": 0},
            {"source_height": 700.0},
            {"source_width": True},
            {"atlas_name": ""},
            {"atlas_version": 3},
            {"hemisphere": ""},
            {"schema": 0},
        ],
        ids=str,
    )
    def test_description_that_is_not_one_cannot_be_made_so_cannot_be_written(
        self, change: dict[str, Any]
    ) -> None:
        with pytest.raises(ValueError, match=next(iter(change))):
            dataclasses.replace(DESCRIBED, **change)


class TestSides:
    """The second image of a label file: the side of the atlas each pixel maps to."""

    @staticmethod
    def _sides(height: int = 700, width: int = 1300) -> np.ndarray:
        sides = np.full((height, width), LEFT_SIDE, np.uint8)
        sides[:, width // 2 :] = RIGHT_SIDE
        sides[:5] = UNKNOWN_SIDE
        return sides

    def test_sides_and_labels_are_read_back_as_they_were_written(self, tmp_path: Path) -> None:
        path = tmp_path / "Annotation_s1.tif"
        path.write_bytes(encode_label_file(_labels(), DESCRIBED, self._sides()))

        np.testing.assert_array_equal(read_labels(path), _labels())
        sides = read_sides(path)
        assert sides is not None and sides.dtype == np.uint8
        np.testing.assert_array_equal(sides, self._sides())

    def test_file_is_of_the_schema_of_what_it_holds(self, tmp_path: Path) -> None:
        with_sides, alone = tmp_path / "sides.tif", tmp_path / "alone.tif"
        stated = dataclasses.replace(DESCRIBED, schema=LABEL_SCHEMA_WITH_SIDES)
        with_sides.write_bytes(encode_label_file(_labels(), DESCRIBED, self._sides()))
        alone.write_bytes(encode_label_file(_labels(), stated))

        assert read_label_description(with_sides) == stated
        assert read_label_description(alone) == DESCRIBED
        assert (LABEL_SCHEMA, LABEL_SCHEMA_WITH_SIDES) == (1, 2)

    def test_file_of_the_structure_ids_alone_states_no_sides(self, tmp_path: Path) -> None:
        assert read_sides(_written(tmp_path, _labels(8, 8))) is None

    def test_sides_are_stored_as_the_labels_are_and_read_by_any_reader(
        self, tmp_path: Path
    ) -> None:
        path = tmp_path / "Annotation_s1.tif"
        path.write_bytes(encode_label_file(_labels(), DESCRIBED, self._sides()))

        with tifffile.TiffFile(path) as file:
            first, second = file.pages
            assert second.dtype == np.uint8 and second.shape == first.shape
            assert second.is_tiled and second.compression == first.compression
            np.testing.assert_array_equal(second.asarray(), self._sides())

    @pytest.mark.parametrize(
        "sides",
        [
            np.zeros((700, 1299), np.uint8),
            np.zeros((700, 1300), np.uint16),
            np.full((700, 1300), 3, np.uint8),
        ],
        ids=["another shape", "another type", "no side"],
    )
    def test_sides_that_are_not_the_sides_of_the_labels_are_not_written(
        self, sides: np.ndarray
    ) -> None:
        with pytest.raises(ValueError, match="the sides of labels with shape"):
            encode_label_file(_labels(), DESCRIBED, sides)

    def test_second_image_of_another_shape_is_refused(self, tmp_path: Path) -> None:
        path = _written(tmp_path, _labels(8, 8))
        tifffile.imwrite(path, np.zeros((8, 9), np.uint8), append=True)

        with pytest.raises(ValueError, match="its second image has shape"):
            read_sides(path)

    def test_second_image_that_holds_no_side_is_refused(self, tmp_path: Path) -> None:
        path = _written(tmp_path, _labels(8, 8))
        tifffile.imwrite(path, np.full((8, 8), 7, np.uint8), append=True)

        with pytest.raises(ValueError, match="its second image holds 7, which is no side"):
            read_sides(path)
        np.testing.assert_array_equal(read_labels(path), _labels(8, 8))
