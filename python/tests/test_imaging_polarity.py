"""Polarity of an image: bright tissue on a dark slide, or dark tissue on a bright one."""

from __future__ import annotations

import json
import typing
from typing import TYPE_CHECKING

import cv2
import numpy as np
import pytest
import tifffile

from belljar.imaging.polarity import (
    DecisionSource,
    ImageDecodeError,
    Polarity,
    PolarityDecision,
    decide,
    from_metadata,
    from_pixels,
    load_image,
    to_bright_tissue,
    to_grey_uint8,
)
from tests import registration_fixtures as fixtures

if TYPE_CHECKING:
    from pathlib import Path

    from numpy.typing import NDArray

SLIDE_SHAPE = (300, 400)
BRAIN_SECTIONS = ("R309_R309_s004", "R309_R309_s012", "R219_R219_s010", "R236_R236_s020")


def _section_on_slide(slide: int, tissue: int) -> NDArray[np.uint8]:
    """A textured elliptical section in the middle of a flat, slightly noisy slide."""
    rng = np.random.default_rng(0)
    height, width = SLIDE_SHAPE
    image = np.full(SLIDE_SHAPE, float(slide)) + rng.normal(0, 2, SLIDE_SHAPE)
    section = np.zeros(SLIDE_SHAPE, np.uint8)
    cv2.ellipse(section, (width // 2, height // 2), (120, 90), 0, 0, 360, 1, -1)
    inside = section.astype(bool)
    image[inside] = tissue + rng.normal(0, 12, int(inside.sum()))
    return np.clip(image, 0, 255).astype(np.uint8)


@pytest.fixture
def fluorescence_image() -> NDArray[np.uint8]:
    return _section_on_slide(slide=8, tissue=150)


@pytest.fixture
def brightfield_image() -> NDArray[np.uint8]:
    return _section_on_slide(slide=235, tissue=90)


class TestFromPixels:
    def test_dark_border_reads_as_fluorescence(self, fluorescence_image: NDArray[np.uint8]) -> None:
        evidence = from_pixels(fluorescence_image)

        assert evidence.polarity is Polarity.FLUORESCENCE
        assert evidence.confidence > 0.9
        assert "0% of the image border" in evidence.reason

    def test_bright_border_reads_as_brightfield(self, brightfield_image: NDArray[np.uint8]) -> None:
        evidence = from_pixels(brightfield_image)

        assert evidence.polarity is Polarity.BRIGHTFIELD
        assert evidence.confidence > 0.9
        assert "100% of the image border" in evidence.reason

    def test_negating_an_image_flips_the_reading(
        self, fluorescence_image: NDArray[np.uint8], brightfield_image: NDArray[np.uint8]
    ) -> None:
        assert from_pixels(255 - fluorescence_image).polarity is Polarity.BRIGHTFIELD
        assert from_pixels(255 - brightfield_image).polarity is Polarity.FLUORESCENCE

    def test_sixteen_bit_images_are_read_by_their_own_range(
        self, fluorescence_image: NDArray[np.uint8]
    ) -> None:
        deep = fluorescence_image.astype(np.uint16) * 16

        assert from_pixels(deep).polarity is Polarity.FLUORESCENCE
        assert from_pixels(deep.max() - deep).polarity is Polarity.BRIGHTFIELD

    def test_colour_images_are_read_from_their_grey_level(
        self, brightfield_image: NDArray[np.uint8]
    ) -> None:
        colour = cv2.cvtColor(brightfield_image, cv2.COLOR_GRAY2BGR)
        with_alpha = cv2.cvtColor(brightfield_image, cv2.COLOR_GRAY2BGRA)

        assert from_pixels(colour).polarity is Polarity.BRIGHTFIELD
        assert from_pixels(with_alpha).polarity is Polarity.BRIGHTFIELD

    def test_an_image_stack_is_rejected(self) -> None:
        with pytest.raises(ValueError, match="grayscale or colour"):
            from_pixels(np.zeros((4, 30, 40, 3), np.uint8))

    def test_section_filling_the_frame_reads_as_the_opposite_polarity(self) -> None:
        rng = np.random.default_rng(0)
        tissue_to_every_edge = np.clip(150 + rng.normal(0, 12, SLIDE_SHAPE), 0, 255).astype(
            np.uint8
        )
        cv2.ellipse(tissue_to_every_edge, (200, 150), (60, 40), 0, 0, 360, 8, -1)

        evidence = from_pixels(tissue_to_every_edge)

        assert evidence.polarity is Polarity.BRIGHTFIELD
        assert evidence.confidence > 0.9

    @pytest.mark.parametrize(
        ("level", "expected"),
        [(0, Polarity.FLUORESCENCE), (7, Polarity.BRIGHTFIELD), (255, Polarity.BRIGHTFIELD)],
    )
    def test_flat_image_has_no_confidence(self, level: int, expected: Polarity) -> None:
        evidence = from_pixels(np.full(SLIDE_SHAPE, level, np.uint8))

        assert evidence.polarity is expected
        assert evidence.confidence == 0.0
        assert "one flat level" in evidence.reason


class TestToGreyUint8:
    def test_eight_bit_grayscale_keeps_its_values(
        self, fluorescence_image: NDArray[np.uint8]
    ) -> None:
        np.testing.assert_array_equal(to_grey_uint8(fluorescence_image), fluorescence_image)

    @pytest.mark.parametrize("dtype", [np.uint16, np.int32, np.float32, np.float64])
    def test_deeper_images_are_spread_over_the_eight_bit_range(
        self, fluorescence_image: NDArray[np.uint8], dtype: type
    ) -> None:
        deep = fluorescence_image.astype(dtype) * 40

        grey = to_grey_uint8(deep)

        assert grey.dtype == np.uint8
        assert grey.shape == SLIDE_SHAPE
        assert grey[:20, :20].mean() < 10
        assert grey[140:160, 190:210].mean() > 150
        assert grey.max() == 255

    @pytest.mark.parametrize("dtype", [np.uint8, np.uint16, np.int16, np.float32, np.float64])
    @pytest.mark.parametrize("channels", [3, 4])
    def test_colour_is_reduced_to_one_channel(
        self, brightfield_image: NDArray[np.uint8], dtype: type, channels: int
    ) -> None:
        colour = np.dstack([brightfield_image.astype(dtype)] * channels)

        grey = to_grey_uint8(colour)

        assert grey.dtype == np.uint8
        assert grey.shape == SLIDE_SHAPE
        assert grey[:20, :20].mean() > grey[140:160, 190:210].mean() + 100

    def test_bilevel_image_becomes_black_and_white(self) -> None:
        ink = np.zeros((40, 50), bool)
        ink[10:30, 10:40] = True

        np.testing.assert_array_equal(to_grey_uint8(ink), ink.astype(np.uint8) * 255)

    def test_values_that_are_not_finite_take_the_ends_of_the_range(self) -> None:
        ramp = np.tile(np.linspace(0.0, 1.0, 200, dtype=np.float32), (50, 1))
        holed = ramp.copy()
        holed[0, 0], holed[0, 1], holed[0, 2] = np.nan, -np.inf, np.inf

        grey = to_grey_uint8(holed)

        assert grey[0, :2].tolist() == [0, 0]
        assert grey[0, 2] >= 254
        np.testing.assert_allclose(grey[1:], to_grey_uint8(ramp)[1:], atol=1)

    def test_planar_colour_is_named_as_such(self, brightfield_image: NDArray[np.uint8]) -> None:
        planar = np.stack([brightfield_image] * 3)

        with pytest.raises(ValueError, match="planar image of shape .* channels first"):
            to_grey_uint8(planar)

    @pytest.mark.parametrize(
        ("image", "message"),
        [
            (np.zeros((30, 40, 2), np.uint8), "grayscale or colour"),
            (np.zeros((4, 30, 40, 3), np.uint8), "grayscale or colour"),
            (np.zeros(40, np.uint8), "grayscale or colour"),
            (np.zeros((30, 40), np.complex64), "dtype complex64"),
            (np.zeros((0, 40), np.uint8), "empty"),
            (np.full((30, 40), np.nan, np.float32), "no finite value"),
        ],
    )
    def test_anything_else_is_rejected(self, image: NDArray, message: str) -> None:
        with pytest.raises(ValueError, match=message):
            to_grey_uint8(image)

    def test_loaded_brightfield_tiff_becomes_bright_tissue_in_eight_bits(
        self, tmp_path: Path, brightfield_image: NDArray[np.uint8]
    ) -> None:
        stored = np.dstack([brightfield_image.astype(np.uint16) * 200] * 3)
        tifffile.imwrite(tmp_path / "section.tif", stored, photometric="rgb")

        loaded = load_image(tmp_path / "section.tif")
        grey = to_grey_uint8(loaded)
        bright = to_bright_tissue(grey, decide(tmp_path / "section.tif", image=loaded).polarity)

        assert bright.dtype == np.uint8
        assert bright.shape == SLIDE_SHAPE
        assert from_pixels(bright).polarity is Polarity.FLUORESCENCE


class TestLoadImage:
    @pytest.mark.parametrize("dtype", [np.uint8, np.uint16])
    def test_min_is_white_tiff_loads_like_its_min_is_black_twin(
        self, tmp_path: Path, fluorescence_image: NDArray[np.uint8], dtype: type
    ) -> None:
        pixels = fluorescence_image.astype(dtype)
        tifffile.imwrite(tmp_path / "black.tif", pixels, photometric="minisblack")
        tifffile.imwrite(
            tmp_path / "white.tif", np.iinfo(dtype).max - pixels, photometric="miniswhite"
        )

        from_black = load_image(tmp_path / "black.tif")
        from_white = load_image(tmp_path / "white.tif")

        assert from_white.dtype == dtype
        np.testing.assert_array_equal(from_black, pixels)
        np.testing.assert_array_equal(from_white, pixels)

    def test_png_keeps_its_stored_values(
        self, tmp_path: Path, fluorescence_image: NDArray[np.uint8]
    ) -> None:
        deep = fluorescence_image.astype(np.uint16) * 200
        cv2.imwrite(str(tmp_path / "deep.png"), deep)

        loaded = load_image(tmp_path / "deep.png")

        assert loaded.dtype == np.uint16
        np.testing.assert_array_equal(loaded, deep)

    def test_bilevel_min_is_white_tiff_is_flipped(self, tmp_path: Path) -> None:
        ink = np.zeros((40, 50), bool)
        ink[10:20, 10:30] = True
        tifffile.imwrite(tmp_path / "bilevel.tif", ink, photometric="miniswhite")

        loaded = load_image(tmp_path / "bilevel.tif")

        assert loaded.dtype == np.bool_
        np.testing.assert_array_equal(loaded, ~ink)

    def test_signed_min_is_white_tiff_is_refused(self, tmp_path: Path) -> None:
        tifffile.imwrite(
            tmp_path / "signed.tif", np.zeros((40, 50), np.int16), photometric="miniswhite"
        )

        with pytest.raises(ImageDecodeError, match="int16"):
            load_image(tmp_path / "signed.tif")

    @pytest.mark.parametrize("name", ["nothing.png", "nothing.tif"])
    def test_missing_file_raises(self, tmp_path: Path, name: str) -> None:
        with pytest.raises(FileNotFoundError, match=name):
            load_image(tmp_path / name)

    @pytest.mark.parametrize("name", ["scrambled.png", "scrambled.tif", "cut_short.tif"])
    def test_file_that_cannot_be_decoded_says_so(
        self, tmp_path: Path, fluorescence_image: NDArray[np.uint8], name: str
    ) -> None:
        _write_damaged_files(tmp_path, fluorescence_image)

        with pytest.raises(ImageDecodeError, match=f"could not be decoded: .*{name}") as raised:
            load_image(tmp_path / name)
        assert not isinstance(raised.value, FileNotFoundError)


def _write_damaged_files(folder: Path, pixels: NDArray[np.uint8]) -> None:
    """Files that are not what their name says, and TIFFs cut off in the pixels and in the tags."""
    (folder / "scrambled.png").write_bytes(b"not an image at all\n" * 20)
    (folder / "scrambled.tif").write_bytes(b"not an image at all\n" * 20)
    tifffile.imwrite(folder / "whole.tif", pixels, metadata=None)
    stored = (folder / "whole.tif").read_bytes()
    (folder / "cut_short.tif").write_bytes(stored[: len(stored) // 2])
    (folder / "header_only.tif").write_bytes(stored[:6])


def _write_ome(path: Path, pixels: NDArray[np.uint8], **channel: object) -> None:
    tifffile.imwrite(path, pixels, ome=True, metadata={"axes": "YX", "Channel": channel})


class TestFromMetadata:
    def test_formats_without_tags_say_nothing(
        self, tmp_path: Path, fluorescence_image: NDArray[np.uint8]
    ) -> None:
        cv2.imwrite(str(tmp_path / "section.png"), fluorescence_image)

        evidence = from_metadata(tmp_path / "section.png")

        assert evidence.polarity is None
        assert evidence.reason == "format carries no imaging-mode tags"

    def test_plain_tiff_says_nothing(
        self, tmp_path: Path, fluorescence_image: NDArray[np.uint8]
    ) -> None:
        tifffile.imwrite(tmp_path / "plain.tif", fluorescence_image, metadata=None)
        tifffile.imwrite(
            tmp_path / "colour.TIFF",
            cv2.cvtColor(fluorescence_image, cv2.COLOR_GRAY2RGB),
            photometric="rgb",
            metadata=None,
        )

        plain = from_metadata(tmp_path / "plain.tif")
        colour = from_metadata(tmp_path / "colour.TIFF")

        assert plain.polarity is None
        assert plain.reason == "TIFF PhotometricInterpretation=MINISBLACK, mode not stated"
        assert colour.polarity is None
        assert colour.reason == "RGB TIFF, mode not stated"

    @pytest.mark.parametrize(
        ("channel", "expected", "reason"),
        [
            (
                {"ContrastMethod": "Fluorescence"},
                Polarity.FLUORESCENCE,
                "OME ContrastMethod=Fluorescence",
            ),
            (
                {"AcquisitionMode": "LaserScanningConfocalMicroscopy"},
                Polarity.FLUORESCENCE,
                "OME AcquisitionMode=LaserScanningConfocalMicroscopy",
            ),
            (
                {"ContrastMethod": "Brightfield"},
                Polarity.BRIGHTFIELD,
                "OME ContrastMethod=Brightfield",
            ),
            (
                {"IlluminationType": "Transmitted"},
                Polarity.BRIGHTFIELD,
                "OME IlluminationType=Transmitted",
            ),
            (
                {"EmissionWavelength": 461},
                Polarity.FLUORESCENCE,
                "OME channel has a fluorophore or wavelength",
            ),
            (
                {"Name": "tdTomato"},
                Polarity.FLUORESCENCE,
                "metadata text names a fluorophore (tdTomato)",
            ),
            (
                {"Name": "Nissl"},
                Polarity.BRIGHTFIELD,
                "metadata text names a brightfield stain (Nissl)",
            ),
            (
                {"Name": "488"},
                Polarity.FLUORESCENCE,
                "metadata text names a laser line (488)",
            ),
            (
                {"Name": "DAPI_1"},
                Polarity.FLUORESCENCE,
                "metadata text names a fluorophore (DAPI)",
            ),
        ],
    )
    def test_ome_channel_attributes(
        self,
        tmp_path: Path,
        fluorescence_image: NDArray[np.uint8],
        channel: dict[str, object],
        expected: Polarity,
        reason: str,
    ) -> None:
        _write_ome(tmp_path / "section.ome.tif", fluorescence_image, **channel)

        evidence = from_metadata(tmp_path / "section.ome.tif")

        assert evidence.polarity is expected
        assert evidence.reason == reason

    def test_stain_named_in_the_description(
        self, tmp_path: Path, fluorescence_image: NDArray[np.uint8]
    ) -> None:
        tifffile.imwrite(
            tmp_path / "described.tif",
            fluorescence_image,
            description="Cresyl violet, 40 um",
            metadata=None,
        )
        tifffile.imwrite(
            tmp_path / "imagej.tif",
            fluorescence_image,
            imagej=True,
            metadata={"Info": "channel: Alexa 594"},
        )

        assert from_metadata(tmp_path / "described.tif").polarity is Polarity.BRIGHTFIELD
        assert from_metadata(tmp_path / "imagej.tif").polarity is Polarity.FLUORESCENCE

    def test_image_size_is_not_taken_for_a_wavelength(self, tmp_path: Path) -> None:
        _write_ome(tmp_path / "wide.ome.tif", np.zeros((488, 640), np.uint8), Name="channel 0")

        evidence = from_metadata(tmp_path / "wide.ome.tif")

        assert evidence.polarity is None

    @pytest.mark.parametrize(
        ("name", "reason"),
        [
            ("scrambled.tif", "metadata unreadable: TiffFileError"),
            ("header_only.tif", "metadata unreadable: error"),
            ("absent.tif", "metadata unreadable: FileNotFoundError"),
        ],
    )
    def test_unreadable_tags_say_nothing_and_name_the_error(
        self, tmp_path: Path, fluorescence_image: NDArray[np.uint8], name: str, reason: str
    ) -> None:
        _write_damaged_files(tmp_path, fluorescence_image)

        evidence = from_metadata(tmp_path / name)

        assert evidence.polarity is None
        assert evidence.reason == reason

    def test_imagej_header_fields_are_not_searched(self, tmp_path: Path) -> None:
        pixels = np.zeros((20, 30), np.uint8)
        tifffile.imwrite(
            tmp_path / "ranges.tif", pixels, imagej=True, metadata={"max": 640.0, "spacing": 0.488}
        )
        tifffile.imwrite(
            tmp_path / "frames.tif",
            pixels,
            description="ImageJ=1.53t\nimages=488\nslices=488\nunit=nm\nmax=561.0\n",
            metadata=None,
        )

        for name in ("ranges.tif", "frames.tif"):
            with tifffile.TiffFile(tmp_path / name) as tiff:
                assert tiff.is_imagej, name
            assert from_metadata(tmp_path / name).polarity is None, name

    @pytest.mark.parametrize(
        "text",
        [
            "pixel size 0.488 um, 640 x 488 px",
            "exposure 488 ms, gain 640",
            "1488 nm fibre laser",
            "imaged by Alexander",
            "Dabney lab, slide 12",
            "animal Lucy3, section 4",
            "DABCO mounting medium",
        ],
    )
    def test_text_that_only_resembles_a_stain_or_a_laser_line_says_nothing(
        self, tmp_path: Path, text: str
    ) -> None:
        pixels = np.zeros((20, 30), np.uint8)
        tifffile.imwrite(tmp_path / "described.tif", pixels, description=text, metadata=None)
        tifffile.imwrite(tmp_path / "imagej.tif", pixels, imagej=True, metadata={"Info": text})

        assert from_metadata(tmp_path / "described.tif").polarity is None
        assert from_metadata(tmp_path / "imagej.tif").polarity is None

    @pytest.mark.parametrize(
        ("text", "expected", "named"),
        [
            ("Cy3 secondary", Polarity.FLUORESCENCE, "a fluorophore (Cy3)"),
            ("Alexa 594", Polarity.FLUORESCENCE, "a fluorophore (Alexa)"),
            ("AlexaFluor488", Polarity.FLUORESCENCE, "a fluorophore (AlexaFluor)"),
            ("AF488", Polarity.FLUORESCENCE, "a fluorophore (AF488)"),
            ("ch2_eGFP", Polarity.FLUORESCENCE, "a fluorophore (GFP)"),
            ("excitation 488 nm", Polarity.FLUORESCENCE, "a laser line (488 nm)"),
            ("laser 561nm", Polarity.FLUORESCENCE, "a laser line (561nm)"),
            ("DAB_counterstain", Polarity.BRIGHTFIELD, "a brightfield stain (DAB)"),
            ("H&E", Polarity.BRIGHTFIELD, "a brightfield stain (H&E)"),
            ("bright-field, 10x", Polarity.BRIGHTFIELD, "a brightfield stain (bright-field)"),
        ],
    )
    def test_stains_fluorophores_and_laser_lines_named_in_free_text(
        self, tmp_path: Path, text: str, expected: Polarity, named: str
    ) -> None:
        pixels = np.zeros((20, 30), np.uint8)
        tifffile.imwrite(tmp_path / "described.tif", pixels, description=text, metadata=None)
        tifffile.imwrite(tmp_path / "imagej.tif", pixels, imagej=True, metadata={"Info": text})
        tifffile.imwrite(tmp_path / "labels.tif", pixels, imagej=True, metadata={"Labels": [text]})

        for name in ("described.tif", "imagej.tif", "labels.tif"):
            evidence = from_metadata(tmp_path / name)
            assert evidence.polarity is expected, name
            assert evidence.reason == f"metadata text names {named}", name

    def test_bare_laser_line_counts_only_in_a_channel_name(self, tmp_path: Path) -> None:
        pixels = np.zeros((20, 30), np.uint8)
        tifffile.imwrite(tmp_path / "described.tif", pixels, description="488", metadata=None)
        _write_ome(tmp_path / "channel.ome.tif", pixels, Name="Ch 488")
        _write_ome(tmp_path / "decimal.ome.tif", pixels, Name="gain 0.488")

        assert from_metadata(tmp_path / "described.tif").polarity is None
        assert from_metadata(tmp_path / "channel.ome.tif").polarity is Polarity.FLUORESCENCE
        assert from_metadata(tmp_path / "decimal.ome.tif").polarity is None


class TestDecide:
    def test_pixels_alone(self, tmp_path: Path, brightfield_image: NDArray[np.uint8]) -> None:
        cv2.imwrite(str(tmp_path / "section.png"), brightfield_image)

        decision = decide(tmp_path / "section.png")

        assert decision.polarity is Polarity.BRIGHTFIELD
        assert decision.source == "pixels"
        assert decision.metadata is None
        assert decision.pixels is Polarity.BRIGHTFIELD
        assert not decision.conflict
        assert decision.note == (
            "format carries no imaging-mode tags; 100% of the image border is in the bright class"
        )

    def test_metadata_and_pixels_agree(
        self, tmp_path: Path, fluorescence_image: NDArray[np.uint8]
    ) -> None:
        _write_ome(tmp_path / "section.ome.tif", fluorescence_image, Name="DAPI")

        decision = decide(tmp_path / "section.ome.tif")

        assert decision.polarity is Polarity.FLUORESCENCE
        assert decision.source == "metadata_and_pixels"
        assert decision.metadata is Polarity.FLUORESCENCE
        assert not decision.conflict

    def test_pixels_win_over_stale_metadata_and_the_conflict_is_flagged(
        self, tmp_path: Path, brightfield_image: NDArray[np.uint8]
    ) -> None:
        _write_ome(tmp_path / "section.ome.tif", brightfield_image, ContrastMethod="Fluorescence")

        decision = decide(tmp_path / "section.ome.tif")

        assert decision.polarity is Polarity.BRIGHTFIELD
        assert decision.source == "pixels"
        assert decision.metadata is Polarity.FLUORESCENCE
        assert decision.pixels is Polarity.BRIGHTFIELD
        assert decision.conflict
        assert decision.note == (
            "metadata says fluorescence (OME ContrastMethod=Fluorescence) but the image looks "
            "like brightfield (100% of the image border is in the bright class)"
        )

    @pytest.mark.parametrize("user", [Polarity.FLUORESCENCE, "fluorescence"])
    def test_user_setting_overrides_metadata_and_pixels(
        self, tmp_path: Path, brightfield_image: NDArray[np.uint8], user: Polarity | str
    ) -> None:
        _write_ome(tmp_path / "section.ome.tif", brightfield_image, ContrastMethod="Brightfield")

        decision = decide(tmp_path / "section.ome.tif", user=user)

        assert decision.polarity is Polarity.FLUORESCENCE
        assert decision.source == "user"
        assert decision.metadata is Polarity.BRIGHTFIELD
        assert decision.pixels is Polarity.BRIGHTFIELD
        assert not decision.conflict

    def test_unknown_user_setting_is_rejected(
        self, tmp_path: Path, brightfield_image: NDArray[np.uint8]
    ) -> None:
        cv2.imwrite(str(tmp_path / "section.png"), brightfield_image)

        with pytest.raises(ValueError, match="'darkfield'.*'fluorescence', 'brightfield'"):
            decide(tmp_path / "section.png", user="darkfield")

    def test_given_image_is_used_instead_of_the_file(
        self,
        tmp_path: Path,
        fluorescence_image: NDArray[np.uint8],
        brightfield_image: NDArray[np.uint8],
    ) -> None:
        cv2.imwrite(str(tmp_path / "section.png"), fluorescence_image)

        decision = decide(tmp_path / "section.png", image=brightfield_image)

        assert decision.polarity is Polarity.BRIGHTFIELD

    @pytest.mark.parametrize("name", ["scrambled.tif", "header_only.tif", "cut_short.tif"])
    @pytest.mark.parametrize("user", [None, "fluorescence"])
    def test_unreadable_tags_leave_the_decision_to_the_given_image(
        self, tmp_path: Path, brightfield_image: NDArray[np.uint8], name: str, user: str | None
    ) -> None:
        _write_damaged_files(tmp_path, brightfield_image)

        decision = decide(tmp_path / name, image=brightfield_image, user=user)

        assert decision.metadata is None
        assert decision.pixels is Polarity.BRIGHTFIELD
        assert decision.polarity is (
            Polarity.BRIGHTFIELD if user is None else Polarity.FLUORESCENCE
        )
        assert not decision.conflict

    def test_min_is_white_storage_does_not_change_the_decision(
        self, tmp_path: Path, fluorescence_image: NDArray[np.uint8]
    ) -> None:
        tifffile.imwrite(tmp_path / "white.tif", 255 - fluorescence_image, photometric="miniswhite")

        assert decide(tmp_path / "white.tif").polarity is Polarity.FLUORESCENCE

    def test_decision_fields_resolve_to_runtime_types(self) -> None:
        hints = typing.get_type_hints(PolarityDecision)

        assert hints["source"] is DecisionSource
        assert set(typing.get_args(DecisionSource)) == {"user", "pixels", "metadata_and_pixels"}
        assert hints["polarity"] is Polarity

    def test_decision_serialises_to_json(
        self, tmp_path: Path, brightfield_image: NDArray[np.uint8]
    ) -> None:
        _write_ome(tmp_path / "section.ome.tif", brightfield_image, ContrastMethod="Fluorescence")

        as_dict = decide(tmp_path / "section.ome.tif").to_dict()

        assert json.loads(json.dumps(as_dict)) == as_dict
        assert as_dict["polarity"] == "brightfield"
        assert as_dict["source"] == "pixels"
        assert as_dict["metadata"] == "fluorescence"
        assert as_dict["pixels"] == "brightfield"
        assert as_dict["conflict"] is True
        assert as_dict["confidence"] == pytest.approx(1.0)
        assert set(as_dict) == {
            "polarity",
            "source",
            "metadata",
            "pixels",
            "confidence",
            "conflict",
            "note",
        }


class TestToBrightTissue:
    def test_brightfield_becomes_bright_tissue_on_a_zero_background(
        self, brightfield_image: NDArray[np.uint8]
    ) -> None:
        bright = to_bright_tissue(brightfield_image, Polarity.BRIGHTFIELD)

        height, width = SLIDE_SHAPE
        slide = bright[:20, :20]
        tissue = bright[height // 2 - 20 : height // 2 + 20, width // 2 - 20 : width // 2 + 20]
        assert bright.dtype == np.uint8
        assert np.median(bright) == 0
        assert slide.mean() < 2
        assert tissue.mean() == pytest.approx(235 - 90, abs=3)
        assert from_pixels(bright).polarity is Polarity.FLUORESCENCE

    def test_brightfield_matches_invert_then_subtract_the_slide_level(
        self, brightfield_image: NDArray[np.uint8]
    ) -> None:
        inverted = 255 - brightfield_image.astype(np.int16)
        expected = np.clip(inverted - int(np.median(inverted)), 0, 255).astype(np.uint8)

        np.testing.assert_array_equal(
            to_bright_tissue(brightfield_image, Polarity.BRIGHTFIELD), expected
        )

    def test_unknown_polarity_is_rejected_with_the_valid_values(
        self, brightfield_image: NDArray[np.uint8]
    ) -> None:
        with pytest.raises(ValueError, match="'darkfield'.*'fluorescence', 'brightfield'"):
            to_bright_tissue(brightfield_image, "darkfield")

    def test_fluorescence_is_returned_unchanged(
        self, fluorescence_image: NDArray[np.uint8]
    ) -> None:
        assert to_bright_tissue(fluorescence_image, Polarity.FLUORESCENCE) is fluorescence_image

    @pytest.mark.parametrize("polarity", list(Polarity))
    def test_image_must_be_eight_bit_grayscale_whatever_the_polarity(
        self, brightfield_image: NDArray[np.uint8], polarity: Polarity
    ) -> None:
        with pytest.raises(ValueError, match="2-D uint8"):
            to_bright_tissue(brightfield_image.astype(np.uint16), polarity)
        with pytest.raises(ValueError, match="2-D uint8"):
            to_bright_tissue(np.dstack([brightfield_image] * 3), polarity)


@pytest.fixture(scope="module")
def manifest() -> fixtures.RegistrationManifest:
    try:
        return fixtures.load_manifest()
    except FileNotFoundError as missing:
        pytest.skip(str(missing))


class TestFixtureSections:
    def test_every_allen_plate_reads_as_fluorescence_and_its_negative_as_brightfield(
        self, manifest: fixtures.RegistrationManifest
    ) -> None:
        plates = [key for key, row in manifest.sections.items() if row["set"] == "allen"]
        assert plates

        for key in plates:
            tissue = fixtures.load_section(key, manifest).tissue
            assert from_pixels(tissue).polarity is Polarity.FLUORESCENCE, key
            assert from_pixels(255 - tissue).polarity is Polarity.BRIGHTFIELD, key

    @pytest.mark.parametrize("key", BRAIN_SECTIONS)
    def test_brain_sections_read_as_fluorescence_and_their_negatives_as_brightfield(
        self, manifest: fixtures.RegistrationManifest, key: str
    ) -> None:
        tissue = fixtures.load_section(key, manifest).tissue

        assert from_pixels(tissue).polarity is Polarity.FLUORESCENCE
        assert from_pixels(255 - tissue).polarity is Polarity.BRIGHTFIELD
