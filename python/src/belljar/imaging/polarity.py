"""Whether an image shows bright tissue on a dark slide or dark tissue on a bright one.

Every stage that looks at a section assumes that bright means more cell bodies,
as in a fluorescence image. A brightfield image has it the other way round and
must be inverted first. This module decides which kind an image is, from two
pieces of evidence:

    metadata    The imaging mode an OME-TIFF records for its channels, a
                fluorophore or wavelength on a channel, or a fluorophore or
                stain named in a channel name or in the file's free text.
    pixels      The brightness class that fills the image border is the slide,
                and a bright slide means brightfield.

An explicit user setting always wins. Otherwise the pixels decide, and a
disagreement with the metadata is reported, because exported images often
carry stale tags.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import cv2
import numpy as np
import tifffile

from belljar.io.formats import is_tiff

if TYPE_CHECKING:
    from numpy.typing import NDArray

__all__ = [
    "DecisionSource",
    "ImageDecodeError",
    "MetadataEvidence",
    "PixelEvidence",
    "Polarity",
    "PolarityDecision",
    "decide",
    "from_metadata",
    "from_pixels",
    "load_image",
    "to_bright_tissue",
    "to_grey_uint8",
]

DecisionSource = Literal["user", "pixels", "metadata_and_pixels"]

_BIGTIFF_SUFFIX = ".btf"

_OME_MODE_ATTRIBUTES = re.compile(r'(ContrastMethod|IlluminationType|AcquisitionMode)="([^"]+)"')
_OME_FLUOROPHORE_ATTRIBUTES = re.compile(r'(Fluor|EmissionWavelength|ExcitationWavelength)="')
_OME_CHANNEL_NAMES = re.compile(r'Channel[^>]*Name="([^"]+)"')
# Names are delimited by letters rather than by \b, which would treat the underscore and digits
# of "DAPI_1" or "Alexa594" as part of the word. Fluorescent proteins carry prefixes (eGFP, mRFP,
# sfGFP), so only the end of their names is anchored.
_FLUOROPHORE_NAMES = re.compile(
    r"(?:(?<![a-z])(?:dapi|hoechst|tdtomato|mcherry|cy[357]|alexa(?:[ _-]?fluor)?|fitc|tritc"
    r"|af\d{3})|gfp|yfp|rfp)(?![a-z])",
    re.IGNORECASE,
)
_BRIGHTFIELD_STAINS = re.compile(
    r"(?<![a-z])(?:bright[ -]?field|nissl|cresyl|h&e|ha?ematoxylin|dab|thionin|transmitted)"
    r"(?![a-z])",
    re.IGNORECASE,
)
_LASER_LINES = "405|488|555|561|568|594|640|647"
_LASER_LINE_IN_CHANNEL_NAME = re.compile(rf"(?<![\d.])(?:{_LASER_LINES})(?![\d.])")
_LASER_LINE_WITH_UNIT = re.compile(rf"(?<![\d.])(?:{_LASER_LINES})\s?nm(?![a-z])", re.IGNORECASE)
_IMAGEJ_TEXT_FIELDS = ("Info", "Labels")
_FLUORESCENCE_MODES = ("fluor", "confocal", "photon")
_BRIGHTFIELD_MODES = ("bright", "transmitted")

_ANALYSIS_MAX_SIDE = 800
_ANALYSIS_BLUR_SIGMA = 2.0
RANGE_PERCENTILES = (0.5, 99.5)
_BORDER_SHARE_OF_SHORT_SIDE = 0.03
_BORDER_MIN_PX = 2


class ImageDecodeError(ValueError):
    """An image file exists but its pixels could not be read from it."""


class Polarity(str, Enum):
    """How tissue brightness relates to the slide around it."""

    FLUORESCENCE = "fluorescence"
    BRIGHTFIELD = "brightfield"


@dataclass(frozen=True)
class MetadataEvidence:
    """What a file's metadata says about its polarity.

    Attributes:
        polarity: The polarity the metadata states, or None when it states none.
        reason: The tag or name the reading rests on, or why there is none.
    """

    polarity: Polarity | None
    reason: str


@dataclass(frozen=True)
class PixelEvidence:
    """What an image's pixels say about its polarity.

    Attributes:
        polarity: The polarity the image border points to.
        confidence: 0 when the border is split evenly between the dark and the
            bright class, 1 when it lies entirely in one of them.
        reason: The share of the border found in the bright class.
    """

    polarity: Polarity
    confidence: float
    reason: str


@dataclass(frozen=True)
class PolarityDecision:
    """The polarity to use for an image, with the evidence behind it.

    Attributes:
        polarity: The polarity to use.
        source: Which evidence settled it: ``"user"`` for a user setting,
            ``"pixels"`` when the metadata is silent or disagrees, and
            ``"metadata_and_pixels"`` when the two agree.
        metadata: The polarity read from the metadata, or None.
        pixels: The polarity read from the pixels.
        confidence: Confidence of the pixel reading, from 0 to 1. It describes
            ``pixels`` only, not ``polarity``: a user setting overrides even a
            confident pixel reading, and a section that fills the frame gives a
            confident reading that is wrong.
        conflict: Whether the metadata and the pixels disagree while the pixels
            decide. Never set when a user setting decides.
        note: The reasons behind both readings; empty when a user setting decides.
    """

    polarity: Polarity
    source: DecisionSource
    metadata: Polarity | None
    pixels: Polarity
    confidence: float
    conflict: bool
    note: str

    def to_dict(self) -> dict[str, str | float | bool | None]:
        """Return the decision as plain JSON-serialisable values keyed by field name."""
        return {
            "polarity": self.polarity.value,
            "source": self.source,
            "metadata": None if self.metadata is None else self.metadata.value,
            "pixels": self.pixels.value,
            "confidence": self.confidence,
            "conflict": self.conflict,
            "note": self.note,
        }


def from_metadata(path: Path | str) -> MetadataEvidence:
    """Read the polarity a file's metadata states.

    Only TIFF files carry anything usable. The first of these that applies
    decides: an OME ``ContrastMethod``, ``IlluminationType`` or
    ``AcquisitionMode`` naming a fluorescence or a transmitted-light mode; a
    fluorophore or an excitation or emission wavelength on an OME channel; a
    fluorophore name or a laser line, then a brightfield stain name, in the
    metadata text.

    The metadata text is the OME channel names and the file's free text: the
    ImageJ ``Info`` and ``Labels`` fields, and the image description unless it
    is the OME or ImageJ header. Header fields hold image sizes, value ranges
    and pixel spacings that read like laser lines, so they are never searched,
    and a bare laser line counts only in a channel name; in free text it must
    be followed by ``nm``.

    Reading never fails: a file whose tags cannot be parsed states no polarity,
    and the reason names the error.

    Args:
        path: Image file.

    Returns:
        The stated polarity with the tag it rests on, or a None polarity with
        the reason the file states none.
    """
    path = Path(path)
    if not _is_tiff_like(path):
        return MetadataEvidence(None, "format carries no imaging-mode tags")
    # A damaged or mislabelled file fails inside the TIFF parser with its own error, with struct,
    # OS, key or value errors, and none of them may keep the pixels from deciding.
    try:
        return _from_tiff_tags(path)
    except Exception as error:
        return MetadataEvidence(None, f"metadata unreadable: {type(error).__name__}")


def _from_tiff_tags(path: Path) -> MetadataEvidence:
    with tifffile.TiffFile(path) as tiff:
        page = tiff.pages.first
        ome = tiff.ome_metadata or ""
        free_text = _imagej_text(tiff.imagej_metadata)
        if not (page.is_ome or page.is_imagej):
            free_text.append(page.description or "")
        photometric = getattr(page.photometric, "name", str(page.photometric))
        samples_per_pixel = page.samplesperpixel

    for attribute, value in _OME_MODE_ATTRIBUTES.findall(ome):
        mode = value.lower()
        if any(word in mode for word in _FLUORESCENCE_MODES):
            return MetadataEvidence(Polarity.FLUORESCENCE, f"OME {attribute}={value}")
        if any(word in mode for word in _BRIGHTFIELD_MODES):
            return MetadataEvidence(Polarity.BRIGHTFIELD, f"OME {attribute}={value}")
    if _OME_FLUOROPHORE_ATTRIBUTES.search(ome):
        return MetadataEvidence(
            Polarity.FLUORESCENCE, "OME channel has a fluorophore or wavelength"
        )

    channel_names = "\n".join(_OME_CHANNEL_NAMES.findall(ome))
    text = "\n".join([channel_names, *free_text])
    fluorophore = _FLUOROPHORE_NAMES.search(text)
    if fluorophore:
        return MetadataEvidence(
            Polarity.FLUORESCENCE, f"metadata text names a fluorophore ({fluorophore.group(0)})"
        )
    laser_line = _LASER_LINE_IN_CHANNEL_NAME.search(channel_names) or _LASER_LINE_WITH_UNIT.search(
        text
    )
    if laser_line:
        return MetadataEvidence(
            Polarity.FLUORESCENCE, f"metadata text names a laser line ({laser_line.group(0)})"
        )
    stain = _BRIGHTFIELD_STAINS.search(text)
    if stain:
        return MetadataEvidence(
            Polarity.BRIGHTFIELD, f"metadata text names a brightfield stain ({stain.group(0)})"
        )

    if photometric == "RGB" and samples_per_pixel >= 3:
        return MetadataEvidence(None, "RGB TIFF, mode not stated")
    return MetadataEvidence(None, f"TIFF PhotometricInterpretation={photometric}, mode not stated")


def from_pixels(image: NDArray) -> PixelEvidence:
    """Read the polarity from the brightness of the image border.

    The image is split into a dark and a bright class at its Otsu level. The
    slide surrounds the section, so the class that fills the border is the
    slide: a bright border means brightfield.

    A section that fills the frame and touches all four edges puts tissue on
    the border instead, and reads as the opposite polarity with high
    confidence. A conflict with the metadata in which the pixel confidence is
    high is that case.

    An image of one flat level has no border class to speak of. It keeps the
    polarity the rule gives it, fluorescence when it is all zero and
    brightfield otherwise, at confidence 0.

    Args:
        image: Any image :func:`to_grey_uint8` accepts.

    Returns:
        The polarity, how one-sided the border is, and the border share behind it.

    Raises:
        ValueError: If :func:`to_grey_uint8` rejects the image.
    """
    grey = to_grey_uint8(image)
    scale = min(1.0, _ANALYSIS_MAX_SIDE / max(grey.shape))
    small = cv2.resize(grey, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    smooth = cv2.GaussianBlur(small, (0, 0), _ANALYSIS_BLUR_SIGMA)
    otsu_level, _ = cv2.threshold(smooth, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    bright = smooth > otsu_level

    width = max(_BORDER_MIN_PX, int(_BORDER_SHARE_OF_SHORT_SIDE * min(smooth.shape)))
    border = np.zeros(smooth.shape, bool)
    border[:width] = border[-width:] = True
    border[:, :width] = border[:, -width:] = True

    bright_share = float(bright[border].mean())
    polarity = Polarity.BRIGHTFIELD if bright_share > 0.5 else Polarity.FLUORESCENCE
    if smooth.min() == smooth.max():
        return PixelEvidence(
            polarity=polarity,
            confidence=0.0,
            reason="the image is one flat level, so its border cannot tell slide from tissue",
        )
    return PixelEvidence(
        polarity=polarity,
        confidence=abs(bright_share - 0.5) * 2,
        reason=f"{bright_share:.0%} of the image border is in the bright class",
    )


def to_grey_uint8(image: NDArray) -> NDArray[np.uint8]:
    """Reduce a loaded image to 8-bit grayscale.

    This is the step between :func:`load_image` and the functions that work
    on a section, which take an 8-bit grayscale image.

    Colour is reduced with BGR weights whatever the channel order, and an
    alpha channel is ignored. An 8-bit image keeps its values; any other
    depth is rescaled so that the ``RANGE_PERCENTILES`` percentiles of its own
    values span 0 to 255. Values that are not finite are set to the low end
    of that range, except positive infinity, which is set to the high end.

    Args:
        image: Grayscale image of shape (height, width), or colour image of
            shape (height, width, 3) or (height, width, 4). Boolean, integer
            or floating point.

    Returns:
        The image as 8-bit grayscale.

    Raises:
        ValueError: If the image is empty, is not boolean, integer or
            floating point, has no finite value, or has another shape. A
            planar image, with its channels first, is named as such.
    """
    image = np.asarray(image)
    is_number = np.issubdtype(image.dtype, np.integer) or np.issubdtype(image.dtype, np.floating)
    if not (is_number or image.dtype == np.bool_):
        raise ValueError(
            f"expected a boolean, integer or floating-point image, got dtype {image.dtype}"
        )
    if image.size == 0:
        raise ValueError(f"the image is empty: shape {image.shape}")

    if image.ndim == 2:
        grey = image
    elif image.ndim == 3 and image.shape[2] in (3, 4):
        natively_convertible = image.dtype in (np.uint8, np.uint16, np.float32)
        colour = image if natively_convertible else image.astype(np.float32)
        code = cv2.COLOR_BGR2GRAY if image.shape[2] == 3 else cv2.COLOR_BGRA2GRAY
        grey = np.asarray(cv2.cvtColor(colour, code))
    elif image.ndim == 3 and image.shape[0] in (3, 4):
        raise ValueError(
            f"expected the channels last, got a planar image of shape {image.shape} "
            "with its channels first; move them last with np.moveaxis(image, 0, -1)"
        )
    else:
        raise ValueError(
            f"expected a grayscale or colour image, got an array of shape {image.shape}"
        )

    if grey.dtype == np.uint8:
        return np.asarray(grey, dtype=np.uint8)
    if grey.dtype == np.bool_:
        grey = grey.astype(np.uint8)
    finite = np.isfinite(grey)
    if finite.all():
        low, high = np.percentile(grey, RANGE_PERCENTILES)
    elif finite.any():
        low, high = np.percentile(grey[finite], RANGE_PERCENTILES)
        grey = np.nan_to_num(grey, nan=low, posinf=high, neginf=low)
    else:
        raise ValueError("the image has no finite value")
    spread = max(high - low, 1e-6)
    return np.clip((grey.astype(np.float32) - low) / spread * 255, 0, 255).astype(np.uint8)


def load_image(path: Path | str) -> NDArray:
    """Load an image's stored values with the TIFF storage convention undone.

    A TIFF tagged MinIsWhite stores 0 for white, and the stored values come
    back from the reader untouched, so they are flipped here. That tag
    describes the file, not how the tissue was imaged: afterwards a larger
    value is always a brighter pixel.

    Unlike :func:`belljar.io.formats.read_image`, nothing is converted to
    8 bits, and only the first page of a TIFF is read.

    Args:
        path: Image file.

    Returns:
        The pixel values in the dtype they are stored in.

    Raises:
        FileNotFoundError: If there is no file at ``path``.
        ImageDecodeError: If the file is there but cannot be decoded, or is a
            MinIsWhite TIFF of signed integers, which have no white level.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"image file not found: {path}")
    if not _is_tiff_like(path):
        image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if image is None:
            raise ImageDecodeError(f"image file could not be decoded: {path}")
        return image

    try:
        with tifffile.TiffFile(path) as tiff:
            page = tiff.pages.first
            values = page.asarray()
            min_is_white = getattr(page.photometric, "name", "") == "MINISWHITE"
    except Exception as error:
        raise ImageDecodeError(
            f"TIFF file could not be decoded: {path} ({type(error).__name__}: {error})"
        ) from error
    if not min_is_white:
        return values
    if values.dtype == np.bool_:
        return ~values
    if np.issubdtype(values.dtype, np.unsignedinteger):
        return np.iinfo(values.dtype).max - values
    if np.issubdtype(values.dtype, np.floating):
        return values.max() - values
    raise ImageDecodeError(
        f"MinIsWhite TIFF of {values.dtype} samples has no white level to flip against: {path}"
    )


def decide(
    path: Path | str,
    image: NDArray | None = None,
    user: Polarity | str | None = None,
) -> PolarityDecision:
    """Decide the polarity to use for an image.

    A user setting wins outright. Without one the pixels decide; the metadata
    either agrees, says nothing, or disagrees, in which case the conflict is
    flagged and explained in the note.

    Args:
        path: Image file; its metadata is always read.
        image: The image's pixels when already loaded; read from ``path`` with
            :func:`load_image` when omitted. They must be as :func:`load_image`
            returns them, with the values of a MinIsWhite TIFF already flipped:
            the stored values of such a file read as the opposite polarity.
        user: Polarity set by the user, as a :class:`Polarity` or its value.

    Returns:
        The polarity to use together with both readings.

    Raises:
        FileNotFoundError: If ``image`` is omitted and there is no file at ``path``.
        ImageDecodeError: If ``image`` is omitted and the file cannot be decoded.
        ValueError: If ``user`` is not a known polarity; the message lists the
            valid values.
    """
    chosen = _as_polarity(user) if user else None
    if image is None:
        image = load_image(path)
    metadata = from_metadata(path)
    pixels = from_pixels(image)
    stated = metadata.polarity

    if chosen is not None:
        return PolarityDecision(
            polarity=chosen,
            source="user",
            metadata=stated,
            pixels=pixels.polarity,
            confidence=pixels.confidence,
            conflict=False,
            note="",
        )

    source: DecisionSource
    if stated is not None and stated is not pixels.polarity:
        conflict = True
        source = "pixels"
        note = (
            f"metadata says {stated.value} ({metadata.reason}) "
            f"but the image looks like {pixels.polarity.value} ({pixels.reason})"
        )
    else:
        conflict = False
        source = "pixels" if stated is None else "metadata_and_pixels"
        note = f"{metadata.reason}; {pixels.reason}"
    return PolarityDecision(
        polarity=pixels.polarity,
        source=source,
        metadata=stated,
        pixels=pixels.polarity,
        confidence=pixels.confidence,
        conflict=conflict,
        note=note,
    )


def to_bright_tissue(image: NDArray[np.uint8], polarity: Polarity | str) -> NDArray[np.uint8]:
    """Make tissue bright on a dark slide, whatever the polarity of the image.

    A brightfield image is inverted and the slide level, taken as the median
    of the inverted image, is subtracted, so the slide sits at 0. A
    fluorescence image is returned as it is.

    Args:
        image: 8-bit grayscale image, as :func:`to_grey_uint8` returns.
        polarity: Polarity of ``image``, as a :class:`Polarity` or its value.

    Returns:
        An 8-bit image in which brighter means more tissue.

    Raises:
        ValueError: If the image is not 8-bit grayscale or ``polarity`` is not
            a known polarity.
    """
    if image.ndim != 2 or image.dtype != np.uint8:
        raise ValueError(
            "expected a 2-D uint8 image, as to_grey_uint8 returns, "
            f"got {image.dtype} with shape {image.shape}"
        )
    if _as_polarity(polarity) is Polarity.FLUORESCENCE:
        return image
    inverted = 255 - image
    slide_level = int(np.median(inverted))
    return np.clip(inverted.astype(np.int16) - slide_level, 0, 255).astype(np.uint8)


def _as_polarity(value: Polarity | str) -> Polarity:
    try:
        return Polarity(value)
    except ValueError:
        valid = ", ".join(repr(polarity.value) for polarity in Polarity)
        raise ValueError(f"unknown polarity {value!r}; the valid values are {valid}") from None


def _imagej_text(imagej_metadata: dict[str, Any] | None) -> list[str]:
    """The fields of ImageJ metadata that hold text written by a person or an acquisition."""
    texts: list[str] = []
    for field in _IMAGEJ_TEXT_FIELDS:
        value = (imagej_metadata or {}).get(field)
        if isinstance(value, str):
            texts.append(value)
        elif isinstance(value, (list, tuple)):
            texts.extend(str(item) for item in value)
    return texts


def _is_tiff_like(path: Path) -> bool:
    return is_tiff(path) or path.suffix.lower() == _BIGTIFF_SUFFIX
