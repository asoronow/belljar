"""Whether an image shows bright tissue on a dark slide or dark tissue on a bright one.

Every stage that looks at a section assumes that bright means more cell bodies,
as in a fluorescence image. A brightfield image has it the other way round and
must be inverted first. This module decides which kind an image is, from two
pieces of evidence:

    metadata    The imaging mode an OME-TIFF records for its channels, a
                fluorophore or wavelength on a channel, or a stain named in a
                channel name or in the image description.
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
from typing import TYPE_CHECKING, Literal

import cv2
import numpy as np
import tifffile

from belljar.io.formats import is_tiff

if TYPE_CHECKING:
    from numpy.typing import NDArray

    DecisionSource = Literal["user setting", "pixels", "metadata and pixels agree"]

_BIGTIFF_SUFFIX = ".btf"

_OME_MODE_ATTRIBUTES = re.compile(r'(ContrastMethod|IlluminationType|AcquisitionMode)="([^"]+)"')
_OME_FLUOROPHORE_ATTRIBUTES = re.compile(r'(Fluor|EmissionWavelength|ExcitationWavelength)="')
_OME_CHANNEL_NAMES = re.compile(r'Channel[^>]*Name="([^"]+)"')
_FLUOROPHORE_NAMES = re.compile(
    r"dapi|hoechst|gfp|yfp|rfp|tdtomato|mcherry|cy[357]|alexa|fitc|tritc|af\d{3}"
    r"|\b(405|488|555|561|568|594|640|647)\b",
    re.IGNORECASE,
)
_BRIGHTFIELD_STAINS = re.compile(
    r"brightfield|bright field|nissl|cresyl|h&e|hematoxylin|dab|thionin|transmitted",
    re.IGNORECASE,
)
_FLUORESCENCE_MODES = ("fluor", "confocal", "photon")
_BRIGHTFIELD_MODES = ("bright", "transmitted")

_ANALYSIS_MAX_SIDE = 800
_ANALYSIS_BLUR_SIGMA = 2.0
_RANGE_PERCENTILES = (0.5, 99.5)
_BORDER_SHARE_OF_SHORT_SIDE = 0.03
_BORDER_MIN_PX = 2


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
        source: Which evidence settled it.
        metadata: The polarity read from the metadata, or None.
        pixels: The polarity read from the pixels.
        confidence: Confidence of the pixel reading, from 0 to 1.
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
    fluorophore name, then a brightfield stain name, in the channel names, the
    image description or the ImageJ metadata.

    Args:
        path: Image file.

    Returns:
        The stated polarity with the tag it rests on, or a None polarity with
        the reason the file states none.
    """
    path = Path(path)
    if not _is_tiff_like(path):
        return MetadataEvidence(None, "format carries no imaging-mode tags")

    with tifffile.TiffFile(path) as tiff:
        page = tiff.pages.first
        ome = tiff.ome_metadata or ""
        # An OME description is the XML already held in `ome`; searching it as free text would
        # take numeric attributes such as SizeX="640" for laser lines.
        description = "" if page.is_ome else page.description or ""
        imagej = str(tiff.imagej_metadata or "")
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

    names = " ".join([*_OME_CHANNEL_NAMES.findall(ome), description, imagej])
    fluorophore = _FLUOROPHORE_NAMES.search(names)
    if fluorophore:
        return MetadataEvidence(
            Polarity.FLUORESCENCE, f"channel name matches a fluorophore ({fluorophore.group(0)})"
        )
    stain = _BRIGHTFIELD_STAINS.search(names)
    if stain:
        return MetadataEvidence(
            Polarity.BRIGHTFIELD, f"description matches a brightfield stain ({stain.group(0)})"
        )

    if photometric == "RGB" and samples_per_pixel >= 3:
        return MetadataEvidence(None, "RGB TIFF, mode not stated")
    return MetadataEvidence(None, f"TIFF PhotometricInterpretation={photometric}, mode not stated")


def from_pixels(image: NDArray) -> PixelEvidence:
    """Read the polarity from the brightness of the image border.

    The image is split into a dark and a bright class at its Otsu level. The
    slide surrounds the section, so the class that fills the border is the
    slide: a bright border means brightfield.

    Args:
        image: Grayscale image, or a colour image with three or four channels
            last. Colour is reduced to grey with BGR weights whatever the
            channel order, which the border test is insensitive to. Any dtype;
            images that are not 8-bit are rescaled by their own 0.5th to
            99.5th percentile range.

    Returns:
        The polarity, how one-sided the border is, and the border share behind it.

    Raises:
        ValueError: If the image is neither grayscale nor colour.
    """
    grey = _to_grey_uint8(image)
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
    return PixelEvidence(
        polarity=polarity,
        confidence=abs(bright_share - 0.5) * 2,
        reason=f"{bright_share:.0%} of the image border is in the bright class",
    )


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
        FileNotFoundError: If a file that is not a TIFF cannot be read.
    """
    path = Path(path)
    if not _is_tiff_like(path):
        image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if image is None:
            raise FileNotFoundError(f"Failed to read image: {path}")
        return image

    with tifffile.TiffFile(path) as tiff:
        page = tiff.pages.first
        values = page.asarray()
        min_is_white = getattr(page.photometric, "name", "") == "MINISWHITE"
    if not min_is_white:
        return values
    is_integer = np.issubdtype(values.dtype, np.integer)
    white = np.iinfo(values.dtype).max if is_integer else values.max()
    return white - values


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
            :func:`load_image` when omitted.
        user: Polarity set by the user, as a :class:`Polarity` or its value.

    Returns:
        The polarity to use together with both readings.

    Raises:
        ValueError: If ``user`` is not a known polarity.
    """
    chosen = Polarity(user) if user else None
    if image is None:
        image = load_image(path)
    metadata = from_metadata(path)
    pixels = from_pixels(image)
    stated = metadata.polarity

    if chosen is not None:
        return PolarityDecision(
            polarity=chosen,
            source="user setting",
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
        source = "pixels" if stated is None else "metadata and pixels agree"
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


def to_bright_tissue(image: NDArray[np.uint8], polarity: Polarity) -> NDArray[np.uint8]:
    """Make tissue bright on a dark slide, whatever the polarity of the image.

    A brightfield image is inverted and the slide level, taken as the median
    of the inverted image, is subtracted, so the slide sits at 0. A
    fluorescence image is returned as it is.

    Args:
        image: 8-bit grayscale image.
        polarity: Polarity of ``image``.

    Returns:
        An 8-bit image in which brighter means more tissue.

    Raises:
        ValueError: If a brightfield image is not 8-bit.
    """
    if Polarity(polarity) is Polarity.FLUORESCENCE:
        return image
    if image.dtype != np.uint8:
        raise ValueError(f"a brightfield image must be uint8 to be inverted, got {image.dtype}")
    inverted = 255 - image
    slide_level = int(np.median(inverted))
    return np.clip(inverted.astype(np.int16) - slide_level, 0, 255).astype(np.uint8)


def _is_tiff_like(path: Path) -> bool:
    return is_tiff(path) or path.suffix.lower() == _BIGTIFF_SUFFIX


def _to_grey_uint8(image: NDArray) -> NDArray[np.uint8]:
    if image.ndim == 2:
        grey = image
    elif image.ndim == 3 and image.shape[2] == 3:
        grey = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    elif image.ndim == 3 and image.shape[2] == 4:
        grey = cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
    else:
        raise ValueError(
            f"expected a grayscale or colour image, got an array of shape {image.shape}"
        )
    if grey.dtype == np.uint8:
        return np.asarray(grey, dtype=np.uint8)
    low, high = np.percentile(grey, _RANGE_PERCENTILES)
    spread = max(high - low, 1e-6)
    return np.clip((grey.astype(np.float32) - low) / spread * 255, 0, 255).astype(np.uint8)
