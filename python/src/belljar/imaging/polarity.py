"""Whether an image shows bright tissue on a dark slide or dark tissue on a bright one.

Every stage that looks at a section assumes that bright means more cell bodies,
as in a fluorescence image. A brightfield image has it the other way round and
is inverted first. A user setting decides which kind an image is; without one
the pixels do: the brightness class that fills the image border is the slide,
and a bright slide means brightfield.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import cv2
import numpy as np

from belljar.io.formats import is_tiff
from belljar.io.tiff_files import read_tiff_page, tiff_header

if TYPE_CHECKING:
    from numpy.typing import NDArray

__all__ = [
    "DecisionSource",
    "ImageDecodeError",
    "PixelEvidence",
    "Polarity",
    "PolarityDecision",
    "decide",
    "from_pixels",
    "load_image",
    "to_bright_tissue",
    "to_grey_uint8",
]

DecisionSource = Literal["user", "pixels"]
"""What settled a polarity: a user setting, or the pixels of the image."""

_BIGTIFF_SUFFIX = ".btf"

_ANALYSIS_MAX_SIDE = 800
_ANALYSIS_BLUR_SIGMA = 2.0
RANGE_PERCENTILES = (0.5, 99.5)
"""The percentiles of an image's own values that `to_grey_uint8` spreads over 0 to 255."""
_BORDER_SHARE_OF_SHORT_SIDE = 0.03
_BORDER_MIN_PX = 2


class ImageDecodeError(ValueError):
    """An image file exists but its pixels could not be read from it."""


class Polarity(str, Enum):
    """How tissue brightness relates to the slide around it."""

    FLUORESCENCE = "fluorescence"
    BRIGHTFIELD = "brightfield"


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
        source: What settled it: ``"user"`` for a user setting, ``"pixels"``
            otherwise.
        pixels: The polarity read from the pixels.
        confidence: Confidence of the pixel reading, from 0 to 1. It describes
            ``pixels`` only, not ``polarity``: a user setting overrides even a
            confident pixel reading, and a section that fills the frame gives a
            confident reading that is wrong.
    """

    polarity: Polarity
    source: DecisionSource
    pixels: Polarity
    confidence: float

    def to_dict(self) -> dict[str, str | float]:
        """Return the decision as plain JSON-serialisable values keyed by field name."""
        return {
            "polarity": self.polarity.value,
            "source": self.source,
            "pixels": self.pixels.value,
            "confidence": self.confidence,
        }


def from_pixels(image: NDArray) -> PixelEvidence:
    """Read the polarity from the brightness of the image border.

    The image is split into a dark and a bright class at its Otsu level. The
    slide surrounds the section, so the class that fills the border is the
    slide: a bright border means brightfield.

    A section that fills the frame and touches all four edges puts tissue on
    the border instead, and reads as the opposite polarity with high
    confidence.

    An image of one flat level has no border class to speak of. It keeps the
    polarity the rule gives it, fluorescence when it is all zero and
    brightfield otherwise, at confidence 0.

    Args:
        image: Any image `to_grey_uint8` accepts.

    Returns:
        The polarity, how one-sided the border is, and the border share behind it.

    Raises:
        ValueError: If `to_grey_uint8` rejects the image.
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

    This is the step between `load_image` and the functions that work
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

    Unlike `belljar.io.formats.read_image`, nothing is converted to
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
        values = read_tiff_page(path)
        min_is_white = tiff_header(path).min_is_white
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
    """Decide the polarity to use for an image: the user's when one is set, else the pixels'.

    Args:
        path: Image file, read when ``image`` is omitted.
        image: The image's pixels when already loaded, as `load_image`
            returns them: the stored values of a MinIsWhite TIFF read as the
            opposite polarity.
        user: Polarity set by the user, as a `Polarity` or its value.

    Raises:
        FileNotFoundError: If ``image`` is omitted and there is no file at ``path``.
        ImageDecodeError: If ``image`` is omitted and the file cannot be decoded.
        ValueError: If ``user`` is not a known polarity; the message lists the
            valid values.
    """
    chosen = _as_polarity(user) if user else None
    if image is None:
        image = load_image(path)
    pixels = from_pixels(image)
    return PolarityDecision(
        polarity=pixels.polarity if chosen is None else chosen,
        source="pixels" if chosen is None else "user",
        pixels=pixels.polarity,
        confidence=pixels.confidence,
    )


def to_bright_tissue(image: NDArray[np.uint8], polarity: Polarity | str) -> NDArray[np.uint8]:
    """Make tissue bright on a dark slide, whatever the polarity of the image.

    A brightfield image is inverted and the slide level, taken as the median
    of the inverted image, is subtracted, so the slide sits at 0. A
    fluorescence image is returned as it is.

    Args:
        image: 8-bit grayscale image, as `to_grey_uint8` returns.
        polarity: Polarity of ``image``, as a `Polarity` or its value.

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


def _is_tiff_like(path: Path) -> bool:
    return is_tiff(path) or path.suffix.lower() == _BIGTIFF_SUFFIX
