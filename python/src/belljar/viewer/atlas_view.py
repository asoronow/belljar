"""Slices of the atlas for the window, cut as the align step cuts them."""

from __future__ import annotations

import base64
import io
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import cv2
import numpy as np

from belljar.atlas.section_slice import slice_for_alignment
from belljar.io.painted_masks import painted_pixels
from belljar.types import SliceAlignment

if TYPE_CHECKING:
    from collections.abc import Sequence

    from numpy.typing import NDArray

    from belljar.atlas.section_slice import AtlasSlice
    from belljar.atlas.source import AtlasSource
    from belljar.io.painted_masks import Stroke
    from belljar.types import TiltModel

__all__ = ["AtlasView", "SliceRequest", "region_borders"]


@dataclass(frozen=True)
class SliceRequest:
    """A plane through the atlas and the size it is shown at.

    Attributes:
        ap: Position along the anterior-posterior axis, in planes.
        angle_x: Tilt about the medial-lateral axis, in degrees.
        angle_y: Tilt about the dorsal-ventral axis, in degrees.
        hemisphere: ``"W"`` for the whole slice, ``"L"`` for the half on its
            left as it is shown, ``"R"`` for the half on its right.
        region: ``"A"`` for all of the slice, ``"C"`` for the cerebrum
            alone, ``"NC"`` for all but the cerebrum.
        tilt_model: The model the position and the angles are stated in.
        max_size: The most pixels the longer side of the images has.
    """

    ap: float
    angle_x: float
    angle_y: float
    hemisphere: str = "W"
    region: str = "A"
    tilt_model: TiltModel = "rotation"
    max_size: int = 1024

    @property
    def plane(self) -> tuple[float, float, float, str, str, str]:
        """What of the request decides the cut: every field but ``max_size``."""
        return (
            self.ap,
            self.angle_x,
            self.angle_y,
            self.hemisphere,
            self.region,
            self.tilt_model,
        )


class AtlasView:
    """Cuts slices of one atlas for display.

    The last slice cut is kept, so that asking what lies under a point of
    the slice on screen cuts nothing.

    Args:
        atlas: The atlas.
        cerebrum_parent_ids: ``atlas.cerebrum_parent_ids`` of the settings,
            as the align step passes them to the slicer.
    """

    def __init__(self, atlas: AtlasSource, cerebrum_parent_ids: list[str]) -> None:
        self.atlas = atlas
        self._cerebrum_parent_ids = cerebrum_parent_ids
        self._last: tuple[tuple[float, float, float, str, str, str], AtlasSlice] | None = None

    def load(self) -> None:
        """Read the volumes of the atlas, which takes a while the first time.

        An atlas whose reference is painted has no reference volume to read.
        """
        if self.atlas.paints_reference:
            self.atlas.hemisphere_annotation()
        else:
            self.atlas.get_hemisphere()

    def slice(
        self, request: SliceRequest, mask: Sequence[Stroke] | None = None
    ) -> dict[str, Any]:
        """Return the reference and the region borders of a plane, as PNG images.

        Args:
            request: The plane and the size it is shown at.
            mask: A painted mask to show on the slice, as the align step
                erases it; none is shown when omitted.

        Returns:
            ``{"width": int, "height": int, "reference_png": str,
            "outlines_png": str, "pixel_um": float}``. Both images are
            base64 PNG of that width and height: the reference in 8-bit
            grey, the outlines in one bit, white on the borders.
            ``pixel_um`` is the size of a pixel of them in micrometres.
            With ``mask``, also ``"mask_png": str``, an image like the
            outlines, white where the mask paints the slice out.

        Raises:
            ValueError: If the plane holds none of the atlas, or the request
                names a hemisphere, a region or a tilt model there is none
                of, or a region of an atlas that does not name the cerebrum.
        """
        cut = self._cut(request)
        height, width = cut.labels.shape
        rows, columns = _shown(height, width, request.max_size)
        reference = cut.reference
        if (len(rows), len(columns)) != (height, width):
            reference = cv2.resize(
                reference, (len(columns), len(rows)), interpolation=cv2.INTER_AREA
            )
        borders = region_borders(cut.labels[np.ix_(rows, columns)])
        shown = {
            "width": len(columns),
            "height": len(rows),
            "reference_png": _png(np.asarray(reference, dtype=np.uint8)),
            "outlines_png": _png(borders),
            "pixel_um": float(self.atlas.resolution[2]) * width / len(columns),
        }
        if mask is not None:
            painted = painted_pixels(mask, (height, width), cut.pixel_um)
            shown["mask_png"] = _png(painted[np.ix_(rows, columns)])
        return shown

    def region_at(self, request: SliceRequest, x: int, y: int) -> dict[str, Any]:
        """Return the structure under a pixel of the images `slice` gives for ``request``.

        Returns:
            ``{"id": int, "acronym": str | None, "name": str | None}``; the
            id is 0, without a name, outside the brain.

        Raises:
            ValueError: As `slice`, or if the pixel is not in the image.
        """
        cut = self._cut(request)
        height, width = cut.labels.shape
        rows, columns = _shown(height, width, request.max_size)
        if not (0 <= x < len(columns) and 0 <= y < len(rows)):
            raise ValueError(
                f"the point ({x}, {y}) is outside the slice, which is {len(columns)} by "
                f"{len(rows)} pixels"
            )
        structure_id = int(cut.labels[rows[y], columns[x]])
        entry = self.atlas.structure_map.get(structure_id) if structure_id else None
        return {
            "id": structure_id,
            "acronym": None if entry is None else entry["acronym"],
            "name": None if entry is None else entry["name"],
        }

    def _cut(self, request: SliceRequest) -> AtlasSlice:
        if self._last is not None and self._last[0] == request.plane:
            return self._last[1]
        alignment = SliceAlignment(
            section_name="the slice on screen",
            ap_position=request.ap,
            x_angle=request.angle_x,
            y_angle=request.angle_y,
            hemisphere=request.hemisphere,
            region=request.region,
            tilt_model=request.tilt_model,
        )
        cut = slice_for_alignment(self.atlas, alignment, self._cerebrum_parent_ids)
        self._last = (request.plane, cut)
        return cut


def region_borders(labels: NDArray[Any]) -> NDArray[np.bool_]:
    """Mark the pixels whose label differs from that of the pixel to their right or below.

    A border is one pixel wide, on the upper and the left side of where two
    labels meet.
    """
    borders = np.zeros(labels.shape, dtype=np.bool_)
    borders[:, :-1] |= labels[:, :-1] != labels[:, 1:]
    borders[:-1, :] |= labels[:-1, :] != labels[1:, :]
    return borders


def outlines_png(labels: NDArray[Any], max_size: int) -> dict[str, Any]:
    """Return the borders between the labels of an image, to lay over the image they label.

    Returns:
        ``{"width": int, "height": int, "outlines_png": str}``: a base64 PNG
        of that size, at most ``max_size`` on its longer side, white on the
        borders and clear elsewhere.
    """
    height, width = labels.shape[:2]
    rows, columns = _shown(height, width, max_size)
    borders = region_borders(labels[np.ix_(rows, columns)])
    pixels = np.zeros((*borders.shape, 4), dtype=np.uint8)
    pixels[borders] = 255
    return {"width": len(columns), "height": len(rows), "outlines_png": _png(pixels)}


def _shown(height: int, width: int, max_size: int) -> tuple[NDArray[np.intp], NDArray[np.intp]]:
    """The rows and columns of a slice that are shown: the nearest to the centre of each pixel.

    A slice whose longer side is over ``max_size`` is shown smaller; none is
    shown larger than it is.
    """
    scale = min(1.0, max_size / max(height, width))
    shown_height = max(1, round(height * scale))
    shown_width = max(1, round(width * scale))
    rows = ((np.arange(shown_height) + 0.5) * height / shown_height).astype(np.intp)
    columns = ((np.arange(shown_width) + 0.5) * width / shown_width).astype(np.intp)
    return rows, columns


def _png(image: NDArray[np.uint8] | NDArray[np.bool_]) -> str:
    from PIL import Image

    encoded = io.BytesIO()
    Image.fromarray(image).save(encoded, format="PNG")
    return base64.b64encode(encoded.getvalue()).decode("ascii")
