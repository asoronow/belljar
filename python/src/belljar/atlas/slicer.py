"""Slices of a 3D atlas volume, by the two tilt models an alignment can be stated in.

    rotation  The slice is a plane through the stated position at the centre
              of the image, turned by a 3D rotation built from the three
              angles. The reference is interpolated between voxels.
    linear    The plane is ``z = position + column * tan(x_angle) +
              row * tan(y_angle)``, with the stated position at the corner of
              the image, and every pixel is taken from the nearest plane.
              Alignments made in the desktop app are stated in this model.

The same position and angles give another plane under each model, so an
alignment says which one its numbers are in:
:attr:`belljar.types.SliceAlignment.tilt_model`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from scipy.ndimage import map_coordinates
from scipy.spatial.transform import Rotation

if TYPE_CHECKING:
    from numpy.typing import NDArray


def slice_3d_volume(
    volume: NDArray,
    z_position: float,
    x_angle: float = 0.0,
    y_angle: float = 0.0,
    z_angle: float = 0.0,
    order: int = 1,
) -> NDArray:
    """Extract an oblique 2D slice from a 3D volume using full 3D rotation.

    Args:
        volume: 3D numpy array with shape (Z, Y, X).
        z_position: Position along the z-axis (AP position) for the slice center.
        x_angle: Tilt around the X axis in degrees.
        y_angle: Tilt around the Y axis in degrees.
        z_angle: In-plane rotation in degrees.
        order: Interpolation order. Use 0 for annotation volumes (nearest-neighbor
               preserves label integrity) and 1 for atlas images (linear interpolation
               eliminates aliasing).

    Returns:
        2D numpy array of the extracted slice.
    """
    z_dim, y_dim, x_dim = volume.shape
    center = np.array([z_position, y_dim / 2.0, x_dim / 2.0])

    # Create 2D coordinate grid centered at origin
    y_coords, x_coords = np.meshgrid(
        np.arange(y_dim, dtype=np.float64) - y_dim / 2.0,
        np.arange(x_dim, dtype=np.float64) - x_dim / 2.0,
        indexing="ij",
    )
    z_coords = np.zeros_like(y_coords)

    # Stack into (N, 3) array of [z, y, x] points
    points = np.stack(
        [z_coords.ravel(), y_coords.ravel(), x_coords.ravel()],
        axis=1,
    )

    # Apply 3D rotation
    rot = Rotation.from_euler("xyz", [x_angle, y_angle, z_angle], degrees=True)
    rotated_points = rot.apply(points)

    # Translate to volume coordinates
    sampling_coords = rotated_points + center

    # Clamp to volume bounds to avoid edge artifacts
    for dim_idx, dim_size in enumerate(volume.shape):
        sampling_coords[:, dim_idx] = np.clip(
            sampling_coords[:, dim_idx], 0, dim_size - 1
        )

    # Sample from volume
    slice_2d = map_coordinates(
        volume,
        sampling_coords.T,
        order=order,
        mode="constant",
        cval=0,
    ).reshape(y_dim, x_dim)

    return slice_2d


def slice_atlas_and_annotation(
    atlas: NDArray,
    annotation: NDArray,
    z_position: float,
    x_angle: float = 0.0,
    y_angle: float = 0.0,
    z_angle: float = 0.0,
) -> tuple[NDArray, NDArray]:
    """Slice both atlas and annotation volumes at the same position/angles.

    Uses linear interpolation for the atlas image and nearest-neighbor
    for the annotation volume to preserve label integrity. The atlas slice
    keeps the dtype of ``atlas``.

    Args:
        atlas: 3D atlas reference volume (uint8, see AtlasProvider.reference).
        annotation: 3D annotation volume (uint32 region IDs).
        z_position: AP position.
        x_angle: X tilt in degrees.
        y_angle: Y tilt in degrees.
        z_angle: In-plane rotation in degrees.

    Returns:
        Tuple of (atlas_slice, annotation_slice).
    """
    atlas_slice = slice_3d_volume(atlas, z_position, x_angle, y_angle, z_angle, order=1)

    annotation_slice = slice_3d_volume(
        annotation, z_position, x_angle, y_angle, z_angle, order=0
    ).astype(np.uint32)

    return atlas_slice, annotation_slice


def slice_3d_volume_linear(
    volume: NDArray,
    z_position: float,
    x_angle: float = 0.0,
    y_angle: float = 0.0,
) -> NDArray:
    """Extract a tilted slice from a 3D volume by the linear tilt model of the desktop app.

    The pixel at ``row`` and ``column`` is read at the depth
    ``z_position + column * tan(x_angle) + row * tan(y_angle)``, so the
    stated position is that of the first row and column, not of the centre
    of the image. The depth is rounded to the nearest plane, a half upwards,
    and nothing is interpolated: the slice holds voxels of the volume and no
    value in between. A pixel whose depth lies before the first plane or
    past the last one is 0.

    Only the voxels of the slice are read, so of a memory-mapped volume only
    the planes the slice crosses come off the disk.

    Args:
        volume: 3D array with the axes (depth, row, column).
        z_position: Depth of the slice at its first row and column.
        x_angle: Tilt along the columns in degrees.
        y_angle: Tilt along the rows in degrees.

    Returns:
        The slice, of shape (rows, columns) and of the dtype of ``volume``.
    """
    depth, height, width = volume.shape
    rows = np.arange(height)[:, np.newaxis]
    columns = np.arange(width)[np.newaxis, :]
    # The app holds the depths in single precision before it rounds them, and a depth that
    # falls on a half in single precision need not in double.
    depths = (
        z_position + columns * np.tan(np.deg2rad(x_angle)) + rows * np.tan(np.deg2rad(y_angle))
    ).astype(np.float32)
    inside = (depths >= 0) & (depths <= depth - 1)
    planes = np.floor(depths.astype(np.float64) + 0.5).astype(np.intp)

    slice_2d = np.zeros((height, width), dtype=volume.dtype)
    rows_inside, columns_inside = np.nonzero(inside)
    slice_2d[inside] = volume[planes[inside], rows_inside, columns_inside]
    return slice_2d


def slice_atlas_and_annotation_linear(
    atlas: NDArray,
    annotation: NDArray,
    z_position: float,
    x_angle: float = 0.0,
    y_angle: float = 0.0,
) -> tuple[NDArray, NDArray]:
    """Slice the atlas and the annotation along one plane of the linear tilt model.

    Both volumes are sampled at the nearest plane, as
    :func:`slice_3d_volume_linear` does it.

    Args:
        atlas: 3D atlas reference volume.
        annotation: 3D annotation volume on the same grid.
        z_position: AP position of the slice at its first row and column.
        x_angle: Tilt along the columns in degrees.
        y_angle: Tilt along the rows in degrees.

    Returns:
        The atlas slice, of the dtype of ``atlas``, and the annotation slice
        as uint32.
    """
    atlas_slice = slice_3d_volume_linear(atlas, z_position, x_angle, y_angle)
    annotation_slice = slice_3d_volume_linear(annotation, z_position, x_angle, y_angle)
    return atlas_slice, annotation_slice.astype(np.uint32)
