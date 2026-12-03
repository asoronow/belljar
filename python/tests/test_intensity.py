"""Tests for atlas reference intensity rescaling."""

from unittest.mock import MagicMock

import numpy as np
import pytest

from belljar.atlas.intensity import rescale_reference, rescale_slice
from belljar.atlas.provider import AtlasProvider
from belljar.atlas.slicer import slice_3d_volume, slice_atlas_and_annotation


@pytest.fixture
def uint16_volume() -> tuple[np.ndarray, np.ndarray]:
    """A uint16 volume with a spherical tissue region spanning [0, 27000]."""
    shape = (60, 50, 40)
    z, y, x = np.ogrid[: shape[0], : shape[1], : shape[2]]
    distance = np.sqrt((z - 30) ** 2 + (y - 25) ** 2 + (x - 20) ** 2)
    tissue = distance < 18
    volume = np.zeros(shape, dtype=np.uint16)
    volume[tissue] = (27000 * (1 - distance[tissue] / 18)).astype(np.uint16) + 1
    return volume, tissue


def _provider_for(volume: np.ndarray) -> AtlasProvider:
    atlas = MagicMock()
    atlas.reference = volume
    atlas.annotation = np.ones(volume.shape, dtype=np.uint32)
    atlas.resolution = (10.0, 10.0, 10.0)
    provider = AtlasProvider("test_atlas", reference_name="default")
    provider._atlas = atlas
    return provider


class TestRescaleReference:
    def test_uint16_tissue_keeps_gray_levels(self, uint16_volume) -> None:
        volume, tissue = uint16_volume

        rescaled = rescale_reference(volume)

        assert rescaled.dtype == np.uint8
        assert rescaled.shape == volume.shape
        assert not rescaled[~tissue].any()
        assert len(np.unique(rescaled[tissue])) >= 50

    def test_subsampled_percentiles_match_full(self, uint16_volume) -> None:
        volume, _ = uint16_volume

        full = rescale_reference(volume, sample_voxels=volume.size)
        sampled = rescale_reference(volume, sample_voxels=5_000)

        assert np.abs(full.astype(np.int16) - sampled.astype(np.int16)).max() <= 3


@pytest.fixture
def tissue_slice() -> np.ndarray:
    """An 8-bit slice with grey levels of 20 to 219 on tissue and zeros around it."""
    rng = np.random.default_rng(3)
    plane = np.zeros((80, 114), dtype=np.uint8)
    plane[10:70, 12:100] = rng.integers(20, 220, size=(60, 88), dtype=np.uint8)
    return plane


class TestRescaleSlice:
    def test_slice_is_stretched_by_its_own_percentiles_in_float32(self, tissue_slice) -> None:
        values = tissue_slice.astype(np.float32)
        low, high = np.percentile(values[values != 0], [1, 99])
        expected = np.clip((values - low) / (high - low + 1e-6) * 255, 0, 255).astype(np.uint8)

        rescaled = rescale_slice(tissue_slice)

        assert rescaled.dtype == np.uint8
        assert rescaled.shape == tissue_slice.shape
        np.testing.assert_array_equal(rescaled, expected)

    def test_percentiles_land_on_the_ends_of_the_range(self, tissue_slice) -> None:
        tissue = tissue_slice[tissue_slice != 0]
        low, high = np.percentile(tissue, [1, 99])

        rescaled = rescale_slice(tissue_slice)

        assert not rescaled[tissue_slice == 0].any()
        assert not rescaled[(tissue_slice != 0) & (tissue_slice <= low)].any()
        assert (rescaled[tissue_slice >= high] >= 254).all()
        assert rescaled.max() == 255
        assert len(np.unique(rescaled)) > 150

    def test_all_zero_slice_passes_through_as_zeros(self) -> None:
        rescaled = rescale_slice(np.zeros((8, 11), dtype=np.uint16))

        assert rescaled.dtype == np.uint8
        assert rescaled.shape == (8, 11)
        assert not rescaled.any()

    def test_each_slice_is_stretched_by_its_own_range(self, tissue_slice) -> None:
        dim = (tissue_slice // 4).astype(np.uint8)

        assert rescale_slice(dim).max() == 255
        assert np.abs(rescale_slice(dim).astype(int) - rescale_slice(tissue_slice)).max() <= 8

    def test_16_bit_slice_gives_the_same_image_as_its_8_bit_stretch_within_a_level(
        self, tissue_slice
    ) -> None:
        wide = tissue_slice.astype(np.uint16) * 257

        difference = rescale_slice(wide).astype(int) - rescale_slice(tissue_slice)

        assert np.abs(difference).max() <= 1

    def test_slice_given_is_left_as_it_was(self, tissue_slice) -> None:
        before = tissue_slice.copy()

        rescale_slice(tissue_slice)

        np.testing.assert_array_equal(tissue_slice, before)

    def test_slice_of_one_grey_level_has_no_range_to_stretch(self) -> None:
        plane = np.zeros((6, 6), dtype=np.uint8)
        plane[2:4, 2:4] = 90

        assert not rescale_slice(plane).any()


class TestProviderReference:
    def test_reference_is_rescaled_uint8(self, uint16_volume) -> None:
        volume, tissue = uint16_volume
        provider = _provider_for(volume)

        reference = provider.reference

        assert reference.dtype == np.uint8
        assert len(np.unique(reference[tissue])) >= 50
        assert provider.reference is reference

    def test_shape_and_ap_range_skip_rescaling(self, uint16_volume) -> None:
        volume, _ = uint16_volume
        provider = _provider_for(volume)

        assert provider.shape == volume.shape
        assert provider.ap_range == (0, volume.shape[0] - 1)
        assert "reference" not in provider.__dict__

    def test_mid_plane_slice_keeps_gray_levels(self, uint16_volume) -> None:
        volume, _ = uint16_volume
        provider = _provider_for(volume)
        mid = volume.shape[0] // 2

        atlas_slice, _ = slice_atlas_and_annotation(
            provider.reference, provider.annotation, mid
        )

        assert atlas_slice.dtype == np.uint8
        assert len(np.unique(atlas_slice)) >= 50

    def test_generation_memmap_and_provider_slice_identical(
        self, uint16_volume, tmp_path
    ) -> None:
        """Data generation slices a memmap copy of provider.reference."""
        volume, _ = uint16_volume
        provider = _provider_for(volume)
        reference = provider.reference
        mid = volume.shape[0] // 2

        memmap_path = tmp_path / "ref.dat"
        memmap = np.memmap(
            str(memmap_path), dtype=reference.dtype, mode="w+", shape=reference.shape
        )
        memmap[:] = reference[:]
        memmap.flush()
        shared = np.memmap(
            str(memmap_path), dtype=str(reference.dtype), mode="r", shape=reference.shape
        )

        generation_slice = slice_3d_volume(shared, mid, 0.0, 0.0, 0.0, order=1)
        provider_slice, _ = slice_atlas_and_annotation(reference, provider.annotation, mid)

        np.testing.assert_array_equal(generation_slice, provider_slice)
        assert len(np.unique(generation_slice)) >= 50
