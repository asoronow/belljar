"""Slices of the atlas for the window, and the one atlas the process keeps."""

from __future__ import annotations

import base64
import io
import threading
import time
from typing import TYPE_CHECKING, Any

import cv2
import numpy as np
import pytest
from PIL import Image

from belljar.atlas import factory
from belljar.atlas.file_provider import FileAtlasProvider
from belljar.atlas.provider import AtlasProvider
from belljar.atlas.section_slice import slice_for_alignment
from belljar.config import BelljarConfig
from belljar.types import SliceAlignment
from belljar.viewer import atlas_view
from belljar.viewer.atlas_view import AtlasView, SliceRequest, region_borders
from belljar.viewer.shared_atlas import SharedAtlas
from tests.atlas_source import ArrayAtlas

if TYPE_CHECKING:
    from numpy.typing import NDArray

STRUCTURES = {
    1: {"name": "Front", "acronym": "FRT", "id_path": "997/1"},
    2: {"name": "Back", "acronym": "BCK", "id_path": "997/2"},
    3: {"name": "Ball", "acronym": "BLL", "id_path": "997/3"},
}


def _image(encoded: str) -> Image.Image:
    return Image.open(io.BytesIO(base64.b64decode(encoded)))


def _pixels(encoded: str) -> NDArray[Any]:
    return np.array(_image(encoded))


@pytest.fixture
def atlas(synthetic_atlas: np.ndarray, synthetic_annotation: np.ndarray) -> ArrayAtlas:
    """The 100 x 60 x 50 atlas, with a margin of four voxels outside the brain."""
    annotation = synthetic_annotation.copy()
    annotation[:, :4] = annotation[:, -4:] = 0
    annotation[:, :, :4] = annotation[:, :, -4:] = 0
    return ArrayAtlas(synthetic_atlas, annotation, STRUCTURES)


@pytest.fixture
def view(atlas: ArrayAtlas) -> AtlasView:
    return AtlasView(atlas, BelljarConfig().atlas.cerebrum_parent_ids)


def _alignment(request: SliceRequest) -> SliceAlignment:
    return SliceAlignment(
        section_name="section",
        ap_position=request.ap,
        x_angle=request.angle_x,
        y_angle=request.angle_y,
        hemisphere=request.hemisphere,
        tilt_model=request.tilt_model,
    )


class TestRegionBorders:
    def test_border_is_set_on_the_upper_and_left_side_of_a_change(self) -> None:
        labels = np.array(
            [
                [1, 1, 2, 2],
                [1, 1, 2, 2],
                [3, 3, 3, 3],
            ]
        )

        assert region_borders(labels).astype(int).tolist() == [
            [0, 1, 0, 0],
            [1, 1, 1, 1],
            [0, 0, 0, 0],
        ]

    def test_one_region_has_no_border(self) -> None:
        assert not region_borders(np.full((5, 7), 9)).any()


class TestSlice:
    def test_slice_at_full_size_has_the_shape_of_a_coronal_plane(self, view: AtlasView) -> None:
        shown = view.slice(SliceRequest(ap=50, angle_x=0, angle_y=0))

        assert (shown["width"], shown["height"]) == (50, 60)
        assert shown["pixel_um"] == 10.0
        assert _pixels(shown["reference_png"]).shape == (60, 50)
        assert _pixels(shown["outlines_png"]).shape == (60, 50)

    def test_reference_is_8_bit_grey_and_the_outlines_one_bit(self, view: AtlasView) -> None:
        shown = view.slice(SliceRequest(ap=50, angle_x=0, angle_y=0))

        assert _image(shown["reference_png"]).mode == "L"
        assert _image(shown["outlines_png"]).mode == "1"

    @pytest.mark.parametrize(
        "request_",
        [
            SliceRequest(ap=50, angle_x=0, angle_y=0),
            SliceRequest(ap=41, angle_x=6.5, angle_y=-4),
            SliceRequest(ap=33.4, angle_x=3, angle_y=2, tilt_model="linear"),
            SliceRequest(ap=60, angle_x=-2, angle_y=5, hemisphere="L"),
        ],
    )
    def test_slice_is_the_one_the_align_step_cuts(
        self, view: AtlasView, atlas: ArrayAtlas, request_: SliceRequest
    ) -> None:
        aligned = slice_for_alignment(
            atlas, _alignment(request_), BelljarConfig().atlas.cerebrum_parent_ids
        )

        shown = view.slice(request_)

        assert np.array_equal(_pixels(shown["reference_png"]), aligned.reference)
        assert np.array_equal(_pixels(shown["outlines_png"]), region_borders(aligned.labels))

    def test_left_hemisphere_is_half_as_wide(self, view: AtlasView) -> None:
        shown = view.slice(SliceRequest(ap=50, angle_x=0, angle_y=0, hemisphere="L"))

        assert (shown["width"], shown["height"]) == (25, 60)

    def test_outlines_are_set_only_where_the_label_changes(
        self, view: AtlasView, atlas: ArrayAtlas
    ) -> None:
        request = SliceRequest(ap=45, angle_x=8, angle_y=3)
        labels = slice_for_alignment(atlas, _alignment(request)).labels

        outlines = _pixels(view.slice(request)["outlines_png"])

        assert outlines.any()
        changes_right = np.zeros(labels.shape, dtype=bool)
        changes_right[:, :-1] = labels[:, :-1] != labels[:, 1:]
        changes_below = np.zeros(labels.shape, dtype=bool)
        changes_below[:-1] = labels[:-1] != labels[1:]
        assert np.array_equal(outlines, changes_right | changes_below)
        assert len(np.unique(labels)) > 2

    def test_slice_over_the_size_asked_is_shown_smaller(
        self, view: AtlasView, atlas: ArrayAtlas
    ) -> None:
        request = SliceRequest(ap=45, angle_x=8, angle_y=3, max_size=30)
        aligned = slice_for_alignment(atlas, _alignment(request))

        shown = view.slice(request)

        assert (shown["width"], shown["height"]) == (25, 30)
        assert shown["pixel_um"] == 20.0
        nearest = aligned.labels[1::2, 1::2]
        assert np.array_equal(_pixels(shown["outlines_png"]), region_borders(nearest))
        averaged = cv2.resize(aligned.reference, (25, 30), interpolation=cv2.INTER_AREA)
        assert np.array_equal(_pixels(shown["reference_png"]), averaged)

    def test_longer_side_is_the_one_held_to_the_size(self, view: AtlasView) -> None:
        shown = view.slice(SliceRequest(ap=50, angle_x=0, angle_y=0, max_size=45))

        assert (shown["width"], shown["height"]) == (38, 45)
        assert shown["pixel_um"] == pytest.approx(10.0 * 50 / 38)

    def test_slice_is_never_shown_larger_than_it_is(self, view: AtlasView) -> None:
        shown = view.slice(SliceRequest(ap=50, angle_x=0, angle_y=0, max_size=4000))

        assert (shown["width"], shown["height"]) == (50, 60)

    def test_position_outside_the_atlas_is_refused(self, view: AtlasView) -> None:
        with pytest.raises(ValueError, match="outside the atlas"):
            view.slice(SliceRequest(ap=100, angle_x=0, angle_y=0))


class TestRegionAt:
    def test_names_the_structure_under_a_pixel(self, view: AtlasView) -> None:
        request = SliceRequest(ap=40, angle_x=0, angle_y=0)

        assert view.region_at(request, 25, 30) == {"id": 3, "acronym": "BLL", "name": "Ball"}
        assert view.region_at(request, 6, 6) == {"id": 1, "acronym": "FRT", "name": "Front"}

    def test_pixel_outside_the_brain_has_the_id_0_and_no_name(self, view: AtlasView) -> None:
        request = SliceRequest(ap=40, angle_x=0, angle_y=0)

        assert view.region_at(request, 1, 30) == {"id": 0, "acronym": None, "name": None}

    def test_pixel_of_a_smaller_slice_is_the_voxel_it_was_taken_from(
        self, view: AtlasView, atlas: ArrayAtlas
    ) -> None:
        request = SliceRequest(ap=45, angle_x=8, angle_y=3, max_size=30)
        labels = slice_for_alignment(atlas, _alignment(request)).labels

        found = [[view.region_at(request, x, y)["id"] for x in range(25)] for y in range(30)]

        assert found == labels[1::2, 1::2].tolist()

    @pytest.mark.parametrize(("x", "y"), [(-1, 0), (0, -1), (50, 0), (0, 60)])
    def test_pixel_outside_the_slice_is_refused(self, view: AtlasView, x: int, y: int) -> None:
        with pytest.raises(ValueError, match="outside the slice"):
            view.region_at(SliceRequest(ap=40, angle_x=0, angle_y=0), x, y)

    def test_slice_on_screen_is_not_cut_again(
        self, view: AtlasView, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        cuts: list[float] = []

        def counted(atlas: Any, alignment: SliceAlignment, *rest: Any) -> Any:
            cuts.append(alignment.ap_position)
            return slice_for_alignment(atlas, alignment, *rest)

        monkeypatch.setattr(atlas_view, "slice_for_alignment", counted)
        request = SliceRequest(ap=40, angle_x=2, angle_y=0)

        view.slice(request)
        view.region_at(request, 3, 3)
        view.region_at(SliceRequest(ap=40, angle_x=2, angle_y=0, max_size=20), 3, 3)
        view.slice(SliceRequest(ap=41, angle_x=2, angle_y=0))

        assert cuts == [40, 41]


class _SlowAtlas(ArrayAtlas):
    """An atlas whose annotation takes a while to load, and counts how often it was."""

    def __init__(self, *args: Any) -> None:
        super().__init__(*args)
        self.loads = 0
        self.loading = threading.Event()
        self._loaded: NDArray[Any] | None = None

    @property
    def annotation(self) -> NDArray[Any]:
        if self._loaded is None:
            self.loads += 1
            self.loading.set()
            time.sleep(0.2)
            self._loaded = self._annotation
        return self._loaded


class TestSharedAtlas:
    def test_same_provider_is_handed_out_while_the_atlas_settings_stay(
        self, monkeypatch: pytest.MonkeyPatch, atlas: ArrayAtlas
    ) -> None:
        made: list[BelljarConfig] = []
        monkeypatch.setattr(
            factory, "create_atlas_provider", lambda config: made.append(config) or atlas
        )
        shared = SharedAtlas()
        config = BelljarConfig()

        first = shared.provider(config)
        second = shared.provider(config.model_copy(deep=True))
        third = shared.provider(
            config.model_copy(
                update={"align": config.align.model_copy(update={"torch_threads": 2})}
            )
        )

        assert first is second is third
        assert len(made) == 1

    def test_other_atlas_settings_make_another_provider(
        self, monkeypatch: pytest.MonkeyPatch, synthetic_atlas: Any, synthetic_annotation: Any
    ) -> None:
        monkeypatch.setattr(
            factory,
            "create_atlas_provider",
            lambda config: ArrayAtlas(synthetic_atlas, synthetic_annotation, STRUCTURES),
        )
        shared = SharedAtlas()
        config = BelljarConfig()
        other = config.model_copy(
            update={"atlas": config.atlas.model_copy(update={"reference_name": "other"})}
        )

        first = shared.provider(config)

        assert shared.provider(other) is not first
        assert shared.provider(other) is shared.provider(other)

    def test_provider_keeps_its_class_and_what_it_serves(self, tmp_path: Any) -> None:
        provider = SharedAtlas().provider(BelljarConfig(home_dir=tmp_path))

        assert isinstance(provider, FileAtlasProvider)
        assert type(provider).__name__ == "FileAtlasProvider"
        assert provider.structure_map[0]["acronym"] == "LIW"

    def test_provider_that_keeps_what_it_loaded_goes_on_keeping_it(
        self, monkeypatch: pytest.MonkeyPatch, structured_provider: Any
    ) -> None:
        monkeypatch.setattr(factory, "create_atlas_provider", lambda config: structured_provider)

        provider = SharedAtlas().provider(BelljarConfig())

        assert isinstance(provider, AtlasProvider)
        assert provider.reference is provider.reference
        assert provider.reference.dtype == np.uint8
        assert provider.annotation.shape == provider.shape == (100, 64, 64)
        assert provider.structure_map[3]["acronym"] == "DSC"

    def test_volumes_asked_for_by_two_threads_at_once_are_loaded_once(
        self, monkeypatch: pytest.MonkeyPatch, synthetic_atlas: Any, synthetic_annotation: Any
    ) -> None:
        slow = _SlowAtlas(synthetic_atlas, synthetic_annotation, STRUCTURES)
        monkeypatch.setattr(factory, "create_atlas_provider", lambda config: slow)
        provider = SharedAtlas().provider(BelljarConfig())
        read: list[Any] = []
        first = threading.Thread(target=lambda: read.append(provider.annotation))
        second = threading.Thread(target=lambda: read.append(provider.get_hemisphere("L")[1]))

        first.start()
        assert slow.loading.wait(5)
        second.start()
        first.join(5)
        second.join(5)

        assert slow.loads == 1
        assert read[0] is synthetic_annotation
        assert read[1].base is synthetic_annotation
