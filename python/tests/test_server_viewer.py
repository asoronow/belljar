"""The viewer methods of the JSON-RPC server, and the thread that computes them."""

from __future__ import annotations

import base64
import io
import json
import threading
import time
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest
import tifffile
from PIL import Image

from belljar import server as server_module
from belljar.atlas import factory
from belljar.atlas.intensity import rescale_slice
from belljar.atlas.painted_reference import paint_reference
from belljar.atlas.section_slice import slice_for_alignment
from belljar.config import BelljarConfig
from belljar.io.project import Project
from belljar.pipeline.align import AlignStep
from belljar.server import BelljarServer
from belljar.types import SliceAlignment, StepResult
from belljar.viewer import tiles
from tests.atlas_source import ArrayAtlas, BrainGlobe
from tests.server_client import TIME_LIMIT, Client, HeldJob

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator
    from pathlib import Path

    from numpy.typing import NDArray

INVALID_REQUEST = -32600
INVALID_PARAMS = -32602
INTERNAL_ERROR = -32603
CANCELLED = {"code": -32800, "message": "Request cancelled"}

STRUCTURES = {
    1: {"name": "Front", "acronym": "FRT", "id_path": "997/1"},
    2: {"name": "Back", "acronym": "BCK", "id_path": "997/2"},
    3: {"name": "Ball", "acronym": "BLL", "id_path": "997/3"},
}


class CountingAtlas(ArrayAtlas):
    """An atlas that counts how often its annotation was loaded, which takes a moment.

    Attributes:
        loads: How often the annotation was loaded.
        loading: Set once a thread is loading it.
        made: The settings the server asked the factory for this atlas under.
    """

    def __init__(self, *args: Any) -> None:
        super().__init__(*args)
        self.loads = 0
        self.loading = threading.Event()
        self.made: list[BelljarConfig] = []
        self._loaded: NDArray[Any] | None = None

    @property
    def annotation(self) -> NDArray[Any]:
        if self._loaded is None:
            self.loads += 1
            self.loading.set()
            time.sleep(0.2)
            self._loaded = self._annotation
        return self._loaded


class StuckAtlas(ArrayAtlas):
    """An atlas whose annotation is not loaded until the test lets it be.

    Attributes:
        loading: Set once a thread is loading the annotation.
        release: Set by the test to let the load finish.
        loaded: Whether it finished.
    """

    def __init__(self) -> None:
        reference = np.full((4, 6, 8), 90, dtype=np.uint8)
        super().__init__(reference, np.ones((4, 6, 8), dtype=np.uint32), STRUCTURES)
        self.loading = threading.Event()
        self.release = threading.Event()
        self.loaded = False

    @property
    def annotation(self) -> NDArray[Any]:
        if not self.loaded:
            self.loading.set()
            assert self.release.wait(TIME_LIMIT), "the test never let the atlas load"
            self.loaded = True
        return self._annotation


def _wait_until(reached: Callable[[], object]) -> None:
    deadline = time.monotonic() + TIME_LIMIT
    while not reached():
        assert time.monotonic() < deadline, "what the test waits for never came"
        time.sleep(0.01)


class HeldView:
    """A viewer method whose first request is held until the test releases it.

    Attributes:
        held: Set once the first request is being computed.
        release: Set by the test to let it go on.
        computed: The params of the requests that were computed, in order.
    """

    def __init__(self) -> None:
        self.held = threading.Event()
        self.release = threading.Event()
        self.computed: list[Any] = []

    def accept(self, params: Any) -> Any:
        def run() -> Any:
            if not self.computed:
                self.held.set()
                assert self.release.wait(TIME_LIMIT), "the test never released the request"
            self.computed.append(params)
            return params

        return run

    def wait_until_held(self) -> None:
        assert self.held.wait(TIME_LIMIT), "the request was not taken up"


@pytest.fixture
def atlas(
    monkeypatch: pytest.MonkeyPatch, synthetic_atlas: np.ndarray, synthetic_annotation: np.ndarray
) -> CountingAtlas:
    """The atlas the server makes, and how many of them it made in ``made``."""
    atlas = CountingAtlas(synthetic_atlas, synthetic_annotation, STRUCTURES)
    monkeypatch.setattr(
        factory, "create_atlas_provider", lambda config: atlas.made.append(config) or atlas
    )
    return atlas


@pytest.fixture
def server(tmp_path: Path) -> BelljarServer:
    return BelljarServer(BelljarConfig(home_dir=tmp_path / "home"))


@pytest.fixture
def client(server: BelljarServer) -> Iterator[Client]:
    with Client(server) as client:
        yield client


@pytest.fixture
def images(tmp_path: Path) -> Path:
    folder = tmp_path / "raw"
    folder.mkdir()
    rng = np.random.default_rng(0)
    for name in ("s1", "s2", "s3"):
        tifffile.imwrite(folder / f"{name}.tif", rng.integers(1, 4000, (40, 60), dtype=np.uint16))
    return folder


@pytest.fixture
def folder(tmp_path: Path, images: Path) -> Path:
    Project.create(tmp_path / "project", images)
    return tmp_path / "project"


def _pixels(encoded: str) -> NDArray[Any]:
    return np.array(Image.open(io.BytesIO(base64.b64decode(encoded))))


class TestViewerThread:
    def test_request_is_answered_while_a_job_runs(self, server: BelljarServer) -> None:
        job = HeldJob()
        server.register_job("test.job", job.accept)
        server.register_view("test.view", lambda params: lambda: {"seen": params})
        with Client(server) as client:
            job_id = client.request("test.job")
            job.wait_until_held()

            answer = client.call("test.view", {"n": 1})

            assert answer["result"] == {"seen": {"n": 1}}
            assert not job.finished
            job.release.set()
            assert client.response()["id"] == job_id

    def test_control_methods_are_answered_while_a_request_is_computed(
        self, server: BelljarServer
    ) -> None:
        view = HeldView()
        server.register_view("test.view", view.accept)
        with Client(server) as client:
            view_id = client.request("test.view", {"n": 1})
            view.wait_until_held()

            assert client.call("ping")["result"] == "pong"

            view.release.set()
            assert client.response() == {"jsonrpc": "2.0", "result": {"n": 1}, "id": view_id}

    def test_newer_request_takes_the_place_of_the_one_that_waits(
        self, server: BelljarServer
    ) -> None:
        view = HeldView()
        server.register_view("test.view", view.accept)
        with Client(server) as client:
            first = client.request("test.view", {"n": 1})
            view.wait_until_held()
            second = client.request("test.view", {"n": 2})
            third = client.request("test.view", {"n": 3})

            assert client.response() == {"jsonrpc": "2.0", "error": CANCELLED, "id": second}
            fourth = client.request("test.view", {"n": 4})
            assert client.response() == {"jsonrpc": "2.0", "error": CANCELLED, "id": third}

            view.release.set()
            assert client.response() == {"jsonrpc": "2.0", "result": {"n": 1}, "id": first}
            assert client.response() == {"jsonrpc": "2.0", "result": {"n": 4}, "id": fourth}
        assert view.computed == [{"n": 1}, {"n": 4}]

    def test_request_of_another_method_keeps_its_place(self, server: BelljarServer) -> None:
        view = HeldView()
        server.register_view("test.view", view.accept)
        server.register_view("test.other", lambda params: lambda: "other")
        with Client(server) as client:
            first = client.request("test.view", {"n": 1})
            view.wait_until_held()
            second = client.request("test.view", {"n": 2})
            other = client.request("test.other")
            third = client.request("test.view", {"n": 3})

            assert client.response() == {"jsonrpc": "2.0", "error": CANCELLED, "id": second}
            view.release.set()
            assert [client.response()["id"] for _ in range(3)] == [first, other, third]

    def test_shutdown_cancels_the_request_that_waits_and_the_one_being_computed(
        self, server: BelljarServer
    ) -> None:
        view = HeldView()
        server.register_view("test.view", view.accept)
        client = Client(server)
        with client:
            first = client.request("test.view", {"n": 1})
            view.wait_until_held()
            second = client.request("test.view", {"n": 2})
            shutdown = client.request("shutdown")

            assert client.response() == {"jsonrpc": "2.0", "result": None, "id": shutdown}
            assert client.response() == {"jsonrpc": "2.0", "error": CANCELLED, "id": second}
            assert client.response() == {"jsonrpc": "2.0", "error": CANCELLED, "id": first}
        view.release.set()
        _wait_until(lambda: view.computed == [{"n": 1}])
        client.assert_nothing_more_was_written()

    def test_end_of_input_does_not_wait_for_an_atlas_that_is_being_loaded(
        self, server: BelljarServer, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        stuck = StuckAtlas()
        monkeypatch.setattr(factory, "create_atlas_provider", lambda config: stuck)
        client = Client(server)
        with client:
            request_id = client.request("view.atlas_slice", {"ap": 1, "angle_x": 0, "angle_y": 0})
            assert stuck.loading.wait(TIME_LIMIT)
            client.end_input()

            assert client.response() == {"jsonrpc": "2.0", "error": CANCELLED, "id": request_id}
        stuck.release.set()
        _wait_until(lambda: stuck.loaded)
        client.assert_nothing_more_was_written()

    def test_request_that_finished_before_the_stop_is_answered_once(
        self, server: BelljarServer
    ) -> None:
        server.register_view("test.view", lambda params: lambda: params)
        client = Client(server)
        with client:
            assert client.call("test.view", {"n": 1})["result"] == {"n": 1}
        client.assert_nothing_more_was_written()

    def test_request_put_after_the_slots_closed_is_handed_back(self) -> None:
        slots = server_module._ViewSlots()
        waiting = server_module._View(1, "test.view", lambda: None)
        late = server_module._View(2, "test.view", lambda: None)
        slots.put(waiting)

        assert slots.close() == [waiting]
        assert slots.put(late) is late
        assert slots.take() is None

    def test_request_without_an_id_is_not_computed(self, server: BelljarServer) -> None:
        computed: list[Any] = []
        server.register_view("test.view", lambda params: lambda: computed.append(params))
        with Client(server) as client:
            client.notify("test.view", {"n": 1})

            answer = client.response()

            assert answer["id"] is None
            assert answer["error"]["code"] == INVALID_REQUEST
            assert "test.view" in answer["error"]["message"]
            assert client.call("ping")["result"] == "pong"
        assert computed == []

    def test_request_that_fails_is_answered_and_the_next_one_computed(
        self, server: BelljarServer
    ) -> None:
        def accept(params: Any) -> Any:
            def run() -> Any:
                if params["fail"]:
                    raise RuntimeError("no such plane")
                return "fine"

            return run

        server.register_view("test.view", accept)
        with Client(server) as client:
            failed = client.call("test.view", {"fail": True})
            answered = client.call("test.view", {"fail": False})

        assert failed["error"]["code"] == INTERNAL_ERROR
        assert failed["error"]["message"] == "no such plane"
        assert answered["result"] == "fine"

    def test_params_are_checked_when_the_request_is_read(self, server: BelljarServer) -> None:
        view = HeldView()
        server.register_view("test.view", view.accept)
        with Client(server) as client:
            client.request("test.view", {"n": 1})
            view.wait_until_held()

            refused = client.call("view.atlas_slice", {"ap": "front"})

            assert refused["error"]["code"] == INVALID_PARAMS
            view.release.set()
            client.response()

    def test_name_of_a_viewer_method_is_taken(self, server: BelljarServer) -> None:
        with pytest.raises(ValueError, match="view.atlas_slice"):
            server.register_control("view.atlas_slice", lambda params: None)
        with pytest.raises(ValueError, match="ping"):
            server.register_view("ping", lambda params: lambda: None)


class TestAtlasSlice:
    def test_slice_is_the_one_the_align_step_cuts(
        self, client: Client, atlas: CountingAtlas
    ) -> None:
        answer = client.call("view.atlas_slice", {"ap": 41, "angle_x": 6.5, "angle_y": -4})

        aligned = slice_for_alignment(
            atlas,
            SliceAlignment(section_name="s", ap_position=41, x_angle=6.5, y_angle=-4),
            BelljarConfig().atlas.cerebrum_parent_ids,
        )
        shown = answer["result"]
        assert sorted(shown) == ["height", "outlines_png", "pixel_um", "reference_png", "width"]
        assert (shown["width"], shown["height"], shown["pixel_um"]) == (50, 60, 10.0)
        assert np.array_equal(_pixels(shown["reference_png"]), aligned.reference)

    def test_every_param_but_the_plane_is_optional(
        self, client: Client, atlas: CountingAtlas
    ) -> None:
        answer = client.call(
            "view.atlas_slice",
            {
                "ap": 33.4,
                "angle_x": 3,
                "angle_y": 2,
                "hemisphere": "L",
                "tilt_model": "linear",
                "max_size": 30,
            },
        )

        shown = answer["result"]
        assert (shown["width"], shown["height"]) == (12, 30)
        assert shown["pixel_um"] == pytest.approx(10.0 * 25 / 12)

    def test_whole_brain_is_shown_unless_a_half_is_asked_for(
        self, client: Client, atlas: CountingAtlas
    ) -> None:
        plane = {"ap": 50, "angle_x": 0, "angle_y": 0}

        whole = client.call("view.atlas_slice", plane)
        halves = [
            client.call("view.atlas_slice", {**plane, "hemisphere": side}) for side in ("L", "R")
        ]

        assert whole["result"]["width"] == 50
        assert [half["result"]["width"] for half in halves] == [25, 25]

    def test_no_project_is_read_for_a_slice(
        self, client: Client, atlas: CountingAtlas, folder: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        opened: list[Any] = []
        monkeypatch.setattr(Project, "open", lambda *args: opened.append(args))

        answer = client.call("view.atlas_slice", {"ap": 50, "angle_x": 0, "angle_y": 0})

        assert answer["result"]["width"] == 50
        assert opened == []

    @pytest.mark.parametrize(
        "params",
        [
            {"angle_x": 0, "angle_y": 0},
            {"ap": 50, "angle_x": 0},
            {"ap": 50, "angle_x": 0, "angle_y": 0, "hemisphere": "X"},
            {"ap": 50, "angle_x": 0, "angle_y": 0, "hemisphere": None},
            {"ap": 50, "angle_x": 0, "angle_y": 0, "max_size": 0},
            {"ap": 50, "angle_x": 0, "angle_y": 0, "folder": "/project"},
            {"ap": 50, "angle_x": 0, "angle_y": 0, "zoom": 2},
        ],
    )
    def test_params_that_do_not_fit_are_refused(
        self, client: Client, atlas: CountingAtlas, params: dict[str, Any]
    ) -> None:
        answer = client.call("view.atlas_slice", params)

        assert answer["error"]["code"] == INVALID_PARAMS
        assert atlas.loads == 0

    def test_slice_of_an_atlas_without_a_reference_volume_is_painted_from_its_labels(
        self,
        client: Client,
        monkeypatch: pytest.MonkeyPatch,
        synthetic_atlas: np.ndarray,
        synthetic_annotation: np.ndarray,
    ) -> None:
        painted = ArrayAtlas(synthetic_atlas, synthetic_annotation, STRUCTURES, "painted")
        assert painted.paints_reference
        monkeypatch.setattr(factory, "create_atlas_provider", lambda config: painted)

        answer = client.call("view.atlas_slice", {"ap": 41, "angle_x": 0, "angle_y": 0})

        aligned = slice_for_alignment(
            painted,
            SliceAlignment(section_name="s", ap_position=41, x_angle=0, y_angle=0),
            BelljarConfig().atlas.cerebrum_parent_ids,
        )
        shown = answer["result"]
        labels = synthetic_annotation[41]
        assert np.array_equal(
            aligned.reference, rescale_slice(paint_reference(labels, painted.structure_map, 10.0))
        )
        assert np.array_equal(_pixels(shown["reference_png"]), aligned.reference)
        assert _pixels(shown["reference_png"]).any()
        named = client.call(
            "view.region_at", {"ap": 41, "angle_x": 0, "angle_y": 0, "x": 25, "y": 30}
        )
        assert named["result"]["id"] == int(labels[30, 25])

    def test_brainglobe_atlas_that_is_not_on_this_machine_is_named_and_not_downloaded(
        self, server: BelljarServer, brainglobe: BrainGlobe
    ) -> None:
        server.config = server.config.with_age_range("p4_6")

        with Client(server) as client:
            answer = client.call("view.atlas_slice", {"ap": 1, "angle_x": 0, "angle_y": 0})

        assert answer["error"]["code"] == INTERNAL_ERROR
        data = answer["error"]["data"]
        assert data["type"] == "AtlasUnavailableError"
        assert answer["error"]["message"] == (
            "The atlas for brains of P4 to P6 is not ready on this machine."
        )
        assert (data["reason"], data["age_range"]) == ("atlas_missing", "p4_6")
        assert data["atlas_name"] == "demba_allen_seg_dev_mouse_p4_20um"
        assert data["detail"] == (
            "The atlas demba_allen_seg_dev_mouse_p4_20um is not on this machine, and nothing "
            "is downloaded with fetching off. Run belljar atlas fetch --age-range p4_6 to "
            "download it."
        )
        assert brainglobe.loaded == [] and brainglobe.downloaded == []

    def test_plane_outside_the_atlas_is_refused(self, client: Client, atlas: CountingAtlas) -> None:
        answer = client.call("view.atlas_slice", {"ap": 400, "angle_x": 0, "angle_y": 0})

        assert answer["error"]["code"] == INVALID_PARAMS
        assert "outside the atlas" in answer["error"]["message"]

    def test_atlas_that_cannot_be_loaded_is_an_error_of_the_server(
        self, client: Client, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        class Broken(ArrayAtlas):
            @property
            def annotation(self) -> Any:
                raise ValueError("the annotation file is damaged")

        broken = Broken(np.zeros((2, 2, 2), np.uint8), np.zeros((2, 2, 2), np.uint32), {})
        monkeypatch.setattr(factory, "create_atlas_provider", lambda config: broken)

        answer = client.call("view.atlas_slice", {"ap": 1, "angle_x": 0, "angle_y": 0})

        assert answer["error"]["code"] == INTERNAL_ERROR
        assert answer["error"]["message"] == "the annotation file is damaged"


class TestRegionAt:
    def test_names_the_structure_under_a_pixel(self, client: Client, atlas: CountingAtlas) -> None:
        plane = {"ap": 40, "angle_x": 0, "angle_y": 0}

        ball = client.call("view.region_at", {**plane, "x": 25, "y": 30})
        front = client.call("view.region_at", {**plane, "x": 2, "y": 2})

        assert ball["result"] == {"id": 3, "acronym": "BLL", "name": "Ball"}
        assert front["result"] == {"id": 1, "acronym": "FRT", "name": "Front"}

    def test_pixel_is_one_of_the_slice_as_shown(self, client: Client, atlas: CountingAtlas) -> None:
        plane = {"ap": 40, "angle_x": 0, "angle_y": 0, "max_size": 30}

        ball = client.call("view.region_at", {**plane, "x": 12, "y": 15})
        outside = client.call("view.region_at", {**plane, "x": 25, "y": 15})

        assert ball["result"]["id"] == 3
        assert outside["error"]["code"] == INVALID_PARAMS
        assert "outside the slice" in outside["error"]["message"]

    def test_point_is_required(self, client: Client, atlas: CountingAtlas) -> None:
        answer = client.call("view.region_at", {"ap": 40, "angle_x": 0, "angle_y": 0, "x": 1})

        assert answer["error"]["code"] == INVALID_PARAMS


class TestOneAtlas:
    def test_viewer_and_pipeline_job_that_ask_at_once_load_the_atlas_once(
        self, client: Client, atlas: CountingAtlas, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        read: list[Any] = []

        def run(step: AlignStep, progress: object, params: object) -> StepResult:
            read.append(step.atlas_provider)
            read.append(step.atlas_provider.annotation)
            return StepResult(success=True)

        monkeypatch.setattr(AlignStep, "run", run)
        (tmp_path / "in").mkdir()

        job = client.request(
            "pipeline.align",
            {
                "input_dir": str(tmp_path / "in"),
                "output_dir": str(tmp_path / "out"),
                "alignments": [],
            },
        )
        assert atlas.loading.wait(TIME_LIMIT)
        view = client.request("view.atlas_slice", {"ap": 50, "angle_x": 0, "angle_y": 0})
        answers = {answer["id"]: answer for answer in (client.response(), client.response())}

        assert answers[job]["result"]["success"] is True
        assert answers[view]["result"]["width"] == 50
        assert atlas.loads == 1
        assert len(atlas.made) == 1
        assert read[0] is atlas

    def test_job_that_waits_for_the_atlas_the_viewer_loads_can_be_cancelled(
        self, server: BelljarServer, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        stuck = StuckAtlas()
        monkeypatch.setattr(factory, "create_atlas_provider", lambda config: stuck)
        started = threading.Event()

        def run(step: AlignStep, progress: object, params: object) -> StepResult:
            started.set()
            assert step.atlas_provider.annotation is not None
            return StepResult(success=True)

        monkeypatch.setattr(AlignStep, "run", run)
        (tmp_path / "in").mkdir()
        with Client(server) as client:
            view = client.request("view.atlas_slice", {"ap": 1, "angle_x": 0, "angle_y": 0})
            assert stuck.loading.wait(TIME_LIMIT)
            job = client.request(
                "pipeline.align",
                {
                    "input_dir": str(tmp_path / "in"),
                    "output_dir": str(tmp_path / "out"),
                    "alignments": [],
                },
            )
            assert started.wait(TIME_LIMIT)

            assert client.call("cancel", {"id": job})["result"] == {"cancelled": True}
            assert client.response() == {"jsonrpc": "2.0", "error": CANCELLED, "id": job}

            assert not stuck.loaded
            stuck.release.set()
            assert client.response()["id"] == view

    def test_request_that_waits_through_a_change_of_settings_reads_the_new_atlas(
        self, server: BelljarServer, atlas: CountingAtlas
    ) -> None:
        view = HeldView()
        server.register_view("test.view", view.accept)
        with Client(server) as client:
            client.request("test.view")
            view.wait_until_held()
            waiting = client.request("view.atlas_slice", {"ap": 50, "angle_x": 0, "angle_y": 0})
            changed = client.call("config.set", {"atlas": {"cerebrum_parent_ids": ["1"]}})
            view.release.set()
            client.response()

            assert client.response()["id"] == waiting
        assert changed["result"]["atlas"]["cerebrum_parent_ids"] == ["1"]
        assert [config.atlas.cerebrum_parent_ids for config in atlas.made] == [["1"]]

    def test_atlas_is_kept_when_other_settings_change(
        self, client: Client, atlas: CountingAtlas
    ) -> None:
        plane = {"ap": 50, "angle_x": 0, "angle_y": 0}
        client.call("view.atlas_slice", plane)

        client.call("config.set", {"align": {"torch_threads": 2}})
        client.call("view.atlas_slice", plane)

        assert atlas.loads == 1
        assert len(atlas.made) == 1


class TestTilesStatus:
    def test_every_section_is_told_of_in_the_order_of_the_project(
        self, client: Client, folder: Path, images: Path
    ) -> None:
        client.call("view.build_tiles", {"folder": str(folder), "sections": ["s1", "s2"]})
        tifffile.imwrite(images / "s2.tif", np.ones((40, 61), dtype=np.uint16))

        answer = client.call("view.tiles_status", {"folder": str(folder)})

        assert answer["result"] == {
            "sections": [
                {"section": "s1", "tiles": "current", "detection_tiles": None},
                {"section": "s2", "tiles": "stale", "detection_tiles": None},
                {"section": "s3", "tiles": "none", "detection_tiles": None},
            ]
        }

    def test_sections_named_are_told_of_and_no_other(self, client: Client, folder: Path) -> None:
        answer = client.call("view.tiles_status", {"folder": str(folder), "sections": ["s3"]})

        assert answer["result"] == {
            "sections": [{"section": "s3", "tiles": "none", "detection_tiles": None}]
        }

    def test_it_is_answered_while_a_job_runs(
        self, server: BelljarServer, client: Client, folder: Path
    ) -> None:
        job = HeldJob()
        server.register_job("test.job", job.accept)
        job_id = client.request("test.job")
        job.wait_until_held()

        answer = client.call("view.tiles_status", {"folder": str(folder)})
        job.release.set()

        assert len(answer["result"]["sections"]) == 3
        assert client.response()["id"] == job_id

    @pytest.mark.parametrize(
        "params",
        [{"sections": ["nowhere"]}, {"folder": "relative"}, {"sections": "s1"}, {"more": 1}],
    )
    def test_params_that_do_not_fit_are_refused(
        self, client: Client, folder: Path, params: dict[str, Any]
    ) -> None:
        answer = client.call("view.tiles_status", {"folder": str(folder), **params})

        assert answer["error"]["code"] == INVALID_PARAMS

    def test_folder_that_holds_no_project_is_refused(self, client: Client, tmp_path: Path) -> None:
        answer = client.call("view.tiles_status", {"folder": str(tmp_path / "nowhere")})

        assert answer["error"]["code"] == INVALID_PARAMS


class TestBuildTiles:
    def test_tiles_of_every_section_are_built_with_a_notification_before_each(
        self, client: Client, folder: Path
    ) -> None:
        request_id = client.request("view.build_tiles", {"folder": str(folder)})

        answer = client.response()

        assert answer["result"] == {"built": ["s1", "s2", "s3"], "current": [], "failed": []}
        sent = client.progress(request_id)
        assert [(note["current"], note["total"], note["section"]) for note in sent] == [
            (0, 3, "s1"),
            (1, 3, "s2"),
            (2, 3, "s3"),
            (3, 3, None),
        ]
        for stem in ("s1", "s2", "s3"):
            meta = json.loads((folder / "tiles" / stem / "meta.json").read_text())
            assert (meta["width"], meta["height"], meta["channels"]) == (60, 40, 1)
            assert (folder / "tiles" / stem / "0" / "0" / "0_0.png").is_file()

    def test_sections_named_are_built_and_current_ones_passed_over(
        self, client: Client, folder: Path
    ) -> None:
        first = client.call("view.build_tiles", {"folder": str(folder), "sections": ["s2"]})
        second = client.call("view.build_tiles", {"folder": str(folder)})

        assert first["result"] == {"built": ["s2"], "current": [], "failed": []}
        assert second["result"] == {"built": ["s1", "s3"], "current": ["s2"], "failed": []}

    def test_project_made_without_a_tiles_folder_gets_one(
        self, client: Client, folder: Path
    ) -> None:
        (folder / "tiles").rmdir()

        opened = client.call("project.open", {"folder": str(folder)})
        answer = client.call("view.build_tiles", {"folder": str(folder), "sections": ["s1"]})

        assert opened["result"]["name"] == "project"
        assert answer["result"]["built"] == ["s1"]

    def test_cancelled_build_keeps_the_sections_it_finished(
        self, server: BelljarServer, folder: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        held = threading.Event()
        release = threading.Event()
        build_section = tiles.build_section

        def hold_second(target: Path, *args: Any) -> Any:
            built = build_section(target, *args)
            if target.name == "s2":
                held.set()
                assert release.wait(TIME_LIMIT)
            return built

        monkeypatch.setattr(tiles, "build_section", hold_second)
        with Client(server) as client:
            request_id = client.request("view.build_tiles", {"folder": str(folder)})
            assert held.wait(TIME_LIMIT)
            assert client.call("cancel", {"id": request_id})["result"] == {"cancelled": True}
            release.set()

            assert client.response() == {"jsonrpc": "2.0", "error": CANCELLED, "id": request_id}
        assert sorted(path.name for path in (folder / "tiles").iterdir()) == ["s1", "s2"]

    @pytest.mark.parametrize(
        "params",
        [
            {},
            {"folder": "relative"},
            {"folder": "/x", "sections": "s1"},
            {"folder": "/x", "all": 1},
        ],
    )
    def test_params_that_do_not_fit_are_refused_unqueued(
        self, client: Client, params: dict[str, Any]
    ) -> None:
        assert client.call("view.build_tiles", params)["error"]["code"] == INVALID_PARAMS

    def test_folder_without_a_project_and_unknown_section_are_refused(
        self, client: Client, folder: Path, tmp_path: Path
    ) -> None:
        nowhere = client.call("view.build_tiles", {"folder": str(tmp_path / "nowhere")})
        unknown = client.call("view.build_tiles", {"folder": str(folder), "sections": ["s9"]})

        assert nowhere["error"]["code"] == INVALID_PARAMS
        assert unknown["error"]["code"] == INVALID_PARAMS
        assert "s9" in unknown["error"]["message"]
