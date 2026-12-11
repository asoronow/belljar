"""The project methods of the JSON-RPC server: projects, recent ones, settings, positions, edits."""

from __future__ import annotations

import json
import os
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest
from PIL import Image

from belljar.atlas import factory
from belljar.config import BelljarConfig
from belljar.io.label_edits import label_edits_path
from belljar.io.positions import estimate_file
from belljar.io.project import FOLDERS, HISTORY_FILE, PROJECT_FILE, Project
from belljar.io.recent_projects import RECENT_FILE
from belljar.io.user_settings import SETTINGS_FILE
from belljar.pipeline.progress import NoProgress
from belljar.pipeline.project_run import run_in_project
from belljar.pipeline.steps import params_model, step_class
from belljar.server import BelljarServer
from belljar.types import ADULT_POSITION_ATLAS, SliceAlignment
from tests import count_synthetic as synthetic
from tests.project_images import write_folder, write_png
from tests.project_synthetic import make, write_estimates
from tests.server_client import Client

if TYPE_CHECKING:
    from collections.abc import Iterator

INVALID_PARAMS = -32602

DEFAULT_SETTINGS = {
    "pixel_size_um": None,
    "detection_pixel_size_um": None,
    "age": "adult",
    "image_type": "auto",
    "hemispheres": "whole",
    "detection_multichannel": False,
    "section_spacing_um": None,
    "sharpen": {"equalize": True, "radius": 3.0, "amount": 2.0},
    "detect": {
        "confidence": None,
        "tile_size": None,
        "min_area": None,
        "max_eccentricity": None,
        "model": None,
        "model_path": None,
    },
    "count": {
        "include_layers": True,
        "colocalization_method": "centroid_distance",
        "colocalization_threshold": None,
    },
}
ERASE_B = {"kind": "erase", "polygon": [[200, 0], [250, 0], [250, 100], [200, 100]]}
LAYER_1_TO_B = {
    "kind": "repaint",
    "region": synthetic.AREA_B,
    "polygon": [[0, 0], [100, 0], [100, 100], [0, 100]],
}


@pytest.fixture
def home(tmp_path: Path) -> Path:
    return tmp_path / "home"


@pytest.fixture
def server(home: Path) -> BelljarServer:
    return BelljarServer(BelljarConfig(home_dir=home))


@pytest.fixture
def client(server: BelljarServer) -> Iterator[Client]:
    with Client(server) as client:
        yield client


@pytest.fixture
def images(tmp_path: Path) -> Path:
    return write_folder(tmp_path / "raw", ["s10.png", "s2.png", "s1.png"])


@pytest.fixture
def folder(tmp_path: Path, images: Path) -> Path:
    Project.create(tmp_path / "project", images)
    return tmp_path / "project"


@pytest.fixture
def aligned(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A project of two sections, both aligned and with detections, on the synthetic atlas."""
    monkeypatch.setattr(factory, "create_atlas_provider", lambda config: synthetic.atlas())
    raw = tmp_path / "raw"
    raw.mkdir()
    stems = ["s1", "s2"]
    images = [write_png(raw / f"{stem}.png") for stem in stems]
    project = Project.create(tmp_path / "brain", images, detection_images=images)
    for folder in ("detections", "annotations"):
        (project.folder / folder).mkdir(exist_ok=True)
    for stem in stems:
        synthetic.write_labels(project.folder / "annotations", stem, synthetic.labels())
        synthetic.write_detections(project.folder / "detections", stem, synthetic.detections())
        project.mark("align", stem, "done", {})
    return project.folder


def _result(client: Client, method: str, params: dict[str, Any]) -> Any:
    response = client.call(method, params)
    assert "error" not in response, response
    return response["result"]


def _refused(client: Client, method: str, params: Any) -> dict[str, Any]:
    response = client.call(method, params)
    assert response["error"]["code"] == INVALID_PARAMS, response
    return response["error"]


def _project(tmp_path: Path, images: Path, name: str) -> Path:
    Project.create(tmp_path / name, images)
    return tmp_path / name


def _recent(client: Client) -> list[dict[str, Any]]:
    response = client.call("projects.recent")
    assert "error" not in response, response
    return response["result"]["projects"]


def _open(client: Client, folder: Path) -> None:
    assert "result" in client.call("project.open", {"folder": str(folder)})


def _file(home: Path) -> Any:
    return json.loads((home / SETTINGS_FILE).read_text(encoding="utf-8"))


def _position(
    section: str, ap: float, x: float = 2.0, y: float = -1.5, region: str = "A"
) -> dict[str, Any]:
    return {
        "section": section,
        "ap": ap,
        "angle_x": x,
        "angle_y": y,
        "angles_linked": True,
        "region": region,
    }


class TestProject:
    def test_create_from_a_folder_of_images_returns_the_project(
        self, client: Client, tmp_path: Path, images: Path
    ) -> None:
        folder = tmp_path / "p"

        created = _result(client, "project.create", {"folder": str(folder), "images": str(images)})

        assert created["folder"] == str(folder)
        assert created["schema_version"] == 2
        assert created["name"] == "p"
        assert created["settings"] == DEFAULT_SETTINGS
        assert [section["stem"] for section in created["sections"]] == ["s1", "s2", "s10"]
        assert created["sections"][0] == {
            "stem": "s1",
            "source": str(images / "s1.png"),
            "width": 8,
            "height": 6,
            "channels": 1,
            "bit_depth": 8,
            "planes": 1,
            "size_bytes": (images / "s1.png").stat().st_size,
            "detection": None,
            "steps": {},
        }
        assert (folder / PROJECT_FILE).is_file()

    def test_folder_that_holds_a_project_is_invalid_params(
        self, client: Client, folder: Path, images: Path
    ) -> None:
        error = _refused(client, "project.create", {"folder": str(folder), "images": str(images)})

        assert "already holds a project" in error["message"]

    def test_each_image_is_reported_under_the_id_of_the_request(
        self, client: Client, tmp_path: Path, images: Path
    ) -> None:
        request_id = client.request(
            "project.create", {"folder": str(tmp_path / "p"), "images": str(images)}
        )
        response = client.response()

        assert response["id"] == request_id
        assert [
            (sent["current"], sent["total"], sent["message"], sent["section"])
            for sent in client.progress(request_id)
        ] == [
            (0, 3, "Reading s1.png", "s1"),
            (1, 3, "Reading s2.png", "s2"),
            (2, 3, "Reading s10.png", "s10"),
            (3, 3, "Project created", None),
        ]

    def test_open_returns_the_content_of_the_project_file(
        self, client: Client, folder: Path
    ) -> None:
        Project.open(folder).mark("align", "s2", "done", {"overlap": 0.5})

        opened = _result(client, "project.open", {"folder": str(folder)})

        in_force = opened.pop("step_settings")
        assert opened == {"folder": str(folder), **json.loads((folder / PROJECT_FILE).read_text())}
        assert in_force["detect"] == {
            "model": "cell_bodies",
            "model_path": None,
            "confidence": 0.5,
            "tile_size": 640,
            "min_area": 200.0,
            "max_eccentricity": 0.95,
        }
        assert opened["sections"][1]["steps"] == {
            "align": {"status": "done", "summary": {"overlap": 0.5}}
        }

    def test_folder_without_a_project_is_invalid_params(
        self, client: Client, tmp_path: Path
    ) -> None:
        error = _refused(client, "project.open", {"folder": str(tmp_path)})

        assert "holds no project" in error["message"]

    def test_partial_update_is_merged_into_the_settings(self, client: Client, folder: Path) -> None:
        first = _result(
            client,
            "project.set_settings",
            {"folder": str(folder), "settings": {"pixel_size_um": 0.65}},
        )
        second = _result(
            client,
            "project.set_settings",
            {"folder": str(folder), "settings": {"age": "p28_55"}},
        )

        assert first == {**DEFAULT_SETTINGS, "pixel_size_um": 0.65}
        assert second == {
            **DEFAULT_SETTINGS,
            "pixel_size_um": 0.65,
            "age": "p28_55",
        }
        assert Project.open(folder).state.settings.model_dump(mode="json") == second

    @pytest.mark.parametrize(
        ("settings", "named"),
        [
            ({"image_type": "darkfield"}, "image_type"),
            ({"pixel_size_um": 0}, "pixel_size_um"),
        ],
    )
    def test_settings_that_do_not_fit_are_invalid_params_and_change_nothing(
        self, client: Client, folder: Path, settings: dict, named: str
    ) -> None:
        before = (folder / PROJECT_FILE).read_bytes()

        error = _refused(
            client, "project.set_settings", {"folder": str(folder), "settings": settings}
        )

        assert named in error["data"]
        assert (folder / PROJECT_FILE).read_bytes() == before


@pytest.mark.parametrize(
    ("method", "named"),
    [
        ("view.build_tiles", lambda folder: {"folder": folder, "sections": ["s1", "nothing"]}),
        ("view.tiles_status", lambda folder: {"folder": folder, "sections": ["nothing"]}),
        ("pipeline.max_projection", lambda folder: {"project": folder, "sections": ["nothing"]}),
        ("review.alignment.set", lambda folder: {"project": folder, "sections": {"nothing": None}}),
    ],
)
def test_a_section_the_project_has_not_is_refused_by_its_name(
    client: Client, folder: Path, method: str, named: Any
) -> None:
    error = _refused(client, method, named(str(folder)))

    assert "nothing" in error["message"]


def test_opening_a_project_records_its_folder_name_and_time(
    client: Client, tmp_path: Path, images: Path, home: Path
) -> None:
    folder = _project(tmp_path, images, "brain 1")

    _open(client, folder)

    (entry,) = _recent(client)
    assert entry["folder"] == os.path.realpath(folder)
    assert entry["name"] == "brain 1"
    assert entry["missing"] is False
    assert datetime.fromisoformat(entry["last_opened"]).utcoffset() is not None
    assert sorted(path.name for path in home.iterdir()) == [RECENT_FILE]


def test_projects_are_listed_newest_first_and_one_opened_again_moves_to_the_head_once(
    client: Client, tmp_path: Path, images: Path
) -> None:
    folders = [_project(tmp_path, images, name) for name in ("a", "b", "c")]
    for folder in folders:
        _open(client, folder)

    _open(client, folders[0])

    assert [entry["name"] for entry in _recent(client)] == ["a", "c", "b"]


def test_forgetting_takes_the_folder_off_the_list_and_touches_nothing_in_it(
    client: Client, tmp_path: Path, images: Path
) -> None:
    kept = _project(tmp_path, images, "kept")
    forgotten = _project(tmp_path, images, "forgotten")
    _open(client, kept)
    _open(client, forgotten)
    before = sorted(path.name for path in forgotten.iterdir())

    response = client.call("projects.forget", {"folder": str(forgotten)})

    assert response["result"] == {"forgotten": True}
    assert [entry["name"] for entry in _recent(client)] == ["kept"]
    assert sorted(path.name for path in forgotten.iterdir()) == before


def test_a_project_is_renamed_where_it_is_shown_and_its_folder_keeps_its_name(
    client: Client, folder: Path
) -> None:
    asked = {"folder": str(folder)}
    before = _result(client, "project.open", asked)["name"]

    renamed = _result(client, "project.rename", {**asked, "name": "  Brain 6, left  "})
    long = _refused(client, "project.rename", {**asked, "name": "x" * 101})

    assert before == "project"
    assert renamed == {"folder": str(folder), "name": "Brain 6, left"}
    assert long["message"] == "A project name has 1 to 100 characters"
    assert _result(client, "project.status", asked)["name"] == "Brain 6, left"
    assert [(entry["name"], Path(entry["folder"]).name) for entry in _recent(client)] == [
        ("Brain 6, left", "project")
    ]


OWN = [*FOLDERS, HISTORY_FILE, PROJECT_FILE]


@pytest.mark.parametrize(
    ("project", "own"),
    [
        ("brain", ["."]),
        ("raw", OWN),
        (".", [name for name in OWN if name != "max"]),
    ],
    ids=["beside the images", "in the folder of the images", "around the folders of the images"],
)
def test_the_own_entries_of_a_project_leave_out_its_images_wherever_they_are(
    client: Client, tmp_path: Path, project: str, own: list[str]
) -> None:
    lab = tmp_path / "lab"
    images = write_folder(lab / "raw", ["s1.png"])
    cells = write_folder(lab / "max", ["c1.png"])
    folder = lab / project
    Project.create(folder, images, detection_images=cells)

    told = _result(client, "project.own_entries", {"folder": str(folder)})

    assert told["folder"] == str(folder)
    assert [os.path.relpath(entry, folder) for entry in told["entries"]] == own
    assert [Path(entry).name for entry in told["kept"]] == (["max"] if project == "." else [])


def test_a_folder_of_the_projects_name_that_holds_other_files_is_kept(
    client: Client, tmp_path: Path, images: Path
) -> None:
    folder = images
    (folder / "logs").mkdir()
    (folder / "logs" / "microscope.txt").write_text("the user's own")
    project = Project.create(folder, images)
    (folder / "counts" / "count_results.csv").write_text("")
    (folder / "counts" / "by hand.xlsx").write_text("the user's own")
    (folder / "tiles" / "s1" / "0" / "0").mkdir(parents=True)
    (folder / "tiles" / "s1" / "0" / "0" / "0_0.png").write_bytes(b"")
    (folder / "annotations" / "Annotation_s2.tif").write_bytes(b"")
    project.mark("align", "s2", "done", {})

    told = _result(client, "project.own_entries", {"folder": str(folder)})

    assert sorted(Path(entry).name for entry in told["kept"]) == ["counts", "logs"]
    assert [Path(entry).name for entry in told["entries"]] == [
        name for name in OWN if name not in ("counts", "logs")
    ]


class TestSettings:
    @pytest.fixture
    def server(self, home: Path) -> BelljarServer:
        return BelljarServer(BelljarConfig(home_dir=home), user_settings=True)

    def test_values_are_in_force_at_once_and_written(self, client: Client, home: Path) -> None:
        answer = client.call("settings.set", {"values": {"align": {"torch_threads": 2}}})

        assert answer["result"]["values"] == {"align": {"torch_threads": 2}}
        assert answer["result"]["status"] == "ok"
        assert client.call("config.get")["result"]["align"]["torch_threads"] == 2
        assert _file(home) == {"schema_version": 1, "values": {"align": {"torch_threads": 2}}}

    @pytest.mark.parametrize(
        ("values", "named"),
        [
            ({"align": {"nonsense": 1}}, "align.nonsense"),
            ({"align": {"torch_threads": "many"}}, "align.torch_threads"),
        ],
    )
    def test_what_is_no_setting_is_refused_by_name(
        self, client: Client, home: Path, values: dict[str, Any], named: str
    ) -> None:
        before = client.call("config.get")["result"]

        answer = client.call("settings.set", {"values": values})

        assert answer["error"]["code"] == INVALID_PARAMS
        assert named in answer["error"]["message"]
        assert named in answer["error"]["data"]
        assert client.call("config.get")["result"] == before
        assert not (home / SETTINGS_FILE).exists()


def test_set_writes_the_positions_the_align_step_reads_and_marks_them_reviewed(
    client: Client, folder: Path
) -> None:
    path = write_estimates(folder, ["s1", "s2"])
    history_before = (folder / HISTORY_FILE).read_text().splitlines()
    untouched = (folder / "estimates" / "s2.json").read_bytes()

    answered = _result(
        client,
        "review.positions.set",
        {"folder": str(folder), "sections": [_position("s1", 410.5, 3.0), _position("s2", 450.0)]},
    )

    assert [(row["section"], row["ap"], row["source"]) for row in answered["sections"]] == [
        ("s1", 410.5, "edited"),
        ("s2", 450.0, "estimated"),
    ]
    assert [row["accepted"] for row in answered["sections"]] == [True, True]
    assert answered["reviewed"] is True
    assert answered == _result(client, "review.positions.get", {"folder": str(folder)})
    written = json.loads(path.read_text())
    assert written["metadata"] == {"total_sections": 2}
    assert [row["ap_position"] for row in written["alignments"]] == [410.5, 450.0]
    review = json.loads((folder / "estimates" / "review.json").read_text())
    assert (review["edited"], review["accepted"]) == (["s1"], ["s1", "s2"])
    assert (folder / "estimates" / "s2.json").read_bytes() == untouched
    placed = json.loads(estimate_file(Project.open(folder), "s1").read_text())
    assert placed["positions_atlas"] == asdict(ADULT_POSITION_ATLAS)
    first = SliceAlignment(**placed["alignment"])
    assert (first.ap_position, first.x_angle, first.anchoring_vectors) == (410.5, 3.0, None)
    history = (folder / HISTORY_FILE).read_text().splitlines()
    assert len(history) == len(history_before) + 1
    assert {**json.loads(history[-1]), "time": None} == {
        "time": None,
        "event": "positions",
        "sections": 2,
        "edited": 1,
    }


def test_sections_not_accepted_are_predicted_again_from_the_accepted_ones(
    client: Client, tmp_path: Path, home: Path
) -> None:
    folder = Path(str(make(tmp_path / "series", "aligned", home, sections=4)["project"]))
    asked = {"folder": str(folder)}
    accepted = [_position("s1", 400.0), _position("s2", 450.0)]
    _result(client, "review.positions.set", {**asked, "sections": accepted})
    kept = [(folder / "estimates" / f"{stem}.json").read_bytes() for stem in ("s1", "s2")]
    due_before = _result(client, "project.status", asked)["due"]

    answered = _result(client, "review.positions.repredict", asked)

    rows = {row["section"]: row for row in answered["sections"]}
    assert answered["repredicted"] == ["s3", "s4"]
    assert [rows[stem]["ap"] for stem in ("s3", "s4")] == pytest.approx([475.0, 1525 / 3])
    assert (rows["s3"]["angle_x"], rows["s3"]["accepted"]) == (2.0, False)
    assert [(folder / "estimates" / f"{stem}.json").read_bytes() for stem in ("s1", "s2")] == kept
    placed = json.loads(estimate_file(Project.open(folder), "s3").read_text())["alignment"]
    assert (placed["ap_position"], placed["anchoring_vectors"]) == (pytest.approx(475.0), None)
    assert (due_before, _result(client, "project.status", asked)["due"]) == ({}, {"align": ["s3"]})
    assert _result(client, "review.positions.repredict", asked)["repredicted"] == []


def test_a_painted_mask_is_kept_per_section_and_its_section_is_aligned_again(
    client: Client, tmp_path: Path, home: Path
) -> None:
    folder = Path(str(make(tmp_path / "series", "aligned", home)["project"]))
    asked = {"project": str(folder), "section": "s1"}
    strokes = [{"radius_um": 60.0, "points": [[400.0, 300.0], [650.5, 320.0]]}]

    def due() -> dict[str, list[str]]:
        return _result(client, "project.status", {"folder": str(folder)})["due"]

    def masked() -> list[str]:
        positions = _result(client, "review.positions.get", {"folder": str(folder)})
        return [row["section"] for row in positions["sections"] if row["masked"]]

    due_before = due()

    answered = _result(client, "review.mask.set", {**asked, "strokes": strokes})

    assert answered["strokes"] == strokes
    assert answered == _result(client, "review.mask.get", asked)
    assert _result(client, "review.mask.get", {**asked, "section": "s2"})["strokes"] == []
    assert (due_before, due()) == ({}, {"align": ["s1"]})
    assert masked() == ["s1"]
    assert _result(client, "review.mask.set", {**asked, "strokes": []})["strokes"] == []
    assert due() == {}
    assert masked() == []


def test_the_spacing_of_the_sections_keeps_predicted_positions_off_the_front(
    client: Client, folder: Path
) -> None:
    write_estimates(folder, ["s1", "s2", "s10"])
    asked = {"folder": str(folder)}
    accepted = [_position("s1", 60.0), _position("s2", 30.0)]
    _result(client, "review.positions.set", {**asked, "sections": accepted})

    settings = _result(
        client, "project.set_settings", {**asked, "settings": {"section_spacing_um": 150}}
    )
    answered = _result(client, "review.positions.repredict", asked)

    assert settings["section_spacing_um"] == 150
    assert answered["sections"][2]["ap"] == 15.0


def test_set_writes_the_region_of_a_section_and_get_returns_it(
    client: Client, folder: Path
) -> None:
    write_estimates(folder, ["s1", "s2"])
    untouched = (folder / "estimates" / "s2.json").read_bytes()

    answered = _result(
        client,
        "review.positions.set",
        {"folder": str(folder), "sections": [_position("s1", 400.0, region="NC")]},
    )

    assert [(row["region"], row["source"]) for row in answered["sections"]] == [
        ("NC", "estimated"),
        ("A", "estimated"),
    ]
    assert answered == _result(client, "review.positions.get", {"folder": str(folder)})
    placed = json.loads(estimate_file(Project.open(folder), "s1").read_text())["alignment"]
    assert (placed["region"], placed["anchoring_vectors"]) == ("NC", {"ox": 1.0})
    assert (folder / "estimates" / "s2.json").read_bytes() == untouched


@pytest.mark.parametrize(
    ("sections", "said"),
    [
        ([_position("s1", 1e9)], "outside the brain"),
        ([_position("s1", 400.0, 31.0)], "beyond 30"),
        ([_position("s1", 400.0, region="cortex")], "region"),
    ],
)
def test_set_refuses_what_does_not_fit_and_writes_nothing(
    client: Client, folder: Path, sections: list[dict[str, Any]], said: str
) -> None:
    write_estimates(folder, ["s1", "s2"])
    path = folder / "estimates" / "s1.json"
    before = path.read_bytes()
    history = (folder / HISTORY_FILE).read_bytes()

    error = _refused(client, "review.positions.set", {"folder": str(folder), "sections": sections})

    assert said in error["message"]
    assert path.read_bytes() == before
    assert (folder / HISTORY_FILE).read_bytes() == history


def test_edits_are_kept_per_section_and_the_screen_is_shown_the_edited_labels(
    client: Client, aligned: Path
) -> None:
    section = {"project": str(aligned), "section": "s1"}

    before = _result(client, "review.labels.get", section)
    saved = _result(client, "review.labels.set", {**section, "edits": [ERASE_B, LAYER_1_TO_B]})

    assert (before["width"], before["height"], before["edits"]) == (300, 100, [])
    assert saved["edits"] == [ERASE_B, LAYER_1_TO_B]
    assert _result(client, "review.labels.get", section) == {
        name: value for name, value in saved.items() if name != "warning"
    }
    kept = json.loads(label_edits_path(Project.open(aligned), "s1").read_text(encoding="utf-8"))
    assert kept == {"version": 1, "edits": [ERASE_B, LAYER_1_TO_B]}
    assert _result(client, "view.label_at", {**section, "x": 225, "y": 10})["id"] == 0
    assert _result(client, "view.label_at", {**section, "x": 50, "y": 10})["acronym"] == "B"
    other = {**section, "section": "s2"}
    assert _result(client, "view.label_at", {**other, "x": 225, "y": 10})["acronym"] == "B"
    history = (aligned / "history.jsonl").read_text(encoding="utf-8").splitlines()
    assert json.loads(history[-1])["of"] == "labels"
    regions = _result(client, "view.regions", {"project": str(aligned)})["regions"]
    assert {"id": synthetic.AREA_B, "acronym": "B", "name": "Area B"} in regions


def test_layers_are_turned_into_their_parents_until_the_edit_is_taken_back(
    client: Client, aligned: Path
) -> None:
    section = {"project": str(aligned), "section": "s1"}
    in_layer_1 = {**section, "x": 50, "y": 10}
    convert = {"kind": "layers_to_parents"}

    saved = _result(client, "review.labels.set", {**section, "edits": [convert]})
    converted = _result(client, "view.label_at", in_layer_1)
    other = _result(client, "view.label_at", {**in_layer_1, "section": "s2"})
    _result(client, "review.labels.set", {**section, "edits": []})

    assert saved["edits"] == [convert]
    assert (converted["id"], other["id"]) == (synthetic.AREA_A, synthetic.LAYER_1)
    assert _result(client, "view.label_at", in_layer_1)["id"] == synthetic.LAYER_1


def test_saved_edits_are_shown_in_the_pictures_of_the_section(
    client: Client, aligned: Path
) -> None:
    _result(client, "review.labels.set", {"project": str(aligned), "section": "s1", "edits": []})
    before = np.asarray(Image.open(aligned / "annotations" / "Label_s1.png"))

    saved = _result(
        client, "review.labels.set", {"project": str(aligned), "section": "s1", "edits": [ERASE_B]}
    )

    after = np.asarray(Image.open(aligned / "annotations" / "Label_s1.png"))
    assert saved["warning"] is None
    composite = Image.open(aligned / "annotations" / "Composite_s1.png")
    assert before.shape == after.shape == (6, 8, 3) and composite.size == (8, 6)
    assert before[0, 5].tolist() == [128, 128, 128]
    assert not after[:, 5:].any()
    assert (after[:, :5] == before[:, :5]).all()


def test_saved_edits_whose_pictures_cannot_be_written_say_so(client: Client, aligned: Path) -> None:
    (aligned.parent / "raw" / "s1.png").unlink()

    saved = _result(
        client, "review.labels.set", {"project": str(aligned), "section": "s1", "edits": [ERASE_B]}
    )

    assert saved["edits"] == [ERASE_B]
    assert "could not be written" in saved["warning"]


def test_log_gives_the_lines_of_the_session_that_follow_a_cursor(
    client: Client, aligned: Path
) -> None:
    (aligned.parent / "raw" / "s1.png").unlink()
    section = {"project": str(aligned), "section": "s1"}

    _result(client, "review.labels.set", {**section, "edits": [ERASE_B]})
    first = _result(client, "log.get", {})
    _result(client, "review.labels.set", {**section, "edits": []})
    second = _result(client, "log.get", {"after": first["cursor"]})

    for answer in (first, second):
        line = answer["lines"][-1]
        assert line["level"] == "WARNING"
        assert "The pictures of the labels of s1 cannot be written" in line["message"]
        assert datetime.fromisoformat(line["time"]).tzinfo is not None
    assert len(second["lines"]) == 1 and second["cursor"] == first["cursor"] + 1
    assert _result(client, "log.get", {"after": second["cursor"]})["lines"] == []


def test_log_lines_are_sent_while_the_log_is_followed_and_not_after(
    client: Client, aligned: Path
) -> None:
    (aligned.parent / "raw" / "s1.png").unlink()
    section = {"project": str(aligned), "section": "s1"}
    cursor = _result(client, "log.get", {})["cursor"]

    _result(client, "log.follow", {"after": cursor})
    _result(client, "review.labels.set", {**section, "edits": [ERASE_B]})
    early = [sent for sent in client.notifications if sent["method"] == "log"]
    told = early[0] if early else client.read()
    _result(client, "log.unfollow", {})
    _result(client, "review.labels.set", {**section, "edits": []})
    client.end_input()
    client.wait_until_stopped()

    assert told["method"] == "log" and told["params"]["cursor"] == cursor + 1
    [line] = told["params"]["lines"]
    assert line["level"] == "WARNING"
    assert "The pictures of the labels of s1 cannot be written" in line["message"]
    client.assert_nothing_more_was_written()


@pytest.mark.parametrize(
    "edit",
    [
        {"kind": "erase", "polygon": [[0, 0], [301, 0], [10, 10]]},
        {"kind": "repaint", "region": 4242, "polygon": [[0, 0], [10, 0], [10, 10]]},
    ],
    ids=["outside", "unknown region"],
)
def test_an_edit_that_cannot_be_applied_is_refused_and_nothing_is_kept(
    client: Client, aligned: Path, edit: dict[str, Any]
) -> None:
    section = {"project": str(aligned), "section": "s1"}

    refused = client.call("review.labels.set", {**section, "edits": [edit]})

    assert refused["error"]["code"] == -32602
    assert not label_edits_path(Project.open(aligned), "s1").exists()


def test_count_reads_the_edited_labels_and_falls_due_when_they_change(aligned: Path) -> None:
    def count() -> dict[str, list[dict[str, str]]]:
        params = params_model("count").model_validate(
            {"project": aligned, "pixel_size_um": synthetic.PIXEL_SIZE_UM}
        )
        run_in_project(
            "count",
            BelljarConfig(home_dir=aligned.parent / "home"),
            params,
            NoProgress(),
            lambda config: step_class("count")(config, atlas_provider=synthetic.atlas()),
        )
        rows = synthetic.read_table(aligned / "counts" / "count_results.csv")
        return {stem: [row for row in rows if row["section"] == stem] for stem in ("s1", "s2")}

    before = count()
    path = label_edits_path(Project.open(aligned), "s1")
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({"version": 1, "edits": [ERASE_B]}), encoding="utf-8")
    after = count()

    assert after["s1"] != before["s1"]
    assert after["s2"] == before["s2"]
    assert any("B" in row.values() for row in before["s1"])
    assert not any("B" in row.values() for row in after["s1"])
