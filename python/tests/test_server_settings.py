"""The settings methods of the JSON-RPC server, and what the server reads when it starts."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

import pytest

from belljar import cli
from belljar import server as server_module
from belljar.config import AGE_RANGE_ATLASES, PAINTED_REFERENCE, AtlasConfig, BelljarConfig
from belljar.io.project import Project
from belljar.io.user_settings import SET_ASIDE_SUFFIX, SETTINGS_FILE
from belljar.server import BelljarServer
from tests.project_images import write_folder
from tests.server_client import Client

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

INVALID_PARAMS = -32602
INTERNAL_ERROR = -32603


@pytest.fixture
def home(tmp_path: Path) -> Path:
    return tmp_path / "home"


def _server(home: Path) -> BelljarServer:
    return BelljarServer(BelljarConfig(home_dir=home), user_settings=True)


@pytest.fixture
def client(home: Path) -> Iterator[Client]:
    with Client(_server(home)) as client:
        yield client


def _call(home: Path, method: str, params: Any = None) -> dict[str, Any]:
    """The answer of a server started anew on the home."""
    with Client(_server(home)) as client:
        return client.call(method, params)


def _file(home: Path) -> Any:
    return json.loads((home / SETTINGS_FILE).read_text(encoding="utf-8"))


class TestGet:
    def test_home_without_a_file_has_the_defaults_and_no_values(
        self, client: Client, home: Path
    ) -> None:
        answer = client.call("settings.get")["result"]
        defaults = BelljarConfig().model_dump(mode="json", exclude={"home_dir", "training"})
        del defaults["estimation"]["data_generation"]

        assert answer == {
            "values": {},
            "defaults": defaults,
            "path": str(home / SETTINGS_FILE),
            "status": "missing",
            "problem": None,
        }
        assert not home.exists()

    def test_server_without_a_settings_file_answers_with_an_error_and_reads_none(
        self, home: Path
    ) -> None:
        home.mkdir()
        (home / SETTINGS_FILE).write_text(
            json.dumps({"schema_version": 1, "values": {"align": {"torch_threads": 2}}})
        )
        server = BelljarServer(BelljarConfig(home_dir=home))

        with Client(server) as client:
            answer = client.call("settings.get")
            threads = client.call("config.get")["result"]["align"]["torch_threads"]

        assert answer["error"]["code"] == INTERNAL_ERROR
        assert threads == BelljarConfig().align.torch_threads


class TestSet:
    def test_values_are_in_force_at_once_and_written(self, client: Client, home: Path) -> None:
        answer = client.call("settings.set", {"values": {"align": {"torch_threads": 2}}})

        assert answer["result"]["values"] == {"align": {"torch_threads": 2}}
        assert answer["result"]["status"] == "ok"
        assert client.call("config.get")["result"]["align"]["torch_threads"] == 2
        assert _file(home) == {"schema_version": 1, "values": {"align": {"torch_threads": 2}}}

    def test_values_are_in_force_when_the_server_starts_again(self, home: Path) -> None:
        _call(home, "settings.set", {"values": {"align": {"torch_threads": 2}}})
        _call(home, "settings.set", {"values": {"detection": {"tile_size": 512}}})

        config = _call(home, "config.get")["result"]
        kept = _call(home, "settings.get")["result"]

        assert config["align"]["torch_threads"] == 2
        assert config["detection"]["tile_size"] == 512
        assert config["home_dir"] == str(home)
        assert kept["values"] == {"align": {"torch_threads": 2}, "detection": {"tile_size": 512}}
        assert kept["defaults"]["align"]["torch_threads"] == BelljarConfig().align.torch_threads

    @pytest.mark.parametrize(
        ("values", "named"),
        [
            ({"align": {"nonsense": 1}}, "align.nonsense"),
            ({"align": {"torch_threads": "many"}}, "align.torch_threads"),
            ({"home_dir": "/elsewhere"}, "home_dir"),
            ({"training": {"wandb_project": "mine"}}, "training: is not kept"),
            (
                {"estimation": {"data_generation": {"num_samples": 3}}},
                "estimation.data_generation: is not kept",
            ),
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

    def test_two_servers_on_one_home_keep_what_each_other_set(self, home: Path) -> None:
        with Client(_server(home)) as first, Client(_server(home)) as second:
            first.call("settings.set", {"values": {"align": {"torch_threads": 2}}})
            answer = second.call("settings.set", {"values": {"detection": {"tile_size": 512}}})

        both = {"align": {"torch_threads": 2}, "detection": {"tile_size": 512}}
        assert answer["result"]["values"] == both
        assert _file(home)["values"] == both

    def test_age_range_selects_its_atlas_and_is_kept(self, home: Path) -> None:
        answer = _call(home, "settings.set", {"values": {"atlas": {"age_range": "p4_6"}}})

        config = BelljarConfig.model_validate(_call(home, "config.get")["result"])

        assert answer["result"]["values"] == {"atlas": {"age_range": "p4_6"}}
        assert answer["result"]["defaults"]["atlas"]["age_range"] == "adult"
        assert config.atlas.selected_atlas_name == AGE_RANGE_ATLASES["p4_6"].atlas_name
        assert config.atlas.selected_reference_name == PAINTED_REFERENCE

    def test_age_range_that_is_none_is_refused_by_name(self, client: Client, home: Path) -> None:
        answer = client.call("settings.set", {"values": {"atlas": {"age_range": "p1"}}})

        assert answer["error"]["code"] == INVALID_PARAMS
        assert "atlas.age_range" in answer["error"]["message"]
        assert "'p4_6'" in answer["error"]["message"]
        assert not (home / SETTINGS_FILE).exists()

    @pytest.mark.parametrize(
        ("kept", "values"),
        [
            ({}, {"atlas": {"age_range": "p4_6", "atlas_name": "allen_mouse_10um"}}),
            ({"atlas": {"age_range": "p4_6"}}, {"atlas": {"atlas_name": "allen_mouse_10um"}}),
            ({"atlas": {"atlas_name": "allen_mouse_10um"}}, {"atlas": {"age_range": "p4_6"}}),
        ],
    )
    def test_age_range_beside_an_atlas_of_its_own_is_refused_with_both_named(
        self, client: Client, home: Path, kept: dict[str, Any], values: dict[str, Any]
    ) -> None:
        if kept:
            assert "result" in client.call("settings.set", {"values": kept})
        before = client.call("config.get")["result"]

        answer = client.call("settings.set", {"values": values})

        assert answer["error"]["code"] == INVALID_PARAMS
        for named in ("atlas", "age_range is 'p4_6'", "atlas_name is 'allen_mouse_10um'"):
            assert named in answer["error"]["message"]
            assert named in answer["error"]["data"]
        assert client.call("config.get")["result"] == before
        assert client.call("settings.get")["result"]["values"] == kept

    def test_age_range_and_atlas_change_places_in_one_call(self, client: Client) -> None:
        client.call("settings.set", {"values": {"atlas": {"age_range": "p4_6"}}})

        answer = client.call(
            "settings.set",
            {"values": {"atlas": {"age_range": "adult", "atlas_name": "allen_mouse_10um"}}},
        )
        back = client.call("settings.reset", {"keys": ["atlas.atlas_name"]})
        again = client.call("settings.set", {"values": {"atlas": {"age_range": "p7_10"}}})

        assert answer["result"]["values"]["atlas"]["atlas_name"] == "allen_mouse_10um"
        assert back["result"]["values"] == {"atlas": {"age_range": "adult"}}
        assert again["result"]["values"] == {"atlas": {"age_range": "p7_10"}}

    def test_age_range_is_refused_beside_an_atlas_that_config_set_named(
        self, client: Client, home: Path
    ) -> None:
        client.call("config.set", {"atlas": {"atlas_name": "allen_mouse_10um"}})

        answer = client.call("settings.set", {"values": {"atlas": {"age_range": "p4_6"}}})

        assert answer["error"]["code"] == INVALID_PARAMS
        assert "age_range is 'p4_6'" in answer["error"]["message"]
        assert not (home / SETTINGS_FILE).exists()

    @pytest.mark.parametrize("params", [None, {}, {"values": [1]}, {"values": {}, "more": 1}])
    def test_params_that_do_not_fit_are_refused(self, client: Client, params: Any) -> None:
        assert client.call("settings.set", params)["error"]["code"] == INVALID_PARAMS

    def test_file_that_cannot_be_written_is_an_error_and_changes_nothing(
        self, client: Client, home: Path
    ) -> None:
        home.parent.mkdir(parents=True, exist_ok=True)
        home.write_text("a file where the home should be")
        before = client.call("config.get")["result"]

        answer = client.call("settings.set", {"values": {"align": {"torch_threads": 2}}})

        assert answer["error"]["code"] == INTERNAL_ERROR
        assert "cannot be written" in answer["error"]["message"]
        assert client.call("config.get")["result"] == before


class TestReset:
    @pytest.fixture(autouse=True)
    def kept(self, client: Client) -> None:
        client.call(
            "settings.set",
            {"values": {"align": {"torch_threads": 2}, "detection": {"tile_size": 512}}},
        )

    def test_setting_named_goes_back_to_its_default(self, client: Client, home: Path) -> None:
        answer = client.call("settings.reset", {"keys": ["align.torch_threads"]})

        config = client.call("config.get")["result"]
        assert answer["result"]["values"] == {"detection": {"tile_size": 512}}
        assert config["align"]["torch_threads"] == BelljarConfig().align.torch_threads
        assert config["detection"]["tile_size"] == 512
        assert _file(home)["values"] == {"detection": {"tile_size": 512}}

    def test_every_setting_goes_back_when_none_is_named(self, client: Client, home: Path) -> None:
        answer = client.call("settings.reset")

        assert answer["result"]["values"] == {}
        assert client.call("config.get")["result"] == json.loads(
            BelljarConfig(home_dir=home).model_dump_json()
        )
        assert _file(home)["values"] == {}

    @pytest.mark.parametrize("named_by", ["settings.set", "config.set"])
    def test_reset_that_leaves_an_age_range_beside_an_atlas_of_its_own_is_refused(
        self, home: Path, named_by: str
    ) -> None:
        young = BelljarConfig(home_dir=home, atlas=AtlasConfig(age_range="p4_6"))
        atlas = {"atlas": {"atlas_name": "allen_mouse_10um"}}
        with Client(BelljarServer(young, user_settings=True)) as client:
            client.call("settings.set", {"values": {"atlas": {"age_range": "adult"}}})
            if named_by == "settings.set":
                assert "result" in client.call("settings.set", {"values": atlas})
            else:
                assert "result" in client.call("config.set", atlas)
            file, config = (home / SETTINGS_FILE).read_bytes(), client.call("config.get")["result"]

            answer = client.call("settings.reset", {"keys": ["atlas.age_range"]})

            assert answer["error"]["code"] == INVALID_PARAMS
            for named in ("atlas: ", "age_range is 'p4_6'", "atlas_name is 'allen_mouse_10um'"):
                assert named in answer["error"]["message"]
                assert named in answer["error"]["data"]
            assert (home / SETTINGS_FILE).read_bytes() == file
            assert client.call("config.get")["result"] == config
            assert "result" in client.call("settings.reset", {"keys": ["atlas"]})

    @pytest.mark.parametrize("key", ["training", "estimation.data_generation.num_samples"])
    def test_what_is_not_kept_cannot_be_reset(self, client: Client, key: str) -> None:
        answer = client.call("settings.reset", {"keys": [key]})

        assert answer["error"]["code"] == INVALID_PARAMS
        assert f"{key}: no such setting" in answer["error"]["message"]

    def test_name_that_is_no_setting_is_refused(self, client: Client, home: Path) -> None:
        answer = client.call("settings.reset", {"keys": ["align.nonsense"]})

        assert answer["error"]["code"] == INVALID_PARAMS
        assert "align.nonsense" in answer["error"]["message"]
        assert _file(home)["values"]["align"] == {"torch_threads": 2}


class TestSessionOnly:
    def test_config_set_writes_nothing_and_is_gone_at_the_next_start(
        self, client: Client, home: Path
    ) -> None:
        client.call("config.set", {"align": {"torch_threads": 3}})

        assert client.call("settings.get")["result"]["values"] == {}
        assert not (home / SETTINGS_FILE).exists()
        assert (
            _call(home, "config.get")["result"]["align"]["torch_threads"]
            == BelljarConfig().align.torch_threads
        )

    def test_setting_kept_afterwards_leaves_what_config_set_changed_in_force(
        self, client: Client, home: Path
    ) -> None:
        client.call("config.set", {"align": {"torch_threads": 3}})

        client.call("settings.set", {"values": {"detection": {"tile_size": 512}}})

        config = client.call("config.get")["result"]
        assert (config["align"]["torch_threads"], config["detection"]["tile_size"]) == (3, 512)
        assert _file(home)["values"] == {"detection": {"tile_size": 512}}

    def test_settings_of_a_project_are_kept_in_the_project(
        self, client: Client, home: Path, tmp_path: Path
    ) -> None:
        Project.create(tmp_path / "project", write_folder(tmp_path / "raw", ["s1.png"]))

        client.call(
            "project.set_settings",
            {"folder": str(tmp_path / "project"), "settings": {"hemispheres": "one"}},
        )

        assert not (home / SETTINGS_FILE).exists()
        assert Project.open(tmp_path / "project").state.settings.hemispheres == "left"


class TestStart:
    @pytest.mark.parametrize(
        ("content", "status"),
        [
            (b"{", "malformed"),
            (b'{"schema_version": 7, "values": {"align": {"torch_threads": 2}}}', "newer_version"),
        ],
    )
    def test_file_that_cannot_be_made_sense_of_is_reported_and_kept(
        self, home: Path, content: bytes, status: str
    ) -> None:
        home.mkdir()
        (home / SETTINGS_FILE).write_bytes(content)

        with Client(_server(home)) as client:
            assert client.call("ping")["result"] == "pong"
            found = client.call("settings.get")["result"]
            config = client.call("config.get")["result"]
            assert (home / SETTINGS_FILE).read_bytes() == content
            written = client.call("settings.set", {"values": {"align": {"torch_threads": 4}}})

        assert found["status"] == status
        assert isinstance(found["problem"], str)
        assert found["values"] == {}
        assert config["align"]["torch_threads"] == BelljarConfig().align.torch_threads
        assert written["result"]["status"] == "ok"
        assert written["result"]["problem"] is None
        assert (home / (SETTINGS_FILE + SET_ASIDE_SUFFIX)).read_bytes() == content
        assert _file(home)["values"] == {"align": {"torch_threads": 4}}

    def test_values_that_are_no_settings_are_reported_and_the_rest_are_in_force(
        self, home: Path
    ) -> None:
        home.mkdir()
        (home / SETTINGS_FILE).write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "values": {"align": {"torch_threads": 2, "retired": 1}},
                }
            )
        )

        found = _call(home, "settings.get")["result"]
        config = _call(home, "config.get")["result"]

        assert found["status"] == "invalid"
        assert "align.retired" in found["problem"]
        assert found["values"] == {"align": {"torch_threads": 2}}
        assert config["align"]["torch_threads"] == 2

    def test_age_range_beside_an_atlas_in_the_file_leaves_both_out_and_says_so(
        self, home: Path
    ) -> None:
        home.mkdir()
        (home / SETTINGS_FILE).write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "values": {
                        "atlas": {"age_range": "p4_6", "atlas_name": "allen_mouse_10um"},
                        "align": {"torch_threads": 2},
                    },
                }
            )
        )

        found = _call(home, "settings.get")["result"]
        config = _call(home, "config.get")["result"]

        assert found["status"] == "invalid"
        assert "age_range is 'p4_6'" in found["problem"]
        assert "atlas_name is 'allen_mouse_10um'" in found["problem"]
        assert ".." not in found["problem"]
        assert found["values"] == {"align": {"torch_threads": 2}}
        assert config["atlas"] == BelljarConfig().model_dump(mode="json")["atlas"]
        assert config["align"]["torch_threads"] == 2

    def test_server_command_reads_the_settings_of_the_home(
        self, home: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        _call(home, "settings.set", {"values": {"align": {"torch_threads": 2}}})
        config_file = tmp_path / "config.json"
        config_file.write_text(json.dumps({"home_dir": str(home)}))
        served: list[BelljarServer] = []
        monkeypatch.setattr(server_module, "serve_stdio", served.append)

        assert cli.main(["--config", str(config_file), "server"]) == 0

        (server,) = served
        assert server.config.align.torch_threads == 2
        assert server.config.home_dir == home
