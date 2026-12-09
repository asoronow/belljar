"""The settings file of a home: what it holds, and what becomes of one that cannot be read."""

from __future__ import annotations

import errno
import json
import os
import threading
from pathlib import Path
from typing import Any

import pytest

from belljar.config import AtlasConfig, BelljarConfig, DetectionConfig
from belljar.io import atomic, user_settings
from belljar.io.user_settings import (
    LOCK_SUFFIX,
    SCHEMA_VERSION,
    SECTIONS,
    SET_ASIDE_SUFFIX,
    SETTINGS_FILE,
    NotASetting,
    SettingsError,
    UserSettings,
)


@pytest.fixture
def home(tmp_path: Path) -> Path:
    return tmp_path / "home"


def _settings(home: Path, base: BelljarConfig | None = None) -> UserSettings:
    return UserSettings(home, base or BelljarConfig(home_dir=home))


def _write(home: Path, content: Any) -> bytes:
    home.mkdir(parents=True, exist_ok=True)
    raw = content if isinstance(content, bytes) else json.dumps(content).encode()
    (home / SETTINGS_FILE).write_bytes(raw)
    return raw


def _names(home: Path) -> list[str]:
    """What is in the home beside the lock, which stays once a change was made."""
    return sorted(path.name for path in home.iterdir() if path != _lock_file(home))


def _lock_file(home: Path) -> Path:
    return home / (SETTINGS_FILE + LOCK_SUFFIX)


def _file(home: Path) -> Any:
    return json.loads((home / SETTINGS_FILE).read_text(encoding="utf-8"))


class TestFile:
    def test_home_without_a_file_has_no_settings_and_gets_none_by_being_read(
        self, home: Path
    ) -> None:
        settings = _settings(home)
        config = BelljarConfig(home_dir=home)

        assert (settings.status, settings.problem, settings.values) == ("missing", None, {})
        assert settings.applied(config) is config
        assert settings.path == home / SETTINGS_FILE
        assert not home.exists()

    def test_file_holds_only_what_was_set(self, home: Path) -> None:
        settings = _settings(home)

        settings.set({"align": {"torch_threads": 2}})
        settings.set({"detection": {"tile_size": 512}, "align": {"fetch_weights": False}})

        assert _file(home) == {
            "schema_version": SCHEMA_VERSION,
            "values": {
                "align": {"torch_threads": 2, "fetch_weights": False},
                "detection": {"tile_size": 512},
            },
        }
        assert settings.status == "ok"

    def test_values_are_read_back_and_laid_over_the_configuration(self, home: Path) -> None:
        _settings(home).set({"align": {"torch_threads": 2}})
        config = BelljarConfig(home_dir=home)

        settings = _settings(home)
        applied = settings.applied(config)

        assert settings.status == "ok"
        assert applied.align.torch_threads == 2
        assert applied.align.fetch_weights is config.align.fetch_weights
        assert applied.home_dir == home

    def test_setting_never_touched_follows_a_default_that_changed(self, home: Path) -> None:
        _settings(home).set({"align": {"torch_threads": 2}})
        newer = BelljarConfig(home_dir=home, detection=DetectionConfig(tile_size=999))

        settings = _settings(home, newer)

        assert settings.applied(newer).detection.tile_size == 999
        assert settings.applied(newer).align.torch_threads == 2
        assert settings.defaults["detection"]["tile_size"] == 999

    def test_defaults_are_every_setting_and_not_the_home(self, home: Path) -> None:
        defaults = _settings(home).defaults

        assert "home_dir" not in defaults
        every = BelljarConfig().model_dump(mode="json")
        del every["estimation"]["data_generation"]
        assert defaults == {section: every[section] for section in SECTIONS}
        assert sorted(set(every) - SECTIONS) == ["home_dir", "training"]

    def test_file_is_flushed_and_moved_into_place_whole(
        self, home: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        flushed: list[int] = []
        fsync = os.fsync
        monkeypatch.setattr(os, "fsync", lambda fd: flushed.append(fd) or fsync(fd))

        _settings(home).set({"align": {"torch_threads": 2}})

        assert flushed
        assert _names(home) == [SETTINGS_FILE]
        assert (home / SETTINGS_FILE).read_bytes().endswith(b"}\n")

    def test_file_that_cannot_be_written_changes_nothing(
        self, home: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        settings = _settings(home)
        settings.set({"align": {"torch_threads": 2}})
        before = (home / SETTINGS_FILE).read_bytes()

        def full(*args: Any, **kwargs: Any) -> None:
            raise OSError("No space left on device")

        monkeypatch.setattr(user_settings, "write_durably", full)

        with pytest.raises(SettingsError, match="cannot be written"):
            settings.set({"align": {"torch_threads": 3}})

        assert settings.values == {"align": {"torch_threads": 2}}
        assert (home / SETTINGS_FILE).read_bytes() == before


class TestSet:
    @pytest.mark.parametrize(
        ("values", "named"),
        [
            ({"align": {"nonsense": 1}}, "align.nonsense"),
            ({"nonsense": 1}, "nonsense"),
            ({"align": {"torch_threads": "many"}}, "align.torch_threads"),
            ({"detection": 5}, "detection"),
            ({"home_dir": "/elsewhere"}, "home_dir"),
            ({"training": {"num_epochs": 3}}, "training"),
            ({"training": {"wandb_project": "mine"}}, "training"),
            ({"training": {"gcs_checkpoint_bucket": "gs://mine"}}, "training"),
            (
                {"estimation": {"data_generation": {"num_samples": 3}}},
                "estimation.data_generation",
            ),
        ],
    )
    def test_what_is_no_setting_is_refused_by_name_and_nothing_is_written(
        self, home: Path, values: dict[str, Any], named: str
    ) -> None:
        settings = _settings(home)

        with pytest.raises(NotASetting) as refused:
            settings.set({"detection": {"tile_size": 512}, **values})

        assert any(problem.startswith(f"{named}: ") for problem in refused.value.problems)
        assert settings.values == {}
        assert not (home / SETTINGS_FILE).exists()

    def test_values_that_do_not_go_together_are_refused(self, home: Path) -> None:
        settings = _settings(home)

        with pytest.raises(NotASetting) as refused:
            settings.set({"atlas": {"reference_name": "no_such_reference"}})

        assert refused.value.problems[0].startswith("atlas")

    def test_value_given_is_not_shared_with_the_caller(self, home: Path) -> None:
        settings = _settings(home)
        given = {"atlas": {"cerebrum_parent_ids": ["1"]}}

        settings.set(given)
        given["atlas"]["cerebrum_parent_ids"].append("2")

        assert settings.values == {"atlas": {"cerebrum_parent_ids": ["1"]}}


class TestReset:
    @pytest.fixture
    def settings(self, home: Path) -> UserSettings:
        settings = _settings(home)
        settings.set(
            {"align": {"torch_threads": 2, "fetch_weights": False}, "detection": {"tile_size": 512}}
        )
        return settings

    def test_one_setting_is_taken_out(self, settings: UserSettings, home: Path) -> None:
        assert settings.reset(["align.torch_threads"]) == ["align.torch_threads"]

        assert _file(home)["values"] == {
            "align": {"fetch_weights": False},
            "detection": {"tile_size": 512},
        }

    def test_object_left_empty_is_taken_out_with_its_last_setting(
        self, settings: UserSettings, home: Path
    ) -> None:
        settings.reset(["detection.tile_size"])

        assert "detection" not in _file(home)["values"]

    def test_name_above_several_settings_takes_them_all(
        self, settings: UserSettings, home: Path
    ) -> None:
        settings.reset(["align"])

        assert _file(home)["values"] == {"detection": {"tile_size": 512}}

    def test_no_names_take_every_setting(self, settings: UserSettings, home: Path) -> None:
        assert sorted(settings.reset()) == ["align", "detection"]

        assert _file(home) == {"schema_version": SCHEMA_VERSION, "values": {}}

    def test_reset_that_leaves_settings_that_do_not_go_together_is_refused(
        self, home: Path
    ) -> None:
        young = BelljarConfig(home_dir=home, atlas=AtlasConfig(age_range="p4_6"))
        settings = _settings(home, young)
        settings.set({"atlas": {"age_range": "adult", "atlas_name": "allen_mouse_10um"}})
        before = (home / SETTINGS_FILE).read_bytes()

        with pytest.raises(NotASetting, match="atlas: .*age_range is 'p4_6'") as refused:
            settings.reset(["atlas.age_range"])

        assert "atlas_name is 'allen_mouse_10um'" in refused.value.problems[0]
        assert (home / SETTINGS_FILE).read_bytes() == before
        assert settings.values["atlas"]["age_range"] == "adult"
        assert settings.reset(["atlas"]) == ["atlas"]

    def test_reset_asks_its_check_before_it_writes(
        self, settings: UserSettings, home: Path
    ) -> None:
        before = (home / SETTINGS_FILE).read_bytes()
        asked: list[list[str]] = []

        def refuse(keys: list[str]) -> None:
            asked.append(keys)
            raise NotASetting(["align: no"])

        with pytest.raises(NotASetting):
            settings.reset(["align"], refuse)

        assert asked == [["align"]]
        assert (home / SETTINGS_FILE).read_bytes() == before

    def test_setting_that_was_never_set_is_reset_without_harm(self, settings: UserSettings) -> None:
        before = dict(settings.values)

        assert settings.reset(["detection.overlap_ratio"]) == ["detection.overlap_ratio"]
        assert settings.values == before

    @pytest.mark.parametrize(
        "key", ["align.nonsense", "nonsense", "home_dir", "align.torch_threads.x"]
    )
    def test_name_that_is_no_setting_is_refused(self, settings: UserSettings, key: str) -> None:
        before = dict(settings.values)

        with pytest.raises(NotASetting, match=key):
            settings.reset(["align.torch_threads", key])

        assert settings.values == before

    def test_default_of_a_setting_and_of_a_name_above_settings(
        self, settings: UserSettings
    ) -> None:
        defaults = BelljarConfig()

        assert settings.default_of("align.torch_threads") == defaults.align.torch_threads
        assert settings.default_of("align") == defaults.align.model_dump(mode="json")


class TestFileThatCannotBeRead:
    @pytest.mark.parametrize(
        ("content", "status"),
        [
            (b"{", "malformed"),
            (b"\xff\xfe", "malformed"),
            ([1, 2], "malformed"),
            ({"values": {}}, "malformed"),
            ({"schema_version": "1", "values": {}}, "malformed"),
            ({"schema_version": 0, "values": {"align": {"torch_threads": 2}}}, "malformed"),
            ({"schema_version": -1, "values": {}}, "malformed"),
            ({"schema_version": True, "values": {}}, "malformed"),
            ({"schema_version": 1, "values": []}, "malformed"),
            ({"schema_version": 1}, "malformed"),
            ({"schema_version": 2, "values": {"align": {"torch_threads": 2}}}, "newer_version"),
        ],
    )
    def test_defaults_are_used_and_the_file_is_left_as_it_is(
        self, home: Path, content: Any, status: str
    ) -> None:
        raw = _write(home, content)
        config = BelljarConfig(home_dir=home)

        settings = _settings(home)

        assert settings.status == status
        assert settings.problem is not None
        assert settings.problem.endswith("The defaults are used in their place.")
        assert settings.values == {}
        assert settings.applied(config) is config
        assert (home / SETTINGS_FILE).read_bytes() == raw
        assert _names(home) == [SETTINGS_FILE]

    def test_file_is_kept_aside_when_a_new_one_is_written(self, home: Path) -> None:
        raw = _write(home, {"schema_version": 2, "values": {"align": {"speed": "fast"}}})
        settings = _settings(home)

        settings.set({"align": {"torch_threads": 2}})

        assert (home / (SETTINGS_FILE + SET_ASIDE_SUFFIX)).read_bytes() == raw
        assert _file(home) == {"schema_version": 1, "values": {"align": {"torch_threads": 2}}}
        assert (settings.status, settings.problem) == ("ok", None)
        assert _settings(home).status == "ok"

    def test_change_is_laid_over_what_another_wrote_since_the_file_was_read(
        self, home: Path
    ) -> None:
        first, second = _settings(home), _settings(home)

        first.set({"align": {"torch_threads": 2}})
        second.set({"detection": {"tile_size": 512}})
        first.reset(["align.torch_threads"])
        second.set({"detection": {"overlap_ratio": 0.3}})

        assert _file(home)["values"] == {"detection": {"tile_size": 512, "overlap_ratio": 0.3}}
        assert second.values == _file(home)["values"]
        assert _lock_file(home).read_bytes() == b""

    def test_change_waits_for_the_one_another_is_making(
        self, home: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        first, second = _settings(home), _settings(home)
        writing, go_on = threading.Event(), threading.Event()
        write_durably = user_settings.write_durably

        def held(*args: Any, **kwargs: Any) -> Any:
            writing.set()
            assert go_on.wait(10)
            return write_durably(*args, **kwargs)

        monkeypatch.setattr(user_settings, "write_durably", held)
        slow = threading.Thread(target=first.set, args=({"align": {"torch_threads": 2}},))
        slow.start()
        assert writing.wait(10)
        monkeypatch.setattr(user_settings, "write_durably", write_durably)
        waiting = threading.Thread(target=second.set, args=({"detection": {"tile_size": 512}},))
        waiting.start()

        waiting.join(0.2)
        assert waiting.is_alive()
        assert not (home / SETTINGS_FILE).exists()
        go_on.set()
        slow.join(10)
        waiting.join(10)

        assert not waiting.is_alive()
        assert _file(home)["values"] == {
            "align": {"torch_threads": 2},
            "detection": {"tile_size": 512},
        }

    def test_values_set_by_two_at_once_are_all_kept(self, home: Path) -> None:
        def set_all(section: str, field: str, values: list[Any]) -> None:
            settings = _settings(home)
            for value in values:
                settings.set({section: {field: value}})

        threads = [
            threading.Thread(target=set_all, args=("align", "torch_threads", list(range(1, 21)))),
            threading.Thread(
                target=set_all, args=("detection", "tile_size", list(range(300, 320)))
            ),
        ]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(30)

        assert _file(home)["values"] == {
            "align": {"torch_threads": 20},
            "detection": {"tile_size": 319},
        }

    def test_home_that_cannot_hold_the_lock_is_an_error(self, tmp_path: Path) -> None:
        home = tmp_path / "home"
        settings = _settings(home)
        home.write_text("a file where the home should be")

        with pytest.raises(SettingsError, match="cannot be written"):
            settings.set({"align": {"torch_threads": 2}})

        assert home.read_text() == "a file where the home should be"

    def test_file_kept_aside_earlier_is_never_written_over(self, home: Path) -> None:
        kept = []
        for content in (b"{", b"[1]", b"not json"):
            kept.append(_write(home, content))
            _settings(home).set({"align": {"torch_threads": 2}})

        aside = home / (SETTINGS_FILE + SET_ASIDE_SUFFIX)
        assert [aside.read_bytes(), *(Path(f"{aside}.{n}").read_bytes() for n in (1, 2))] == kept
        assert len(_names(home)) == 4
        assert _settings(home).status == "ok"

    def test_two_that_read_the_same_bad_file_set_it_aside_once_and_keep_both_values(
        self, home: Path
    ) -> None:
        raw = _write(home, b"{")
        first, second = _settings(home), _settings(home)

        first.set({"align": {"torch_threads": 2}})
        second.set({"detection": {"tile_size": 512}})

        both = {"align": {"torch_threads": 2}, "detection": {"tile_size": 512}}
        assert _file(home)["values"] == second.values == both
        assert second.status == "ok"
        assert _names(home) == [
            SETTINGS_FILE,
            SETTINGS_FILE + SET_ASIDE_SUFFIX,
        ]
        assert (home / (SETTINGS_FILE + SET_ASIDE_SUFFIX)).read_bytes() == raw

    def test_bad_file_that_took_the_place_of_the_one_read_is_kept_aside_itself(
        self, home: Path
    ) -> None:
        _write(home, b"{")
        settings = _settings(home)
        (home / SETTINGS_FILE).unlink()
        newer = _write(home, b"[1, 2, 3]")

        settings.set({"align": {"torch_threads": 2}})

        assert (home / (SETTINGS_FILE + SET_ASIDE_SUFFIX)).read_bytes() == newer
        assert _file(home)["values"] == {"align": {"torch_threads": 2}}

    def test_file_that_keeps_being_changed_is_an_error_and_is_left(
        self, home: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        raw = _write(home, b"{")
        settings = _settings(home)
        monkeypatch.setattr(user_settings, "file_token", lambda status: (next(numbers), 0, 0))
        numbers = iter(range(1000))

        with pytest.raises(SettingsError, match="keeps being changed"):
            settings.set({"align": {"torch_threads": 2}})

        assert _names(home) == [SETTINGS_FILE]
        assert (home / SETTINGS_FILE).read_bytes() == raw

    def test_file_that_cannot_be_read_is_reported_and_kept_aside(self, home: Path) -> None:
        (home / SETTINGS_FILE).mkdir(parents=True)
        (home / SETTINGS_FILE / "inside").write_text("kept")
        settings = _settings(home)
        assert settings.status == "unreadable"

        settings.set({"align": {"torch_threads": 2}})

        assert (home / (SETTINGS_FILE + SET_ASIDE_SUFFIX) / "inside").read_text() == "kept"
        assert _file(home)["values"] == {"align": {"torch_threads": 2}}

    def test_write_that_fails_after_the_file_was_kept_aside_leaves_it_and_a_retry_works(
        self, home: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        raw = _write(home, b"{")
        settings = _settings(home)

        def refused(*args: Any) -> None:
            raise PermissionError("the file is in use")

        with monkeypatch.context() as patched:
            patched.setattr(os, "replace", refused)
            patched.setattr(atomic.time, "sleep", lambda seconds: None)
            with pytest.raises(SettingsError):
                settings.set({"align": {"torch_threads": 2}})

        assert (home / SETTINGS_FILE).read_bytes() == raw
        assert (home / (SETTINGS_FILE + SET_ASIDE_SUFFIX)).read_bytes() == raw
        assert (settings.status, settings.values) == ("malformed", {})
        assert _settings(home).status == "malformed"

        settings.set({"align": {"torch_threads": 2}})

        assert _file(home)["values"] == {"align": {"torch_threads": 2}}
        assert (home / (SETTINGS_FILE + SET_ASIDE_SUFFIX)).read_bytes() == raw
        assert _names(home) == [
            SETTINGS_FILE,
            SETTINGS_FILE + SET_ASIDE_SUFFIX,
        ]

    @pytest.mark.parametrize("failing", ["temp", "keep"])
    def test_file_that_cannot_be_kept_aside_is_not_written_over(
        self, home: Path, monkeypatch: pytest.MonkeyPatch, failing: str
    ) -> None:
        raw = _write(home, b"{")
        settings = _settings(home)

        def refused(*args: Any, **kwargs: Any) -> None:
            raise OSError(errno.ENOSPC, "No space left on device")

        if failing == "temp":
            monkeypatch.setattr(atomic, "open", refused, raising=False)
        else:
            monkeypatch.setattr(user_settings, "_keep", refused)

        with pytest.raises(SettingsError):
            settings.set({"align": {"torch_threads": 2}})

        assert _names(home) == [SETTINGS_FILE]
        assert (home / SETTINGS_FILE).read_bytes() == raw
        assert (settings.status, settings.values) == ("malformed", {})

    def test_file_is_kept_aside_as_a_copy_where_a_file_has_one_name_only(
        self, home: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        raw = _write(home, b"{")
        settings = _settings(home)

        def unsupported(*args: Any, **kwargs: Any) -> None:
            raise OSError(errno.ENOTSUP, "Operation not supported")

        monkeypatch.setattr(os, "link", unsupported)

        settings.set({"align": {"torch_threads": 2}})

        assert (home / (SETTINGS_FILE + SET_ASIDE_SUFFIX)).read_bytes() == raw
        assert _file(home)["values"] == {"align": {"torch_threads": 2}}

    def test_file_that_is_gone_when_a_new_one_is_written_is_nothing_to_keep(
        self, home: Path
    ) -> None:
        _write(home, b"{")
        settings = _settings(home)
        (home / SETTINGS_FILE).unlink()

        settings.set({"align": {"torch_threads": 2}})

        assert _names(home) == [SETTINGS_FILE]
        assert settings.status == "ok"

    def test_values_that_are_no_settings_are_left_out_and_the_rest_are_in_force(
        self, home: Path
    ) -> None:
        raw = _write(
            home,
            {
                "schema_version": 1,
                "values": {
                    "align": {"torch_threads": 2, "retired_setting": True},
                    "detection": {"tile_size": "wide"},
                    "home_dir": "/elsewhere",
                },
            },
        )

        settings = _settings(home)

        assert settings.status == "invalid"
        assert settings.values == {"align": {"torch_threads": 2}}
        assert settings.problem is not None
        for named in ("align.retired_setting", "detection.tile_size", "home_dir"):
            assert named in settings.problem
        assert (home / SETTINGS_FILE).read_bytes() == raw

        settings.set({"detection": {"tile_size": 512}})

        assert (home / (SETTINGS_FILE + SET_ASIDE_SUFFIX)).read_bytes() == raw
        assert _file(home)["values"] == {
            "align": {"torch_threads": 2},
            "detection": {"tile_size": 512},
        }

    def test_values_the_file_does_not_keep_are_left_out_of_what_is_in_force(
        self, home: Path
    ) -> None:
        _write(
            home,
            {
                "schema_version": 1,
                "values": {
                    "training": {"gcs_checkpoint_bucket": "gs://mine"},
                    "estimation": {"data_generation": {"num_samples": 3}, "input_size": 128},
                },
            },
        )

        settings = _settings(home)
        applied = settings.applied(BelljarConfig(home_dir=home))

        assert settings.status == "invalid"
        assert settings.values == {"estimation": {"input_size": 128}}
        assert "training: is not kept" in (settings.problem or "")
        assert "estimation.data_generation: is not kept" in (settings.problem or "")
        assert applied.training == BelljarConfig().training
        assert applied.estimation.data_generation.num_samples != 3

    def test_values_that_do_not_go_together_are_left_out_together(self, home: Path) -> None:
        _write(
            home,
            {
                "schema_version": 1,
                "values": {
                    "atlas": {"reference_name": "no_such_reference"},
                    "align": {"torch_threads": 2},
                },
            },
        )

        settings = _settings(home)

        assert settings.status == "invalid"
        assert settings.values == {"align": {"torch_threads": 2}}
