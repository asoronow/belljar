"""How the JSON-RPC server reads, queues, reports, cancels and shuts down.

The threading tests run a server on a thread of the test and drive it with
jobs that are held until the test releases them, so that every step of a test
waits for a frame or an event and none for the clock. The tests of the standard streams and of what
the server imports run the real process.
"""

from __future__ import annotations

import contextlib
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest
import tifffile as tiff

import belljar
from belljar.atlas import files as atlas_files
from belljar.io.project import Project
from belljar.pipeline import max_projection
from belljar.registration import weights
from belljar.server import (
    ETA_WINDOW,
    INTERNAL_ERROR,
    BelljarServer,
    InvalidParams,
    SectionEta,
    _response_line,
)
from tests.server_client import TIME_LIMIT, Client, HeldJob

if TYPE_CHECKING:
    from collections.abc import Iterator

    from belljar.pipeline.progress import Progress
    from tests.weights_source import LocalSource

HEAVY_MODULES = [
    "torch",
    "torchvision",
    "timm",
    "segment_anything",
    "cv2",
    "SimpleITK",
    "scipy",
    "skimage",
    "brainglobe_atlasapi",
    "nrrd",
    "tifffile",
]
CANCELLED = {"code": -32800, "message": "Request cancelled"}


@pytest.fixture
def server() -> BelljarServer:
    return BelljarServer()


@pytest.fixture
def client(server: BelljarServer) -> Iterator[Client]:
    with Client(server) as client:
        yield client


def _held(server: BelljarServer, method: str, result: Any = "done") -> HeldJob:
    job = HeldJob(result)
    server.register_job(method, job.accept)
    return job


def _result(request_id: Any, result: Any) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "result": result, "id": request_id}


def _error(request_id: Any, error: dict[str, Any]) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "error": error, "id": request_id}


class TestErrors:
    def test_line_that_is_not_json_is_a_parse_error_with_a_null_id(self, client: Client) -> None:
        client.send_line("{not json")
        response = client.response()

        assert response["error"]["code"] == -32700
        assert response["error"]["message"].startswith("Parse error: ")
        assert response["id"] is None

    @pytest.mark.parametrize(
        "line",
        ['{"jsonrpc": "2.0", "id": 1, "method": "ping", "params": {"x": NaN}}', "[" * 100_000],
        ids=["a number that is not JSON", "nested deeper than can be read"],
    )
    def test_line_that_is_not_strict_json_is_a_parse_error(self, client: Client, line: str) -> None:
        client.send_line(line)

        assert client.response()["error"]["code"] == -32700
        assert client.call("ping")["result"] == "pong"

    def test_bytes_that_are_not_utf8_are_a_parse_error(self, server: BelljarServer) -> None:
        frames = _Lines()

        server.run([b'{"jsonrpc": "2.0", "id": 1, "method": "\xff"}\n'], frames)

        (response,) = frames.parsed()
        assert response["error"]["code"] == -32700
        assert response["id"] is None

    def test_requests_are_read_as_utf8_bytes_too(self, server: BelljarServer) -> None:
        frames = _Lines()
        echoed: list[Any] = []
        server.register_control("test.echo", echoed.append)
        request = {"jsonrpc": "2.0", "id": "é", "method": "test.echo", "params": {"dir": "/μm"}}

        server.run([json.dumps(request, ensure_ascii=False).encode("utf-8") + b"\r\n"], frames)

        assert echoed == [{"dir": "/μm"}]
        assert frames.parsed() == [_result("é", None)]

    def test_blank_lines_are_passed_over(self, client: Client) -> None:
        client.send_line("")
        client.send_line("   ")

        assert client.call("ping")["result"] == "pong"

    def test_unknown_method_is_method_not_found(self, client: Client) -> None:
        response = client.call("pipeline.nonsense")

        assert response["error"] == {
            "code": -32601,
            "message": "Method not found: pipeline.nonsense",
        }

    def test_params_that_do_not_fit_are_invalid_params_with_a_line_per_problem(
        self, client: Client
    ) -> None:
        response = client.call("pipeline.sharpen", {"input_dir": "/i", "radius": "wide"})

        assert response["error"]["code"] == -32602
        assert response["error"]["message"] == (
            "Invalid params for pipeline.sharpen: output_dir: Field required; radius: Input "
            "should be a valid number, unable to parse string as a number"
        )
        assert response["error"]["data"].splitlines() == [
            "output_dir: Field required",
            "radius: Input should be a valid number, unable to parse string as a number",
        ]

    @pytest.mark.parametrize(
        "request_,problem",
        [
            ({"id": 1, "method": "ping"}, 'jsonrpc must be "2.0"'),
            ({"jsonrpc": "1.0", "id": 1, "method": "ping"}, 'jsonrpc must be "2.0"'),
            ({"jsonrpc": "2.0", "id": 1, "method": 5}, "method must be a string"),
            ({"jsonrpc": "2.0", "id": 1}, "method must be a string"),
            (
                {"jsonrpc": "2.0", "id": 1, "method": "ping", "params": "x"},
                "params must be an object or array",
            ),
        ],
    )
    def test_object_that_is_not_a_request_is_an_invalid_request_under_its_id(
        self, client: Client, request_: dict[str, Any], problem: str
    ) -> None:
        assert client.exchange(request_) == _error(
            1, {"code": -32600, "message": f"Invalid Request: {problem}"}
        )

    @pytest.mark.parametrize("method", ["ping", "test.job"])
    @pytest.mark.parametrize(
        "bad_id",
        [
            "1e999",
            "-1e999",
            "1.5",
            "1.0",
            "1e2",
            "true",
            "123456789012345678901234567890",
            "9007199254740992",
            "-9007199254740992",
            '{"a": 1}',
            "[1]",
        ],
    )
    def test_id_that_is_no_string_and_no_integer_a_client_holds_exactly_is_an_invalid_request(
        self, server: BelljarServer, client: Client, bad_id: str, method: str
    ) -> None:
        job = _held(server, "test.job")

        client.send_line(f'{{"jsonrpc": "2.0", "id": {bad_id}, "method": "{method}"}}')
        refused = client.response()

        assert refused == _error(
            None,
            {
                "code": -32600,
                "message": "Invalid Request: id must be a string, or an integer from "
                "-9007199254740991 to 9007199254740991",
            },
        )
        assert client.call("ping")["result"] == "pong"
        assert job.ran is False

    @pytest.mark.parametrize(
        "good_id", ["0", "-7", "9007199254740991", "-9007199254740991", '"1e999"', '"1.0"', '""']
    )
    def test_string_and_integer_ids_come_back_as_they_were_sent(
        self, server: BelljarServer, client: Client, good_id: str
    ) -> None:
        _held(server, "test.job").release.set()

        for method, result in (("ping", "pong"), ("test.job", "done")):
            client.send_line(f'{{"jsonrpc": "2.0", "id": {good_id}, "method": "{method}"}}')

            assert client.response() == _result(json.loads(good_id), result)

    def test_request_that_is_not_a_request_object_is_answered_even_without_an_id(
        self, client: Client
    ) -> None:
        response = client.exchange({"jsonrpc": "2.0", "method": 1, "params": "bar"})

        assert response["error"]["code"] == -32600
        assert response["id"] is None

    def test_job_request_without_an_id_is_not_run_and_is_answered_with_a_null_id(
        self, server: BelljarServer, client: Client
    ) -> None:
        job = _held(server, "test.job")

        for request in (
            {"jsonrpc": "2.0", "method": "test.job"},
            {"jsonrpc": "2.0", "method": "test.job", "id": None},
        ):
            assert client.exchange(request) == _error(
                None,
                {
                    "code": -32600,
                    "message": "Invalid Request: test.job runs as a job, and a job request "
                    "needs an id",
                },
            )
        assert client.call("ping")["result"] == "pong"
        assert job.ran is False

    def test_job_request_under_the_id_of_a_job_in_progress_is_refused_and_the_id_is_free_after(
        self, server: BelljarServer, client: Client
    ) -> None:
        job = _held(server, "test.job")
        client.request("test.job", request_id="a")
        job.wait_until_held()

        client.request("test.job", request_id="a")
        refused = client.response()
        job.release.set()
        finished = client.response()
        client.request("test.job", request_id="a")
        again = client.response()

        assert refused == _error(
            "a",
            {
                "code": -32600,
                "message": "Invalid Request: a job with the id 'a' is still queued or running",
            },
        )
        assert finished == again == _result("a", "done")

    def test_control_request_may_carry_the_id_of_a_job_in_progress(
        self, server: BelljarServer, client: Client
    ) -> None:
        job = _held(server, "test.job")
        client.request("test.job", request_id=7)
        job.wait_until_held()

        client.request("ping", request_id=7)
        answered = client.response()
        job.release.set()

        assert answered == _result(7, "pong")
        assert client.response() == _result(7, "done")

    def test_exception_in_a_job_is_an_internal_error_with_its_type_and_traceback(
        self, server: BelljarServer, client: Client, caplog: pytest.LogCaptureFixture
    ) -> None:
        def failing(progress: Progress) -> None:
            raise LookupError("no such thing")

        server.register_job("test.failing", lambda params: failing)

        response = client.call("test.failing")

        assert response["error"]["code"] == -32603
        assert response["error"]["message"] == "no such thing"
        assert response["error"]["data"]["type"] == "LookupError"
        assert "LookupError: no such thing" in response["error"]["data"]["traceback"]
        assert 'raise LookupError("no such thing")' in response["error"]["data"]["traceback"]
        assert "Error handling test.failing" in caplog.text
        assert client.call("ping")["result"] == "pong"

    def test_exception_in_a_control_method_is_an_internal_error(
        self, server: BelljarServer, client: Client
    ) -> None:
        def failing(params: Any) -> None:
            raise RuntimeError

        server.register_control("test.failing", failing)

        response = client.call("test.failing")

        assert response["error"]["code"] == -32603
        assert response["error"]["message"] == "RuntimeError"
        assert response["error"]["data"]["type"] == "RuntimeError"
        assert client.call("ping")["result"] == "pong"

    @pytest.mark.parametrize("register", ["register_control", "register_job"])
    def test_result_json_has_no_form_for_is_an_internal_error(
        self, server: BelljarServer, client: Client, register: str
    ) -> None:
        handlers = {
            "register_control": lambda params: {"where": Path("/a")},
            "register_job": lambda params: lambda progress: {"score": float("nan")},
        }
        getattr(server, register)("test.unsendable", handlers[register])

        response = client.call("test.unsendable")

        assert response["error"]["code"] == -32603
        assert response["error"]["message"].startswith(
            "The response to test.unsendable cannot be sent as JSON: "
        )
        assert response["error"]["data"]["type"] in ("TypeError", "ValueError")
        assert client.call("ping")["result"] == "pong"
        assert client.call("cancel", {"id": response["id"]})["result"] == {"cancelled": False}

    @pytest.mark.parametrize("register", ["register_control", "register_job"])
    def test_error_json_has_no_form_for_is_an_internal_error_made_of_text(
        self,
        server: BelljarServer,
        client: Client,
        register: str,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        def refusing(params_or_progress: Any) -> None:
            raise InvalidParams("refused", data={1, 2})

        handlers = {"register_control": refusing, "register_job": lambda params: refusing}
        getattr(server, register)("test.unsendable", handlers[register])

        response = client.call("test.unsendable")

        assert response["error"]["code"] == -32603
        assert response["error"]["data"]["type"] == "TypeError"
        assert "The response to test.unsendable cannot be encoded" in caplog.text
        assert client.call("ping")["result"] == "pong"
        assert client.call("cancel", {"id": response["id"]})["result"] == {"cancelled": False}

    def test_response_whose_id_cannot_be_encoded_either_is_logged_and_not_sent(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        line = _response_line({"jsonrpc": "2.0", "result": {1, 2}, "id": float("inf")}, "ping")

        assert line is None
        assert "The response to ping cannot be encoded" in caplog.text
        assert "No response to ping is sent" in caplog.text

    def test_job_that_exits_the_interpreter_is_answered_and_the_worker_goes_on(
        self, server: BelljarServer, client: Client
    ) -> None:
        def exiting(progress: Progress) -> None:
            sys.exit(3)

        server.register_job("test.exiting", lambda params: exiting)
        job = _held(server, "test.job")

        response = client.call("test.exiting")
        job.release.set()

        assert response["error"]["code"] == -32603
        assert response["error"]["data"]["type"] == "SystemExit"
        assert client.call("test.job")["result"] == "done"

    def test_invalid_params_raised_by_a_job_at_work_are_invalid_params(
        self, server: BelljarServer, client: Client
    ) -> None:
        def refusing(progress: Progress) -> None:
            raise InvalidParams("the folder is empty", data="input_dir: empty")

        server.register_job("test.refusing", lambda params: refusing)

        assert client.call("test.refusing")["error"] == {
            "code": -32602,
            "message": "the folder is empty",
            "data": "input_dir: empty",
        }

    def test_method_cannot_be_registered_twice_or_under_a_name_the_server_keeps(self) -> None:
        server = BelljarServer()

        for taken in ("ping", "models.fetch", "cancel", "shutdown"):
            with pytest.raises(ValueError, match=f"{taken} is already registered"):
                server.register_control(taken, lambda params: None)
            with pytest.raises(ValueError, match=f"{taken} is already registered"):
                server.register_job(taken, lambda params: lambda progress: None)


class _Lines:
    """A frame stream that keeps what is written to it."""

    def __init__(self) -> None:
        self.text = ""

    def write(self, text: str) -> int:
        self.text += text
        return len(text)

    def flush(self) -> None:
        return

    def parsed(self) -> list[dict[str, Any]]:
        assert self.text == "" or self.text.endswith("\n")
        return [json.loads(line) for line in self.text.splitlines()]


class TestReaderAndWorker:
    def test_control_methods_are_answered_while_a_job_runs(
        self, server: BelljarServer, client: Client, tmp_path: Path
    ) -> None:
        job = _held(server, "test.job")
        job_id = client.request("test.job")
        job.wait_until_held()

        answers = [
            client.call("ping")["result"],
            client.call("config.get")["result"]["align"]["torch_threads"],
            client.call("config.set", {"align": {"torch_threads": 2}})["result"]["align"][
                "torch_threads"
            ],
            client.call("models.status")["result"]["models_dir"],
            client.call(
                "pipeline.validate",
                {"step": "sharpen", "params": {"input_dir": str(tmp_path), "output_dir": "/o"}},
            )["result"]["valid"],
        ]
        still_held = not job.finished
        job.release.set()

        assert answers == ["pong", 4, 2, str(server.config.models_dir), True]
        assert still_held
        assert client.response() == _result(job_id, "done")

    def test_jobs_run_one_at_a_time_in_the_order_their_requests_arrived(
        self, server: BelljarServer, client: Client
    ) -> None:
        running = 0
        most_at_once = 0
        order: list[str] = []
        release = threading.Event()

        def accept(params: dict[str, str]) -> Any:
            def run(progress: Progress) -> str:
                nonlocal running, most_at_once
                running += 1
                most_at_once = max(most_at_once, running)
                assert release.wait(TIME_LIMIT)
                order.append(params["name"])
                running -= 1
                return params["name"]

            return run

        server.register_job("test.job", accept)
        ids = [client.request("test.job", {"name": name}) for name in "abcde"]
        # Every request has been read once the ping sent after them is answered.
        assert client.call("ping")["result"] == "pong"
        release.set()
        responses = [client.response() for _ in ids]

        assert responses == [_result(ids[index], name) for index, name in enumerate("abcde")]
        assert order == list("abcde")
        assert most_at_once == 1

    def test_job_runs_on_the_settings_in_force_when_its_request_was_read(
        self, server: BelljarServer, client: Client, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from belljar.pipeline.collate import CollateStep
        from belljar.types import StepResult

        ran_with: list[int] = []

        def run(step: CollateStep, progress: Progress, params: Any) -> StepResult:
            ran_with.append(step.config.align.torch_threads)
            return StepResult(success=True)

        monkeypatch.setattr(CollateStep, "run", run)
        job = _held(server, "test.job")
        client.request("test.job")
        job.wait_until_held()
        collate = {"input_csv": "/c", "output_dir": "/o"}

        first = client.request("pipeline.collate", collate)
        assert client.call("config.set", {"align": {"torch_threads": 2}})["result"]
        second = client.request("pipeline.collate", collate)
        job.release.set()
        responses = [client.response() for _ in range(3)]

        assert [response["id"] for response in responses[1:]] == [first, second]
        assert ran_with == [4, 2]

    def test_params_of_a_job_are_refused_at_once_while_another_job_runs(
        self, server: BelljarServer, client: Client
    ) -> None:
        job = _held(server, "test.job")
        job_id = client.request("test.job")
        job.wait_until_held()

        refused = client.call("pipeline.count", {"output_dir": "/o"})
        job.release.set()

        assert refused["error"]["code"] == -32602
        assert client.response() == _result(job_id, "done")

    def test_frame_of_one_thread_is_not_written_into_the_line_of_the_other(
        self, server: BelljarServer
    ) -> None:
        frames = _HeldMidLine()

        def reporting(progress: Progress) -> str:
            progress.report(0, 1, "Half of this line is written when the ping is answered")
            return "done"

        def lines() -> Iterator[str]:
            yield _request_line("job", "test.reporting")
            assert frames.mid_line.wait(TIME_LIMIT)
            yield _request_line("ping", "ping")

        server.register_job("test.reporting", lambda params: reporting)

        server.run(lines(), frames)

        assert not frames.second_writer.is_set()
        parsed = frames.parsed()
        assert parsed[0]["method"] == "progress"
        assert sorted(frame["id"] for frame in parsed if "id" in frame) == ["job", "ping"]


class _HeldMidLine(_Lines):
    """A frame stream that stops half way through its first line to see who else writes.

    The thread that writes the first line waits, with half of it written, for
    a second thread to come in. One that does is let through, which cuts the
    line in two; the server's writer keeps it out, and the wait runs out. The
    wait is the time the test gives a broken writer to show itself and
    decides nothing else.

    Attributes:
        mid_line: Set when half of the first line is written.
        second_writer: Set when a thread writes while that line is unfinished.
    """

    LOOKS_FOR = 0.3

    def __init__(self) -> None:
        super().__init__()
        self.mid_line = threading.Event()
        self.second_writer = threading.Event()
        self._unfinished = False

    def write(self, text: str) -> int:
        if self._unfinished:
            self.second_writer.set()
        if self.mid_line.is_set():
            return super().write(text)
        half = len(text) // 2
        self._unfinished = True
        super().write(text[:half])
        self.mid_line.set()
        self.second_writer.wait(self.LOOKS_FOR)
        super().write(text[half:])
        self._unfinished = False
        return len(text)


class TestNotReady:
    """What is answered when a request finds an atlas or a weight file not ready."""

    @staticmethod
    def _answer(server: BelljarServer, client: Client, error: Exception) -> dict[str, Any]:
        def raises(progress: Progress) -> None:
            raise error

        server.register_job("test.raises", lambda params: raises)
        answer = client.call("test.raises")["error"]
        assert answer["code"] == INTERNAL_ERROR
        assert answer["data"]["type"] == type(error).__name__
        assert answer["data"]["detail"] == str(error)
        assert "belljar " not in answer["message"] and "`" not in answer["message"]
        return answer

    def test_missing_weight_file_is_told_in_a_sentence_with_its_reason(
        self, server: BelljarServer, client: Client
    ) -> None:
        error = weights.WeightsUnavailableError(
            "sam_vit_b.pth is not in /m. Run `belljar models fetch`.", weights.SAM_VIT_B
        )

        answer = self._answer(server, client, error)

        assert answer["message"] == (
            f"The model {weights.SAM_VIT_B.title} is not ready on this machine."
        )
        assert (answer["data"]["reason"], answer["data"]["file"]) == (
            "weights_missing",
            "sam_vit_b",
        )

    def test_weight_file_that_is_another_is_told_as_a_mismatch(
        self, server: BelljarServer, client: Client
    ) -> None:
        error = weights.WeightsMismatchError(
            "/m/sam_vit_b.pth is not the registered file. Run `belljar models fetch`.",
            weights.SAM_VIT_B,
            None,
            3,
        )

        answer = self._answer(server, client, error)

        assert answer["message"] == (
            f"The file of the model {weights.SAM_VIT_B.title} is not the one Belljar expects."
        )
        assert answer["data"]["reason"] == "weights_mismatch"

    @pytest.mark.parametrize("missing", [True, False])
    def test_file_of_the_adult_atlas_is_told_with_its_age_range(
        self, server: BelljarServer, client: Client, missing: bool
    ) -> None:
        file = atlas_files.ANNOTATION_2022
        error: Exception = (
            atlas_files.AtlasFileUnavailableError("Run `belljar atlas fetch`.", file)
            if missing
            else atlas_files.AtlasFileMismatchError("Run `belljar atlas fetch`.", file, None, 3)
        )

        answer = self._answer(server, client, error)

        assert answer["data"]["reason"] == ("atlas_missing" if missing else "atlas_mismatch")
        assert (answer["data"]["age_range"], answer["data"]["file"]) == ("adult", file.name)
        assert "adult" in answer["message"]

    def test_brainglobe_atlas_of_no_age_range_is_told_by_its_name(
        self, server: BelljarServer, client: Client
    ) -> None:
        from belljar.atlas.provider import AtlasUnavailableError

        error = AtlasUnavailableError("Run belljar atlas fetch under ...", "kim_mouse_25um")

        answer = self._answer(server, client, error)

        assert answer["message"] == "The atlas kim_mouse_25um is not ready on this machine."
        assert answer["data"]["reason"] == "atlas_missing"
        assert (answer["data"]["age_range"], answer["data"]["atlas_name"]) == (
            None,
            "kim_mouse_25um",
        )

    def test_any_other_error_keeps_its_message_and_has_no_reason(
        self, server: BelljarServer, client: Client
    ) -> None:
        def raises(progress: Progress) -> None:
            raise OSError("the disk is full")

        server.register_job("test.raises", lambda params: raises)

        answer = client.call("test.raises")["error"]

        assert answer["message"] == "the disk is full"
        assert sorted(answer["data"]) == ["traceback", "type"]


class TestProgress:
    def test_job_tells_that_it_was_taken_up_before_anything_else_of_it(
        self, server: BelljarServer, client: Client
    ) -> None:
        server.register_job("test.silent", lambda params: lambda progress: "done")
        request_id = client.request("test.silent")

        assert [client.read() for _ in range(2)] == [
            {
                "jsonrpc": "2.0",
                "method": "progress",
                "params": {
                    "id": request_id,
                    "current": 0,
                    "total": 0,
                    "message": "Started",
                    "section": None,
                    "eta_seconds": None,
                    "started": True,
                },
            },
            _result(request_id, "done"),
        ]

    def test_queued_job_tells_nothing_until_the_job_before_it_is_over(
        self, server: BelljarServer, client: Client
    ) -> None:
        first = _held(server, "test.first")
        server.register_job("test.second", lambda params: lambda progress: "done")
        first_id = client.request("test.first")
        first.wait_until_held()
        second_id = client.request("test.second")
        client.call("ping")

        queued = client.starts(second_id)
        first.release.set()
        answers = [client.response(), client.response()]

        assert queued == []
        assert [answer["id"] for answer in answers] == [first_id, second_id]
        assert len(client.starts(first_id)) == len(client.starts(second_id)) == 1
        methods = [sent.get("params", {}).get("id") for sent in client.notifications]
        assert methods.index(second_id) > methods.index(first_id)

    def test_job_cancelled_while_queued_never_tells_that_it_was_taken_up(
        self, server: BelljarServer, client: Client
    ) -> None:
        first = _held(server, "test.first")
        second = _held(server, "test.second")
        client.request("test.first")
        first.wait_until_held()
        second_id = client.request("test.second")

        client.request("cancel", {"id": second_id})
        dropped = sorted(client.response()["id"] for _ in range(2))
        first.release.set()
        client.response()
        client.call("ping")

        assert second_id in dropped
        assert client.starts(second_id) == [] and second.ran is False

    def test_notifications_carry_the_id_and_precede_the_response(
        self, server: BelljarServer, client: Client
    ) -> None:
        def reporting(progress: Progress) -> str:
            progress.report(0, 2, "Fetching")
            progress.report(5, 2, "More than was promised")
            return "done"

        server.register_job("test.reporting", lambda params: reporting)
        request_id = client.request("test.reporting")

        assert [client.read() for _ in range(4)] == [
            {
                "jsonrpc": "2.0",
                "method": "progress",
                "params": {
                    "id": request_id,
                    "current": 0,
                    "total": 0,
                    "message": "Started",
                    "section": None,
                    "eta_seconds": None,
                    "started": True,
                },
            },
            {
                "jsonrpc": "2.0",
                "method": "progress",
                "params": {
                    "id": request_id,
                    "current": 0,
                    "total": 2,
                    "message": "Fetching",
                    "section": None,
                    "eta_seconds": None,
                },
            },
            {
                "jsonrpc": "2.0",
                "method": "progress",
                "params": {
                    "id": request_id,
                    "current": 2,
                    "total": 2,
                    "message": "More than was promised",
                    "section": None,
                    "eta_seconds": None,
                },
            },
            _result(request_id, "done"),
        ]

    def test_report_json_has_no_form_for_is_left_out_and_the_job_goes_on(
        self, server: BelljarServer, client: Client, caplog: pytest.LogCaptureFixture
    ) -> None:
        def reporting(progress: Progress) -> str:
            progress.report(0, 2, "Sent")
            progress.report(1, float("inf"), "Left out")
            return "done"

        server.register_job("test.reporting", lambda params: reporting)

        response = client.call("test.reporting")

        assert response["result"] == "done"
        assert [report["message"] for report in client.progress(response["id"])] == ["Sent"]
        assert "A progress report cannot be encoded and is not sent" in caplog.text

    def test_step_reports_each_section_by_name_with_the_time_left_once_one_has_finished(
        self, client: Client, tmp_path: Path
    ) -> None:
        for name in ("s1", "s2", "s3"):
            tiff.imwrite(tmp_path / f"{name}.tif", np.zeros((2, 8, 8), dtype=np.uint8))

        response = client.call(
            "pipeline.max_projection",
            {"input_dir": str(tmp_path), "output_dir": str(tmp_path / "out")},
        )

        assert response["result"]["metrics"] == {"files_processed": 3, "files_total": 3}
        sent = client.progress(response["id"])
        assert [(report["current"], report["total"], report["section"]) for report in sent] == [
            (0, 3, "s1"),
            (1, 3, "s2"),
            (2, 3, "s3"),
            (3, 3, None),
        ]
        assert [report["message"] for report in sent] == [
            "Processing s1.tif",
            "Processing s2.tif",
            "Processing s3.tif",
            "Done",
        ]
        assert sent[0]["eta_seconds"] is None
        assert all(
            isinstance(report["eta_seconds"], float) and report["eta_seconds"] >= 0
            for report in sent[1:3]
        )
        assert sent[3]["eta_seconds"] is None


class TestSectionEta:
    def test_there_is_no_estimate_until_a_section_has_finished(self) -> None:
        eta = SectionEta()

        assert eta.update(0, 10, now=100.0) is None
        assert eta.update(0, 10, now=130.0) is None

    def test_estimate_is_the_time_of_a_section_times_the_sections_left(self) -> None:
        eta = SectionEta()
        eta.update(0, 10, now=100.0)

        assert eta.update(1, 10, now=104.0) == 36.0
        assert eta.update(1, 10, now=110.0) == 36.0
        assert eta.update(2, 10, now=110.0) == 40.0

    def test_estimate_is_the_mean_of_the_last_sections_of_the_window_only(self) -> None:
        eta = SectionEta()
        now = 0.0
        eta.update(0, 100, now)
        # A slow start that the window leaves behind.
        for finished in range(1, 4):
            now += 100.0
            eta.update(finished, 100, now)
        for finished in range(4, 4 + ETA_WINDOW):
            now += 2.0
            left = eta.update(finished, 100, now)

        assert ETA_WINDOW == 5
        assert left == 2.0 * (100 - 8)

    def test_sections_reported_together_share_the_time_between_the_reports(self) -> None:
        eta = SectionEta()
        eta.update(0, 10, now=0.0)

        assert eta.update(4, 10, now=20.0) == 30.0

    def test_estimate_is_zero_when_no_section_is_left_and_starts_again_with_a_new_run(
        self,
    ) -> None:
        eta = SectionEta()
        eta.update(0, 2, now=0.0)
        eta.update(1, 2, now=3.0)

        assert eta.update(2, 2, now=6.0) == 0.0
        assert eta.update(0, 2, now=50.0) is None
        assert eta.update(1, 2, now=51.0) == 1.0


class TestCancel:
    @pytest.fixture
    def stacks(self, tmp_path: Path) -> Path:
        folder = tmp_path / "stacks"
        folder.mkdir()
        for name in ("s1", "s2", "s3"):
            tiff.imwrite(folder / f"{name}.tif", np.ones((2, 8, 8), dtype=np.uint8))
        return folder

    def test_cancel_of_a_running_step_stops_it_before_its_next_section(
        self, client: Client, stacks: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        in_the_second = threading.Event()
        go_on = threading.Event()
        project = max_projection.max_project_file

        def stopping_in_the_second(path: Path) -> Any:
            if path.name == "s2.tif":
                in_the_second.set()
                assert go_on.wait(TIME_LIMIT)
            return project(path)

        monkeypatch.setattr(max_projection, "max_project_file", stopping_in_the_second)
        out = tmp_path / "out"
        job_id = client.request(
            "pipeline.max_projection", {"input_dir": str(stacks), "output_dir": str(out)}
        )
        assert in_the_second.wait(TIME_LIMIT)

        cancel_id = client.request("cancel", {"id": job_id})
        cancelled = client.response()
        go_on.set()
        stopped = client.response()

        assert cancelled == _result(cancel_id, {"cancelled": True})
        assert stopped == _error(job_id, CANCELLED)
        assert [report["section"] for report in client.progress(job_id)] == ["s1", "s2"]
        assert sorted(path.name for path in out.iterdir()) == ["s1.tif", "s2.tif"]
        assert tiff.imread(out / "s2.tif").shape == (8, 8)
        assert client.call("cancel", {"id": job_id})["result"] == {"cancelled": False}

    def test_cancel_of_a_queued_job_drops_it_and_answers_it_at_once(
        self, server: BelljarServer, client: Client
    ) -> None:
        running = _held(server, "test.running")
        queued = _held(server, "test.queued")
        running_id = client.request("test.running")
        running.wait_until_held()
        queued_id = client.request("test.queued")

        cancel_id = client.request("cancel", {"id": queued_id})
        dropped, cancelled = client.response(), client.response()
        running.release.set()
        queued.release.set()
        finished = client.response()

        assert dropped == _error(queued_id, CANCELLED)
        assert cancelled == _result(cancel_id, {"cancelled": True})
        assert finished == _result(running_id, "done")
        assert client.call("ping")["result"] == "pong"
        assert queued.ran is False
        assert client.progress(queued_id) == []

    def test_cancel_of_an_id_that_is_no_job_in_progress_cancels_nothing(
        self, server: BelljarServer, client: Client
    ) -> None:
        job = _held(server, "test.job")
        job.release.set()
        finished = client.call("test.job")

        assert client.call("cancel", {"id": "never sent"})["result"] == {"cancelled": False}
        assert client.call("cancel", {"id": finished["id"]})["result"] == {"cancelled": False}

    def test_cancel_takes_the_id_of_a_job_by_its_value_and_not_by_a_look_alike(
        self, server: BelljarServer, client: Client
    ) -> None:
        job = _held(server, "test.job")
        client.request("test.job", request_id=1)
        job.wait_until_held()

        look_alike = client.call("cancel", {"id": "1"})
        job.release.set()

        assert look_alike["result"] == {"cancelled": False}
        assert client.response() == _result(1, "done")

    @pytest.mark.parametrize(
        "params",
        [
            "{}",
            '{"id": null}',
            '{"id": true}',
            '{"id": [1]}',
            '{"id": 1.0}',
            '{"id": 1e999}',
            '{"id": 123456789012345678901234567890}',
            "[1]",
        ],
    )
    def test_cancel_without_the_id_a_request_may_have_is_invalid_params(
        self, client: Client, params: str
    ) -> None:
        client.send_line(f'{{"jsonrpc": "2.0", "id": 5, "method": "cancel", "params": {params}}}')

        assert client.response()["error"]["code"] == -32602
        assert client.call("ping")["result"] == "pong"

    def test_job_that_had_nothing_left_to_stop_before_answers_with_its_result(
        self, server: BelljarServer, client: Client
    ) -> None:
        at_the_end = threading.Event()
        go_on = threading.Event()

        def past_its_last_check(progress: Progress) -> str:
            progress.raise_if_cancelled()
            at_the_end.set()
            assert go_on.wait(TIME_LIMIT)
            return "all of it"

        server.register_job("test.job", lambda params: past_its_last_check)
        job_id = client.request("test.job")
        assert at_the_end.wait(TIME_LIMIT)

        cancelled = client.call("cancel", {"id": job_id})
        go_on.set()

        assert cancelled["result"] == {"cancelled": True}
        assert client.response() == _result(job_id, "all of it")

    def test_cancelled_fetch_stops_between_two_chunks_and_keeps_nothing_of_the_file(
        self, weights_source: LocalSource, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from belljar.config import BelljarConfig
        from belljar.io import verified_files
        from belljar.registration import weights

        monkeypatch.setattr(verified_files, "_CHUNK_BYTES", 4)
        # The source sends the first chunk and holds the rest until the cancel has been taken.
        weight = weights_source.weight(b"sixteen bytes ..", "weights.pth", held_after=4)
        monkeypatch.setattr(weights, "REGISTRATION_WEIGHTS", (weight,))
        server = BelljarServer(BelljarConfig(home_dir=tmp_path / "home"))
        with Client(server) as client:
            job_id = client.request("models.fetch")
            reported = [client.read()["params"]["current"] for _ in range(3)][1:]

            cancelled = client.call("cancel", {"id": job_id})
            weights_source.release.set()
            stopped = client.response()
            status = client.call("models.status")

        assert reported == [0, 4]
        assert cancelled["result"] == {"cancelled": True}
        assert stopped == _error(job_id, CANCELLED)
        assert client.notifications == []
        assert [file["state"] for file in status["result"]["files"]] == ["missing"]
        assert list((tmp_path / "home" / "models").iterdir()) == []


class TestShutdown:
    def test_shutdown_answers_then_cancels_the_running_job_and_drops_the_queued_ones(
        self, server: BelljarServer
    ) -> None:
        running = _held(server, "test.running")
        queued = _held(server, "test.queued")
        client = Client(server).__enter__()
        running_id = client.request("test.running")
        running.wait_until_held()
        queued_ids = [client.request("test.queued"), client.request("test.queued")]

        shutdown_id = client.request("shutdown")
        frames = [client.response() for _ in range(3)]
        client.request("ping")
        running.release.set()
        last = client.response()
        client.wait_until_stopped()

        assert frames == [
            _result(shutdown_id, None),
            _error(queued_ids[0], CANCELLED),
            _error(queued_ids[1], CANCELLED),
        ]
        assert last == _error(running_id, CANCELLED)
        assert running.finished is False
        assert queued.ran is False
        client.assert_nothing_more_was_written()

    def test_shutdown_with_nothing_running_stops_the_server(self, server: BelljarServer) -> None:
        client = Client(server).__enter__()

        shutdown_id = client.request("shutdown")
        answered = client.response()
        client.wait_until_stopped()

        assert answered == _result(shutdown_id, None)
        client.assert_nothing_more_was_written()

    def test_shutdown_sent_as_a_notification_stops_the_server_without_an_answer(
        self, server: BelljarServer
    ) -> None:
        client = Client(server).__enter__()

        client.notify("shutdown")
        client.wait_until_stopped()

        client.assert_nothing_more_was_written()

    def test_end_of_input_cancels_the_running_job_and_drops_the_queued_ones(
        self, server: BelljarServer
    ) -> None:
        running = _held(server, "test.running")
        queued = _held(server, "test.queued")
        client = Client(server).__enter__()
        running_id = client.request("test.running")
        running.wait_until_held()
        queued_id = client.request("test.queued")

        client.end_input()
        dropped = client.response()
        running.release.set()
        stopped = client.response()
        client.wait_until_stopped()

        assert dropped == _error(queued_id, CANCELLED)
        assert stopped == _error(running_id, CANCELLED)
        assert queued.ran is False
        client.assert_nothing_more_was_written()

    def test_server_whose_frames_cannot_be_written_stops_in_order_and_logs_it_once(
        self, server: BelljarServer, caplog: pytest.LogCaptureFixture
    ) -> None:
        class Closed:
            def write(self, text: str) -> int:
                raise BrokenPipeError("the reader is gone")

            def flush(self) -> None:
                return

        job = _held(server, "test.job")
        job.release.set()
        requests = [
            json.dumps({"jsonrpc": "2.0", "id": index, "method": method}) + "\n"
            for index, method in enumerate(["ping", "test.job", "ping"])
        ]

        server.run(requests, Closed())

        assert caplog.text.count("The frames cannot be written") == 1


def _environment() -> dict[str, str]:
    """The environment of a child process that imports the belljar under test."""
    source = str(Path(belljar.__file__).parents[1])
    inherited = os.environ.get("PYTHONPATH")
    path = source if inherited is None else os.pathsep.join([source, inherited])
    return {**os.environ, "PYTHONPATH": path}


def _request_line(request_id: Any, method: str, params: Any = None) -> str:
    request = {"jsonrpc": "2.0", "id": request_id, "method": method}
    if params is not None:
        request["params"] = params
    return json.dumps(request) + "\n"


@contextlib.contextmanager
def _running(command: list[str], stderr_path: Path) -> Iterator[subprocess.Popen[str]]:
    """A server process with its standard input and output on pipes of the test.

    The process is killed after a minute, which ends whatever read of the
    test waits for it, and in any case when the block ends.
    """
    with open(stderr_path, "w", encoding="utf-8") as stderr:
        process = subprocess.Popen(
            command,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=stderr,
            text=True,
            env=_environment(),
        )
        assert process.stdin is not None and process.stdout is not None
        watchdog = threading.Timer(60.0, process.kill)
        watchdog.start()
        try:
            yield process
        finally:
            watchdog.cancel()
            process.kill()
            process.wait()
            process.stdout.close()
            with contextlib.suppress(OSError):
                process.stdin.close()


LAUNCHER = """
import os
import subprocess
import sys

from belljar.config import BelljarConfig
from belljar.server import BelljarServer, serve_stdio


def noisy(progress):
    progress.report(0, 1, "About to make noise")
    print("a line printed by a handler")
    sys.stdout.flush()
    os.write(1, b"bytes written to descriptor 1\\n")
    subprocess.run([sys.executable, "-c", "print('a line printed by a child process')"])
    progress.report(1, 1, "Made noise")
    return "quiet on the frames"


def loaded(params):
    return sorted(name for name in params["names"] if name in sys.modules)


server = BelljarServer(BelljarConfig(home_dir=sys.argv[1]))
server.register_job("test.noisy", lambda params: noisy)
server.register_control("test.loaded", loaded)
serve_stdio(server)
print("a line printed after the server has ended")
"""


class TestProcess:
    @pytest.fixture
    def launcher(self, tmp_path: Path) -> list[str]:
        """The command of a server process with two methods of the test registered."""
        script = tmp_path / "launcher.py"
        script.write_text(LAUNCHER, encoding="utf-8")
        return [sys.executable, str(script), str(tmp_path / "home")]

    def test_print_and_writes_to_descriptor_1_do_not_reach_the_frames(
        self, launcher: list[str], tmp_path: Path
    ) -> None:
        with _running(launcher, tmp_path / "stderr.txt") as process:
            assert process.stdin is not None and process.stdout is not None
            process.stdin.write(_request_line(1, "test.noisy"))
            process.stdin.flush()
            frames = [json.loads(process.stdout.readline())]
            while "id" not in frames[-1]:
                frames.append(json.loads(process.stdout.readline()))
            process.stdin.write(_request_line(2, "ping"))
            process.stdin.close()
            after_the_job = process.stdout.read().splitlines()
            status = process.wait(timeout=60)

        written_to_stderr = (tmp_path / "stderr.txt").read_text(encoding="utf-8")
        assert status == 0, written_to_stderr
        assert [frame.get("method", "response") for frame in frames] == [
            "progress",
            "progress",
            "progress",
            "response",
        ]
        assert frames[3] == _result(1, "quiet on the frames")
        assert after_the_job == [json.dumps(_result(2, "pong"))]
        for stray in (
            "a line printed by a handler",
            "bytes written to descriptor 1",
            "a line printed by a child process",
            "a line printed after the server has ended",
        ):
            assert stray in written_to_stderr

    def test_answering_control_methods_imports_none_of_the_heavy_libraries(
        self, launcher: list[str], tmp_path: Path
    ) -> None:
        validate = {"step": "align", "params": {"input_dir": str(tmp_path), "output_dir": "/o"}}
        requests = [
            ("ping", None),
            ("config.get", None),
            ("config.set", {"align": {"torch_threads": 2}}),
            ("pipeline.validate", validate),
            ("pipeline.count", {"output_dir": "/o"}),
            ("models.status", None),
            ("atlas.status", None),
            ("config.set", {"atlas": {"atlas_name": "allen_mouse_10um"}}),
            ("atlas.status", None),
            ("cancel", {"id": 99}),
            ("test.loaded", {"names": [*HEAVY_MODULES, "json"]}),
            ("shutdown", None),
        ]
        done = subprocess.run(
            launcher,
            input="".join(
                _request_line(index, method, params)
                for index, (method, params) in enumerate(requests)
            ),
            capture_output=True,
            text=True,
            env=_environment(),
            timeout=60,
        )

        assert done.returncode == 0, done.stderr
        frames = [json.loads(line) for line in done.stdout.splitlines()]
        assert [frame["id"] for frame in frames] == list(range(len(requests)))
        answers = {
            (method, index): frame
            for index, ((method, _), frame) in enumerate(zip(requests, frames, strict=True))
        }
        assert answers["pipeline.validate", 3]["result"]["valid"] is False
        assert answers["pipeline.count", 4]["error"]["code"] == -32602
        assert [file["state"] for file in answers["models.status", 5]["result"]["files"]] == [
            "missing"
        ] * 5
        of_the_file_atlas = answers["atlas.status", 6]["result"]
        assert of_the_file_atlas["atlas_name"] == "allen_ccfv3_2022_10um"
        assert [(file["state"], file["cache_built"]) for file in of_the_file_atlas["files"]] == [
            ("missing", False),
            ("missing", False),
        ]
        assert answers["atlas.status", 8]["result"]["files"] == []
        assert answers["test.loaded", 10]["result"] == ["json"]

    def test_system_status_imports_torch_and_none_of_the_other_heavy_libraries(
        self, launcher: list[str]
    ) -> None:
        requests = [
            ("test.loaded", {"names": HEAVY_MODULES}),
            ("system.status", None),
            ("test.loaded", {"names": HEAVY_MODULES}),
            ("shutdown", None),
        ]
        done = subprocess.run(
            launcher,
            input="".join(
                _request_line(index, method, params)
                for index, (method, params) in enumerate(requests)
            ),
            capture_output=True,
            text=True,
            env=_environment(),
            timeout=120,
        )

        assert done.returncode == 0, done.stderr
        before, status, after, _ = (json.loads(line) for line in done.stdout.splitlines())
        assert before["result"] == []
        assert isinstance(status["result"]["gpu"]["available"], bool)
        assert after["result"] == ["torch"]

    def test_tiles_status_imports_none_of_the_heavy_libraries(
        self, launcher: list[str], tmp_path: Path
    ) -> None:
        tiff.imwrite(tmp_path / "s1.tif", np.zeros((8, 8), dtype=np.uint8))
        project = Project.create(tmp_path / "project", tmp_path)
        requests = [
            ("view.tiles_status", {"folder": str(project.folder)}),
            ("test.loaded", {"names": [*HEAVY_MODULES, "numpy", "tifffile", "belljar.atlas"]}),
            ("shutdown", None),
        ]
        done = subprocess.run(
            launcher,
            input="".join(
                _request_line(index, method, params)
                for index, (method, params) in enumerate(requests)
            ),
            capture_output=True,
            text=True,
            env=_environment(),
            timeout=120,
        )

        assert done.returncode == 0, done.stderr
        status, loaded, _ = (json.loads(line) for line in done.stdout.splitlines())
        assert status["result"] == {
            "sections": [{"section": "s1", "tiles": "none", "detection_tiles": None}]
        }
        assert loaded["result"] == []

    def test_importing_the_server_imports_none_of_the_heavy_libraries(self) -> None:
        listing = (
            "import json, sys; import belljar.server; "
            f"print(json.dumps(sorted(set({HEAVY_MODULES!r}) & set(sys.modules))))"
        )

        done = subprocess.run(
            [sys.executable, "-c", listing],
            capture_output=True,
            text=True,
            env=_environment(),
            timeout=60,
        )

        assert done.returncode == 0, done.stderr
        assert json.loads(done.stdout) == []

    def test_server_started_as_a_module_answers_a_ping_within_two_seconds(
        self, tmp_path: Path
    ) -> None:
        # The bound is loose and the fastest of three starts is taken, so that a busy machine
        # does not fail it; that the start stays light is checked by the modules it imports.
        times = [_seconds_to_first_ping(tmp_path / "stderr.txt") for _ in range(3)]

        assert min(times) < 2.0, times

    def test_end_of_input_ends_the_process_with_status_0(self) -> None:
        done = subprocess.run(
            [sys.executable, "-m", "belljar.server"],
            input=_request_line(1, "ping"),
            capture_output=True,
            text=True,
            env=_environment(),
            timeout=60,
        )

        assert done.returncode == 0, done.stderr
        assert [json.loads(line) for line in done.stdout.splitlines()] == [_result(1, "pong")]
        assert "Belljar server shut down" in done.stderr

    def test_server_subcommand_of_the_cli_serves_the_same_protocol(self) -> None:
        done = subprocess.run(
            [sys.executable, "-m", "belljar.cli", "server"],
            input=_request_line(1, "ping") + _request_line(2, "shutdown"),
            capture_output=True,
            text=True,
            env=_environment(),
            timeout=60,
        )

        assert done.returncode == 0, done.stderr
        assert [json.loads(line) for line in done.stdout.splitlines()] == [
            _result(1, "pong"),
            _result(2, None),
        ]


def _seconds_to_first_ping(stderr_path: Path) -> float:
    started = time.perf_counter()
    with _running([sys.executable, "-m", "belljar.server"], stderr_path) as process:
        assert process.stdin is not None and process.stdout is not None
        process.stdin.write(_request_line(1, "ping"))
        process.stdin.flush()
        answer = json.loads(process.stdout.readline())
        seconds = time.perf_counter() - started
        process.stdin.close()
        assert process.wait(timeout=60) == 0
    assert answer == _result(1, "pong")
    return seconds
