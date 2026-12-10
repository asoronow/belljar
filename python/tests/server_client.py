"""A client of a server that runs on a thread of the test, speaking the protocol frame by frame.

Nothing here sleeps: a test learns that the server has got somewhere from a
frame it reads or from an event a job of the test sets, and every wait has a
time limit, so a server that never answers fails the test and does not hang
it.
"""

from __future__ import annotations

import json
import queue
import threading
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from belljar.pipeline.progress import Progress
    from belljar.server import BelljarServer

TIME_LIMIT = 20.0


class _Frames:
    """The stream the server writes to: every line it is given is one frame, parsed and queued."""

    def __init__(self, frames: queue.Queue[dict[str, Any]]) -> None:
        self._frames = frames
        self._unfinished = ""

    def write(self, text: str) -> int:
        *lines, self._unfinished = (self._unfinished + text).split("\n")
        for line in lines:
            self._frames.put(json.loads(line))
        return len(text)

    def flush(self) -> None:
        return


class Client:
    """Sends requests to a server and reads its frames, in the order it wrote them.

    Attributes:
        notifications: The notifications read so far while waiting for a
            response, in order.
    """

    def __init__(self, server: BelljarServer) -> None:
        self.notifications: list[dict[str, Any]] = []
        self._requests: queue.Queue[str | None] = queue.Queue()
        self._frames: queue.Queue[dict[str, Any]] = queue.Queue()
        self._next_id = 1000
        self._thread = threading.Thread(
            target=server.run,
            args=(iter(self._requests.get, None), _Frames(self._frames)),
            daemon=True,
        )

    def __enter__(self) -> Client:
        self._thread.start()
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.end_input()
        self.wait_until_stopped()

    def send_line(self, line: str) -> None:
        self._requests.put(line + "\n")

    def send(self, frame: dict[str, Any]) -> None:
        self.send_line(json.dumps(frame))

    def request(self, method: str, params: Any = None, *, request_id: Any = None) -> Any:
        """Send a request, under a fresh id unless one is given, and return its id."""
        if request_id is None:
            self._next_id += 1
            request_id = self._next_id
        frame = {"jsonrpc": "2.0", "id": request_id, "method": method}
        if params is not None:
            frame["params"] = params
        self.send(frame)
        return request_id

    def notify(self, method: str, params: Any = None) -> None:
        frame = {"jsonrpc": "2.0", "method": method}
        if params is not None:
            frame["params"] = params
        self.send(frame)

    def read(self) -> dict[str, Any]:
        """The next frame the server wrote."""
        try:
            return self._frames.get(timeout=TIME_LIMIT)
        except queue.Empty:
            raise AssertionError(f"the server wrote no frame within {TIME_LIMIT} s") from None

    def response(self) -> dict[str, Any]:
        """The next response, keeping the notifications that come before it."""
        while "method" in (frame := self.read()):
            self.notifications.append(frame)
        return frame

    def call(self, method: str, params: Any = None) -> dict[str, Any]:
        """Send a request and return its response."""
        request_id = self.request(method, params)
        response = self.response()
        assert response["id"] == request_id, response
        return response

    def exchange(self, frame: dict[str, Any]) -> dict[str, Any]:
        """Send a frame as it is and return the next response."""
        self.send(frame)
        return self.response()

    def progress(self, request_id: Any) -> list[dict[str, Any]]:
        """The params of the reports of a request read so far, without its id.

        The notification that the job was taken up is not among them:
        :meth:`starts` has it.
        """
        return [params for params in self._notified(request_id) if "started" not in params]

    def starts(self, request_id: Any) -> list[dict[str, Any]]:
        """The params of the notifications that the job was taken up, without its id."""
        return [params for params in self._notified(request_id) if "started" in params]

    def _notified(self, request_id: Any) -> list[dict[str, Any]]:
        of_the_request = [
            dict(sent["params"])
            for sent in self.notifications
            if sent["method"] == "progress" and sent["params"]["id"] == request_id
        ]
        for params in of_the_request:
            del params["id"]
        return of_the_request

    def end_input(self) -> None:
        self._requests.put(None)

    def wait_until_stopped(self) -> None:
        self._thread.join(TIME_LIMIT)
        assert not self._thread.is_alive(), f"the server did not stop within {TIME_LIMIT} s"

    def assert_nothing_more_was_written(self) -> None:
        """Check, once the server has stopped, that every frame it wrote has been read."""
        assert not self._thread.is_alive()
        assert self._frames.empty()


class HeldJob:
    """A job that is held until the test releases it, then asks whether it was cancelled.

    Attributes:
        held: Set once the job is running and has reported.
        release: Set by the test to let the job go on.
        ran: Whether the job was ever started.
        finished: Whether it went on once released, without having been
            cancelled.
    """

    def __init__(self, result: Any = "done") -> None:
        self.result = result
        self.held = threading.Event()
        self.release = threading.Event()
        self.ran = False
        self.finished = False

    def accept(self, params: Any) -> Any:
        return self.run

    def run(self, progress: Progress) -> Any:
        self.ran = True
        progress.report(0, 1, "Held")
        self.held.set()
        assert self.release.wait(TIME_LIMIT), "the test never released the job"
        progress.raise_if_cancelled()
        self.finished = True
        return self.result

    def wait_until_held(self) -> None:
        assert self.held.wait(TIME_LIMIT), "the job was not started"
