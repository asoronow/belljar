"""A web server on a loopback port that registered files are downloaded from in tests."""

from __future__ import annotations

import hashlib
import threading
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from belljar.registration.weights import WeightFile

HOLD_LIMIT = 20.0


@dataclass(frozen=True)
class _Served:
    body: bytes
    cut_after: int | None
    held_after: int | None = None


class LocalSource:
    """Serves the bodies it is given and records the requests it receives.

    Attributes:
        requests: One entry per request received: its path, then its headers
            with their names in lower case.
        release: Set by a test to let the bodies that are held go on.
    """

    def __init__(self) -> None:
        self.requests: list[tuple[str, dict[str, str]]] = []
        self.release = threading.Event()
        self._served: dict[str, _Served] = {}
        self._redirects: dict[str, str] = {}
        source = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                headers = {name.lower(): value for name, value in self.headers.items()}
                source.requests.append((self.path, headers))
                if self.path in source._redirects:
                    self.send_response(302)
                    self.send_header("Location", source._redirects[self.path])
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                served = source._served.get(self.path)
                if served is None:
                    self.send_error(404)
                    return
                self.send_response(200)
                self.send_header("Content-Type", "application/octet-stream")
                self.send_header("Content-Length", str(len(served.body)))
                self.end_headers()
                sent = served.body[: served.cut_after]
                # A client that has read enough hangs up before the body is out.
                try:
                    if served.held_after is not None:
                        self.wfile.write(sent[: served.held_after])
                        self.wfile.flush()
                        source.release.wait(HOLD_LIMIT)
                        sent = sent[served.held_after :]
                    self.wfile.write(sent)
                except OSError:
                    return

            def log_message(self, format: str, *args: object) -> None:
                return

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        # Shutting down waits for the next poll, and every test shuts a server down.
        self._thread = threading.Thread(
            target=self._server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True
        )

    def __enter__(self) -> LocalSource:
        self._thread.start()
        return self

    def __exit__(self, *exc_info: object) -> None:
        self._server.shutdown()
        self._server.server_close()
        self._thread.join()

    @property
    def paths(self) -> list[str]:
        """The paths requested so far, in order."""
        return [path for path, _ in self.requests]

    def url(self, file_name: str) -> str:
        return f"http://127.0.0.1:{self._server.server_port}/{file_name}"

    def redirect(self, file_name: str, to: str) -> str:
        """Answer requests for a file name with a redirect to ``to``; return the URL that does."""
        self._redirects[f"/{file_name}"] = to
        return self.url(file_name)

    def serve(
        self,
        body: bytes,
        file_name: str,
        *,
        cut_after: int | None = None,
        held_after: int | None = None,
    ) -> str:
        """Serve ``body`` under a file name; return the URL it is served at.

        Args:
            body: What the server sends.
            file_name: Name of the file on the server.
            cut_after: Number of bytes after which the server hangs up, having
                announced the whole length.
            held_after: Number of bytes after which the server sends nothing
                more until ``release`` is set.
        """
        self._served[f"/{file_name}"] = _Served(body, cut_after, held_after)
        return self.url(file_name)

    def weight(
        self,
        body: bytes,
        file_name: str = "small.bin",
        *,
        sends: bytes | None = None,
        cut_after: int | None = None,
        held_after: int | None = None,
    ) -> WeightFile:
        """Register a weight file whose content is ``body`` and serve it.

        Args:
            body: Content the registered hash and size are taken from.
            file_name: Name of the file in the models directory and on the
                server.
            sends: What the server sends in place of ``body``.
            cut_after: Number of bytes after which the server hangs up, having
                announced the whole length.
            held_after: Number of bytes after which the server sends nothing
                more until ``release`` is set.
        """
        self.serve(
            body if sends is None else sends,
            file_name,
            cut_after=cut_after,
            held_after=held_after,
        )
        return self.unserved_weight(body, file_name)

    def unserved_weight(self, body: bytes, file_name: str = "small.bin") -> WeightFile:
        """Register a weight file the server answers with 404."""
        return WeightFile(
            name=file_name.partition(".")[0],
            title=f"Test weights {file_name}",
            file_name=file_name,
            url=self.url(file_name),
            sha256=hashlib.sha256(body).hexdigest(),
            size=len(body),
            licence="Apache-2.0",
        )
