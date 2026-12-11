"""A real server on pipes for a developer script, and a home that reads another's files."""

from __future__ import annotations

import contextlib
import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import IO, Any
from urllib.parse import urlsplit

from belljar.atlas.files import ATLAS_FILES
from belljar.io.model_files import REGISTRATION_WEIGHTS
from belljar.io.verified_files import MANIFEST_NAME

SHUTDOWN_ID = -1
SHUTDOWN_SECONDS = 60


class Server:
    """A server on pipes, asked one request at a time."""

    def __init__(self) -> None:
        self._process = subprocess.Popen(
            [sys.executable, "-m", "belljar.server"], stdin=subprocess.PIPE, stdout=subprocess.PIPE
        )
        self._next = 0

    def ask(self, method: str, params: Any) -> dict[str, Any]:
        """Return the answer to a request, as ``{"result": ...}`` or ``{"error": ...}``.

        Raises:
            RuntimeError: If the server ends before it answers.
        """
        stdin, stdout = self._pipes()
        self._next += 1
        request = {"jsonrpc": "2.0", "id": self._next, "method": method, "params": params}
        stdin.write(json.dumps(request).encode() + b"\n")
        stdin.flush()
        while True:
            line = stdout.readline()
            if not line:
                raise RuntimeError(f"the server ended before it answered {method}")
            frame: dict[str, Any] = json.loads(line)
            if frame.get("id") == self._next:
                return frame

    def result(self, method: str, params: Any) -> Any:
        """Return the result of a request that must not fail.

        Raises:
            RuntimeError: If the server answers with an error.
        """
        frame = self.ask(method, params)
        if "error" in frame:
            raise RuntimeError(f"{method}: {frame['error']['message']}")
        return frame["result"]

    def stop(self) -> None:
        """Ask the server to shut down and wait for it; kill it if it does not end in time."""
        stdin, _ = self._pipes()
        request = {"jsonrpc": "2.0", "id": SHUTDOWN_ID, "method": "shutdown"}
        # The answer is not waited for: a server that hangs would never give it. One that ended
        # already has closed its end of the pipe.
        with contextlib.suppress(BrokenPipeError, ValueError):
            stdin.write(json.dumps(request).encode() + b"\n")
            stdin.flush()
        with contextlib.suppress(BrokenPipeError, ValueError):
            stdin.close()
        try:
            self._process.wait(timeout=SHUTDOWN_SECONDS)
        except subprocess.TimeoutExpired:
            self._process.kill()
            self._process.wait()

    def _pipes(self) -> tuple[IO[bytes], IO[bytes]]:
        if self._process.stdin is None or self._process.stdout is None:
            raise RuntimeError("the server was started without pipes")
        return self._process.stdin, self._process.stdout


def linked_home(home: Path, folder: Path) -> Path:
    """Make a home under ``folder`` that reads the files of ``home`` and writes none there."""
    linked = folder / "home"
    for name in ("nrrd", "models"):
        (linked / name).mkdir(parents=True)
        manifest = home / name / MANIFEST_NAME
        if manifest.is_file():
            shutil.copy2(manifest, linked / name / MANIFEST_NAME)
    for file in ATLAS_FILES:
        if (home / "nrrd" / file.file_name).is_file():
            (linked / "nrrd" / file.file_name).symlink_to(home / "nrrd" / file.file_name)
    # Each decoded volume is linked on its own, so that one decoded during the run is written
    # beside the links and not into the directory they point to.
    (linked / "atlas_cache").mkdir()
    if (home / "atlas_cache").is_dir():
        for volume in (home / "atlas_cache").glob("*.npy"):
            (linked / "atlas_cache" / volume.name).symlink_to(volume)
    for weight in REGISTRATION_WEIGHTS:
        found: Path | None = home / "models" / weight.file_name
        if not found.is_file():
            found = _in_hub_cache(weight.url)
        if found is not None:
            (linked / "models" / weight.file_name).symlink_to(found)
    return linked


def _in_hub_cache(url: str) -> Path | None:
    """Return the file a Hugging Face address names, when the local cache holds its revision."""
    parts = urlsplit(url).path.split("/")
    if urlsplit(url).netloc != "huggingface.co" or len(parts) != 6:
        return None
    try:
        from huggingface_hub import try_to_load_from_cache
    except ImportError:
        return None
    _, owner, repository, _, revision, file_name = parts
    cached = try_to_load_from_cache(f"{owner}/{repository}", file_name, revision=revision)
    return Path(cached) if isinstance(cached, str) else None
