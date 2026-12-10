#!/usr/bin/env python3
"""Time consecutive align runs of one server over sections of the registration fixtures.

One server process is started, as the app starts it, and is asked to align
the same sections several times. The first run loads the models; the runs
after it are handed the ones the server holds. For each run the time from the
request to its answer is printed beside the time the sections themselves
took, which the step reports: the difference is what the run spent setting
up, the loading of the models included.

Nothing is downloaded: the atlas files and the weights are read from the
Belljar home directory given. The real models are loaded, so this is not run
where they must not be.

Under the home directory the server writes what any align run writes there,
and only when it is not there yet: the decoded atlas volumes under
``atlas_cache/``, and in ``models/manifest.json`` and ``nrrd/manifest.json``
the record that a weight or atlas file was hashed and is the registered one.
The server writes no log file; its log goes to standard error. The section
images and everything the runs produce go to a temporary directory that is
removed at the end.

Usage:
    python scripts/measure_model_reuse.py --home HOME
    python scripts/measure_model_reuse.py --home HOME --sections allen_181 allen_201 --runs 3
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import IO, Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

from run_registration_fixtures import (  # noqa: E402
    POLARITY,
    _write_inputs,
    alignment_of,
    default_fixtures_dir,
    read_json,
)

DEFAULT_SECTIONS = ["allen_181"]
SHUTDOWN_ID = -1
SHUTDOWN_SECONDS = 60


def call(server: subprocess.Popen[bytes], request_id: int, method: str, params: Any) -> Any:
    """Send a request and wait for its answer, passing over the progress of the job.

    Raises:
        RuntimeError: If the server answers with an error or ends.
    """
    stdin, stdout = _pipes(server)
    request = {"jsonrpc": "2.0", "id": request_id, "method": method, "params": params}
    stdin.write(json.dumps(request).encode() + b"\n")
    stdin.flush()
    while True:
        line = stdout.readline()
        if not line:
            raise RuntimeError(f"the server ended before it answered {method}")
        frame = json.loads(line)
        if frame.get("id") != request_id:
            continue
        if "error" in frame:
            raise RuntimeError(f"{method}: {frame['error']['message']}")
        return frame["result"]


def _pipes(server: subprocess.Popen[bytes]) -> tuple[IO[bytes], IO[bytes]]:
    if server.stdin is None or server.stdout is None:
        raise RuntimeError("the server was started without pipes")
    return server.stdin, server.stdout


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--home", type=Path, required=True, help="Belljar home directory")
    parser.add_argument(
        "--fixtures", type=Path, default=default_fixtures_dir(), help="Fixtures directory"
    )
    parser.add_argument(
        "--sections", nargs="+", default=DEFAULT_SECTIONS, help="Keys of the manifest to align"
    )
    parser.add_argument("--runs", type=int, default=2, help="How many times to align them")
    args = parser.parse_args(argv)

    manifest = read_json(args.fixtures / "manifest.json")
    unknown = [key for key in args.sections if key not in manifest["sections"]]
    if unknown:
        print(f"The manifest has no section {', '.join(unknown)}", file=sys.stderr)
        return 2

    with tempfile.TemporaryDirectory(prefix="belljar-model-reuse-") as folder:
        work = Path(folder)
        _write_inputs(args.fixtures, manifest, args.sections, work)
        alignments = [
            dataclasses.asdict(alignment_of(key, manifest["sections"][key]))
            for key in args.sections
        ]
        server = subprocess.Popen(
            [sys.executable, "-m", "belljar.server"], stdin=subprocess.PIPE, stdout=subprocess.PIPE
        )
        try:
            call(
                server,
                0,
                "config.set",
                {
                    "home_dir": str(args.home.expanduser().resolve()),
                    "align": {"fetch_weights": False, "classical_fallback": False},
                },
            )
            print(f"{'run':>3}  {'request s':>9}  {'sections s':>10}  {'setup s':>7}  aligned")
            for run in range(1, args.runs + 1):
                started = time.perf_counter()
                result = call(
                    server,
                    run,
                    "pipeline.align",
                    {
                        "input_dir": str(work / "sections"),
                        "output_dir": str(work / f"aligned_{run}"),
                        "alignments": alignments,
                        "polarity": POLARITY,
                    },
                )
                took = time.perf_counter() - started
                if not result["success"]:
                    print("; ".join(result["errors"]), file=sys.stderr)
                    return 1
                sections = sum(row["seconds"] for row in result["metrics"]["per_section"])
                aligned = f"{result['metrics']['sections_processed']} of {len(alignments)}"
                print(
                    f"{run:>3}  {took:>9.1f}  {sections:>10.1f}  {took - sections:>7.1f}  {aligned}"
                )
        finally:
            stop(server)
    return 0


def stop(server: subprocess.Popen[bytes]) -> None:
    """Ask the server to shut down and wait for it; kill it if it does not end in time."""
    stdin, _ = _pipes(server)
    request = {"jsonrpc": "2.0", "id": SHUTDOWN_ID, "method": "shutdown"}
    # The answer is not waited for: a server that hangs would never give it. One that ended
    # already has closed its end of the pipe.
    with contextlib.suppress(BrokenPipeError, ValueError):
        stdin.write(json.dumps(request).encode() + b"\n")
        stdin.flush()
    with contextlib.suppress(BrokenPipeError, ValueError):
        stdin.close()
    try:
        server.wait(timeout=SHUTDOWN_SECONDS)
    except subprocess.TimeoutExpired:
        server.kill()
        server.wait()


if __name__ == "__main__":
    raise SystemExit(main())
