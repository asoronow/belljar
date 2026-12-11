"""Run every step of a project through the real server, with the real models.

A server is started, a project is made from the images of a folder, and the
steps are run in project mode in their order: max projection, sharpen,
estimate, align, detect, count, collate. Align is then run again, which must
skip every section; the position of the first section is moved by two
planes through the review of the positions and align is run once more, which
must redo that section alone; the last section is flagged in the review of
the alignment and count is run again, which must leave it out.

Everything is kept under ``--work``: the project in ``project``, the home in
``home`` with ``--linked``, and what each step answered in ``report.json``.
A second call with the same ``--work`` goes on with the same project, so
``--steps`` runs only the steps named and leaves the others as they stand.

This loads the estimator, the registration models and the detector, and
takes minutes. With ``--linked`` nothing is written under the home directory.

Usage::

    python scripts/run_real_project.py --home ~/.belljar --linked \\
        --images FOLDER --work FOLDER --pixel-size 10
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import IO, Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

from measure_model_reuse import linked_home, stop  # noqa: E402

from belljar.config import BelljarConfig  # noqa: E402
from belljar.estimation.model_manager import DEFAULT_MODEL_NAME, INSTALLED_MODEL_NAME  # noqa: E402

STEPS = ["max_projection", "sharpen", "estimate", "align", "detect", "count", "collate"]
AGAIN = ["align_again", "align_edited", "count_flagged"]
OUTPUT_FOLDERS = [
    "max",
    "max_detection",
    "sharpened_detection",
    "estimates",
    "annotations",
    "detections",
    "counts",
    "review",
]


class Server:
    """A server on pipes, asked one request at a time."""

    def __init__(self) -> None:
        self._process = subprocess.Popen(
            [sys.executable, "-m", "belljar.server"], stdin=subprocess.PIPE, stdout=subprocess.PIPE
        )
        self._next = 0

    def ask(self, method: str, params: Any) -> dict[str, Any]:
        """The answer to a request, as ``{"result": ...}`` or ``{"error": ...}``.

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
        """The result of a request that must not fail.

        Raises:
            RuntimeError: If the server answers with an error.
        """
        frame = self.ask(method, params)
        if "error" in frame:
            raise RuntimeError(f"{method}: {frame['error']['message']}")
        return frame["result"]

    def stop(self) -> None:
        stop(self._process)

    def _pipes(self) -> tuple[IO[bytes], IO[bytes]]:
        if self._process.stdin is None or self._process.stdout is None:
            raise RuntimeError("the server was started without pipes")
        return self._process.stdin, self._process.stdout


def link_app_models(home: Path, linked: Path) -> None:
    """Link the estimator and the detector of the desktop app into a linked home."""
    names = [DEFAULT_MODEL_NAME, INSTALLED_MODEL_NAME, BelljarConfig().detection.model_name]
    for name in names:
        if (home / "models" / name).is_file() and not (linked / "models" / name).exists():
            (linked / "models" / name).symlink_to(home / "models" / name)


def files_of(project: Path) -> dict[str, float]:
    """Each file of the outputs of a project, by its path in it, with when it was written."""
    return {
        str(file.relative_to(project)): file.stat().st_mtime
        for folder in OUTPUT_FOLDERS
        for file in sorted((project / folder).rglob("*"))
        if file.is_file()
    }


def run_step(
    server: Server, project: Path, name: str, method: str, force: bool = False
) -> dict[str, Any]:
    """Run one step for the whole project and tell what came of it."""
    before = files_of(project)
    started = time.perf_counter()
    frame = server.ask(method, {"project": str(project), "force": force})
    seconds = round(time.perf_counter() - started, 1)
    after = files_of(project)
    told = frame.get("result") or frame["error"].get("data") or {}
    sections = told.get("sections") or []
    row: dict[str, Any] = {
        "step": name,
        "seconds": seconds,
        "success": frame.get("result", {}).get("success", False),
        "outcomes": {
            outcome: [s["section"] for s in sections if s["outcome"] == outcome]
            for outcome in ("done", "skipped", "failed", "cancelled")
        },
        "reasons": {s["section"]: s["reason"] or s["error"] for s in sections if s["reason"]},
        "errors": [s["error"] for s in sections if s["outcome"] == "failed"],
        "written": [path for path, at in after.items() if before.get(path) != at],
        "answer": frame.get("result") or frame["error"],
    }
    return row


def show(row: dict[str, Any]) -> None:
    counts = " ".join(f"{name}={len(stems)}" for name, stems in row["outcomes"].items() if stems)
    reasons = sorted(set(row["reasons"].values()))
    print(
        f"{row['step']:<15} {row['seconds']:>7.1f}s  {'ok  ' if row['success'] else 'FAIL'}  "
        f"{counts:<28} {', '.join(reasons)}",
        flush=True,
    )
    for error in sorted(set(row["errors"]))[:3]:
        print(f"{'':<15} {error}")
    answer = row["answer"]
    for line in [*answer.get("errors", []), *answer.get("warnings", [])][:4]:
        print(f"{'':<15} {line}")
    if "message" in answer:
        print(f"{'':<15} {answer['message']}")
    print(f"{'':<15} wrote {len(row['written'])}: {', '.join(row['written'][:4])}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--home", type=Path, required=True, help="Belljar home directory")
    parser.add_argument("--images", type=Path, required=True, help="Folder of section images")
    parser.add_argument(
        "--detection-images", type=Path, default=None, help="Folder of the images cells are in"
    )
    parser.add_argument("--work", type=Path, required=True, help="Folder everything is kept in")
    parser.add_argument("--pixel-size", type=float, default=None, help="Micrometres per pixel")
    parser.add_argument(
        "--hemispheres",
        choices=["whole", "left", "right"],
        default="whole",
        help="What an image shows: a whole section, or the half on its left or on its right",
    )
    parser.add_argument(
        "--steps", nargs="+", default=[*STEPS, *AGAIN], choices=[*STEPS, *AGAIN], help="What to run"
    )
    parser.add_argument(
        "--force", action="store_true", help="Run the steps named for sections already done too"
    )
    parser.add_argument(
        "--linked",
        action="store_true",
        help="Run under a home in the work folder that links to the files of HOME",
    )
    args = parser.parse_args(argv)

    work: Path = args.work.expanduser().resolve()
    work.mkdir(parents=True, exist_ok=True)
    home: Path = args.home.expanduser().resolve()
    if args.linked:
        if not (work / "home").exists():
            linked_home(home, work)
        link_app_models(home, work / "home")
        home = work / "home"
    project = work / "project"
    report = work / "report.json"
    rows: dict[str, Any] = json.loads(report.read_text()) if report.is_file() else {}

    server = Server()
    try:
        server.result("config.set", {"home_dir": str(home), "align": {"fetch_weights": False}})
        if not (project / "project.json").is_file():
            settings: dict[str, Any] = {"hemispheres": args.hemispheres}
            if args.pixel_size is not None:
                settings["pixel_size_um"] = args.pixel_size
            created = server.result(
                "project.create",
                {
                    "folder": str(project),
                    "images": str(args.images.expanduser().resolve()),
                    "detection_images": None
                    if args.detection_images is None
                    else str(args.detection_images.expanduser().resolve()),
                    "name": "Real run",
                    "settings": settings,
                },
            )
            print(f"project of {len(created.get('sections', []))} sections at {project}")
        stems = [
            s["stem"] for s in server.result("project.open", {"folder": str(project)})["sections"]
        ]
        for name in args.steps:
            if name == "align":
                placed = server.result("review.positions.get", {"folder": str(project)})
                for told in placed["sections"]:
                    print(
                        f"{'':<15} {told['section']}: plane {told['ap']:.0f}, angles "
                        f"{told['angle_x']:.1f} {told['angle_y']:.1f}, {told['hemisphere']}"
                    )
            if name == "count_flagged":
                flagged = stems[-1]
                server.result(
                    "review.alignment.set",
                    {"project": str(project), "sections": {flagged: "flagged"}},
                )
                print(f"flagged {flagged}")
            if name == "align_edited":
                placed = server.result("review.positions.get", {"folder": str(project)})
                first = placed["sections"][0]
                moved = {
                    key: first[key]
                    for key in ("section", "ap", "angle_x", "angle_y", "angles_linked")
                }
                moved["ap"] += 2
                server.result("review.positions.set", {"folder": str(project), "sections": [moved]})
                print(f"moved {moved['section']} to plane {moved['ap']}")
            method = {
                "align_again": "align",
                "align_edited": "align",
                "count_flagged": "count",
            }.get(name, name)
            rows[name] = run_step(server, project, name, f"pipeline.{method}", args.force)
            show(rows[name])
            report.write_text(json.dumps(rows, indent=1, default=str) + "\n")
    finally:
        server.stop()
    table = project / "counts" / "count_results.csv"
    if table.is_file():
        print("\n" + "\n".join(table.read_text().splitlines()[:8]))
    return 0 if all(row["success"] for row in rows.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
