"""Serve the desktop shell over JSON-RPC 2.0 on standard input and output.

One long-lived process serves every request of the shell, its only client. Each method is
described on the handler that `BelljarServer` registers for it; the rules below hold for all.

**Frames.** A frame is one JSON object on one line, in UTF-8, ended by a newline. The shell
writes requests to standard input; the server writes responses and notifications to standard
output, and nothing else is written there: once the server runs, ``print`` and file descriptor 1
lead to standard error, where the log goes too. A frame is strict JSON in both directions,
without ``NaN`` or ``Infinity``. Batches (a JSON array of requests) are not taken. A blank line
is passed over.

**Requests.** ``{"jsonrpc": "2.0", "id": ..., "method": ..., "params": {...}}``. The id is a
string or an integer from ``-(2**53 - 1)`` to ``2**53 - 1``, the integers a JavaScript client
holds exactly; a number written with a fraction or an exponent is not an id, whatever its value.
``params`` is an object and may be left out. A request without an id, or with the id ``null``,
is a notification: a control method is carried out and nothing is answered.

- Control methods: Answered at once, whatever job is running, one request at a time. The status
  methods and the project methods look at the filesystem while no other request is read: a mount
  that stalls holds up the requests behind them, ``cancel`` and ``shutdown`` among them.
- Job methods: The six ``pipeline.<step>`` methods, ``models.fetch``, ``atlas.fetch``,
  ``project.create``, ``project.import_legacy`` and ``view.build_tiles``. Their params are
  checked when the request is read, and a request that passes is queued. The jobs run one at a
  time in the order their requests arrived. A job request needs an id: without one it is not run
  and is answered with -32600 and the id ``null``. So is, with its own id, a job request whose id
  is that of a job still queued or running. Only the ids of jobs are held against each other: a
  control request may carry the id of a job in progress, or of another control request.
- Viewer methods: Answer what the window shows while it is being moved, one at a time, without
  waiting for the running job or holding up the control methods. Of each method one request can
  wait: a request that arrives while another of its method is waiting takes its place, and the
  one it replaces is answered with -32800. The request being computed is finished and answered,
  unless the server stops first. A viewer request needs an id, as a job request does, and
  ``cancel`` does not reach it. A job that needs the atlas while a viewer request loads it waits
  for that load; a job cancelled meanwhile stops when the load ends.

**Cancel and shutdown.** ``cancel`` takes ``{"id": <id of a job request>}``. A queued job is
dropped and its request answered with -32800 at once. A running job is told to stop and answers
its own request: with -32800 when it stopped, or with its result when it had nothing left to
stop before.

``shutdown`` is answered with the result ``null``. The running job is then cancelled and the
queued ones dropped, each answered with -32800, and the process exits with status 0 once the
running job has stopped. The viewer requests that wait and the one being computed are answered
with -32800 and none is waited for: the atlas one may be loading cannot be interrupted. The end
of standard input does the same.

Either takes effect where the running job next asks: before the next section of a step, the next
chunk of a download or the next pass of a decode. The section under way is finished first, and
some work cannot be interrupted at all, such as loading a model. The server sets no limit on
that wait. A client that needs one ends the process after a time of its own choosing; the output
files written by then are whole, and the files being written have names ending in ``.part``.

**Progress.** While a job runs the server sends notifications, all before its response:

```
{"jsonrpc": "2.0", "method": "progress", "params": {"id": <id of the request>,
 "current": int, "total": int, "message": str, "section": str | null,
 "eta_seconds": float | null}}
```

``current`` never exceeds ``total``. While a step works through sections, ``section`` names the
one it is about to start, by the name of its file up to the first dot, ``current`` counts the
sections finished, and ``eta_seconds`` is the time left as `SectionEta` estimates it, null until
one section has finished. Every other notification has both null: a download, which counts
bytes, the decoding of an atlas volume, which counts passes over its file, and what a step
reports before its first section and after its last.

The first notification of every job tells that the job has been taken up, and is the only one
to carry ``"started": true``: ``current`` and ``total`` are 0, ``message`` is ``"Started"`` and
the rest null. A job that has sent none is still queued; one cancelled while queued sends none.

**Log.** Between ``log.follow`` and ``log.unfollow`` the server sends the lines it logs, those
logged within a moment of each other in one notification:

```
{"jsonrpc": "2.0", "method": "log", "params": {"lines": [{"level": str, "time": str,
 "message": str}], "cursor": int}}
```

The lines are as ``log.get`` gives them, oldest first, and ``cursor`` is the cursor after them.

**Errors.** The server goes on after any of them.

- `-32700`: The line is not JSON; the id is ``null``.
- `-32600`: The request is not a request object, its ``jsonrpc`` is not ``"2.0"``, its method is
  not a string, its params are neither an object nor an array, its id is not one a request may
  have (answered with the id ``null``), or it is a job or viewer request without an id, or a job
  request with the id of a job in progress.
- `-32601`: No such method.
- `-32602`: The params do not fit the method; ``data`` holds one line per problem. A project
  method takes absolute paths only, and also answers so, without ``data``, for a folder that
  holds no project the server can read, one written under a newer schema among them, and for a
  change that does not fit the project. A job may answer so once it runs.
- `-32603`: The method raised, or returned what JSON has no form for; ``message`` is the message
  of the exception and ``data`` its ``type`` and ``traceback``. When an atlas or a weight file
  is not ready, ``message`` is a sentence fit to show, which names no command, and ``data`` also
  holds ``detail``, the message of the exception, and ``reason``. The reason is
  ``"atlas_missing"`` or ``"atlas_mismatch"``, with ``age_range``, the age range the atlas is
  of, or null for an atlas of none, and ``file`` for a file of the adult atlas or ``atlas_name``
  for a BrainGlobe atlas; or ``"weights_missing"`` or ``"weights_mismatch"``, with ``file``, the
  name ``models.status`` gives the file. A file is missing when it is not there and was not
  obtained, and a mismatch when it is there and is not the registered one.
- `-32800`: The job was cancelled, by ``cancel``, by ``shutdown`` or by the end of standard
  input; or the viewer request was replaced by a newer one of its method, or was waiting or
  being computed when the server shut down.
"""

from __future__ import annotations

import contextlib
import json
import logging
import os
import queue
import sys
import threading
import time
import traceback
from collections import deque
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any, Literal, NoReturn, Protocol, TypeVar

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, ValidationError

from belljar.config import BelljarConfig
from belljar.io import recent_projects
from belljar.io.image_size import ImageSize, Role, check_image_size
from belljar.io.label_edits import LabelEdit
from belljar.io.painted_masks import (
    POINTS_LIMIT,
    STROKES_LIMIT,
    Stroke,
    read_painted_mask,
    set_painted_mask,
)
from belljar.io.positions import (
    SectionPosition,
    accepted_positions,
    get_positions,
    partial_regions,
    repredict_positions,
    set_positions,
)
from belljar.io.project import (
    STEPS,
    ImageFormat,
    Project,
    ProjectError,
    ProjectSettings,
    Section,
    image_format,
    project_lock,
)
from belljar.io.review import Verdict, read_alignment_review, set_alignment_review
from belljar.io.user_settings import NotASetting, UserSettings, validation_problems
from belljar.io.user_settings import merge as merge_settings
from belljar.pipeline.not_ready import not_ready as _not_ready
from belljar.pipeline.progress import StepCancelled, decode_progress, download_progress
from belljar.pipeline.project_run import due, redo_after, run_in_project
from belljar.pipeline.shared_models import SharedModels
from belljar.pipeline.step_settings import step_settings
from belljar.pipeline.steps import (
    STEP_NAMES,
    params_model,
    step_class,
)
from belljar.session_log import SessionLog
from belljar.types import TiltModel
from belljar.viewer.shared_atlas import SharedAtlas

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Iterator
    from typing import TextIO

    from numpy.typing import NDArray

    from belljar.io.verified_files import FileStatus
    from belljar.pipeline.base import PipelineStep
    from belljar.pipeline.progress import Progress
    from belljar.types import StepResult
    from belljar.viewer.atlas_view import AtlasView, SliceRequest

    RequestId = str | int
    ControlHandler = Callable[[Any], Any]
    JobRun = Callable[[Progress], Any]
    JobHandler = Callable[[Any], JobRun]
    ViewRun = Callable[[], Any]
    ViewHandler = Callable[[Any], ViewRun]

logger = logging.getLogger(__name__)

PARSE_ERROR = -32700
INVALID_REQUEST = -32600
METHOD_NOT_FOUND = -32601
INVALID_PARAMS = -32602
INTERNAL_ERROR = -32603
REQUEST_CANCELLED = -32800

ETA_WINDOW = 5
"""Number of sections whose times the estimate of the time left is averaged over."""

MAX_INTEGER_ID = 2**53 - 1
"""The largest integer, of either sign, that a request may have as its id."""

_ID_PROBLEM = f"id must be a string, or an integer from -{MAX_INTEGER_ID} to {MAX_INTEGER_ID}"

_RESERVED_METHODS = ("cancel", "shutdown")


class InvalidParams(ValueError):
    """Request params do not fit the method; reported as JSON-RPC -32602."""

    def __init__(self, message: str, data: str | None = None) -> None:
        super().__init__(message)
        self.data = data


class FrameSink(Protocol):
    """Where frames are written: a text stream that can be flushed."""

    def write(self, text: str, /) -> object:
        """Write text to the stream."""
        ...

    def flush(self) -> object:
        """Send what was written on to the reader of the stream."""
        ...


class SectionEta:
    """Time left in a run of sections, from the time the last of them took.

    The estimate is the mean time of the last ``ETA_WINDOW`` sections that
    finished, times the number of sections left. There is none until one
    section has finished. A section's time runs from the report that it
    starts to the report that the next one does, so what a step does before
    its first section is not counted.
    """

    def __init__(self) -> None:
        self._seconds: deque[float] = deque(maxlen=ETA_WINDOW)
        self._finished = 0
        self._since: float | None = None

    def update(self, finished: int, total: int, now: float) -> float | None:
        """Record that ``finished`` of ``total`` sections are done at the time ``now``.

        Args:
            finished: Sections finished so far.
            total: Sections in all.
            now: Seconds on a clock that never goes back.

        Returns:
            Seconds left, to a tenth; None until a section has finished.
        """
        if self._since is None or finished < self._finished:
            self._seconds.clear()
            self._finished, self._since = finished, now
        elif finished > self._finished:
            newly = finished - self._finished
            self._seconds.extend([(now - self._since) / newly] * min(newly, ETA_WINDOW))
            self._finished, self._since = finished, now
        if not self._seconds:
            return None
        mean = sum(self._seconds) / len(self._seconds)
        return round(mean * max(total - finished, 0), 1)


class _FrameWriter:
    """Writer of frames to one stream, a whole line at a time, from any thread."""

    def __init__(self, frames: FrameSink) -> None:
        self._frames = frames
        self._lock = threading.Lock()
        self._lost = False

    def write(self, line: str) -> None:
        """Write one encoded frame.

        A stream that cannot be written has lost its reader. The failure is
        logged once and the frames after it are dropped, so that the jobs can
        be stopped and the process can end in order.
        """
        with self._lock:
            if self._lost:
                return
            try:
                self._frames.write(line)
                self._frames.flush()
            except (OSError, ValueError) as error:
                self._lost = True
                logger.error(
                    "The frames cannot be written (%s: %s); no more are sent",
                    type(error).__name__,
                    error,
                )


LOG_BATCH_SECONDS = 0.05
"""How long the lines logged after one another are gathered into one ``log`` notification."""


class _LogFollower:
    """Sends the lines of a log to the client while it follows, a burst as one notification.

    The thread that logs a line only sets a flag; a thread of the follower
    reads the lines and writes the frame, so that logging never waits for the
    client and a line logged while a frame is written cannot bring another
    write about on the same thread.
    """

    def __init__(self, log: SessionLog) -> None:
        self._log = log
        self._logged = threading.Event()
        self._closed = threading.Event()
        self._guard = threading.Lock()
        self._cursor: int | None = None
        self._thread: threading.Thread | None = None

    def start(self, writer: _FrameWriter) -> None:
        """Send what is followed to a writer, until `close`; nobody follows at first."""
        self._cursor = None
        self._logged.clear()
        self._closed.clear()
        self._thread = threading.Thread(
            target=self._send, args=(writer,), name="belljar-log", daemon=True
        )
        self._thread.start()

    def follow(self, after: int) -> None:
        """Send the lines logged after a cursor, and those logged from here on."""
        with self._guard:
            self._cursor = after
        self._log.on_line = self._logged.set
        self._logged.set()

    def unfollow(self) -> None:
        """Send no more lines."""
        self._log.on_line = None
        with self._guard:
            self._cursor = None

    def close(self) -> None:
        """Stop following and end the thread."""
        self.unfollow()
        self._closed.set()
        self._logged.set()
        if self._thread is not None:
            self._thread.join()

    def _send(self, writer: _FrameWriter) -> None:
        while self._logged.wait() and not self._closed.wait(LOG_BATCH_SECONDS):
            # Cleared before the lines are read: a line logged after the reading sets it again.
            self._logged.clear()
            # Written under the guard: once `unfollow` has returned, no frame of lines follows.
            with self._guard:
                if self._cursor is None:
                    continue
                lines, self._cursor = self._log.since(self._cursor)
                if lines:
                    params = {"lines": lines, "cursor": self._cursor}
                    writer.write(_encode({"jsonrpc": "2.0", "method": "log", "params": params}))


STARTED_MESSAGE = "Started"


class _JobProgress:
    """The progress of one job: notifications that carry the id of its request."""

    def __init__(
        self, request_id: RequestId, writer: _FrameWriter, cancelled: threading.Event
    ) -> None:
        self._request_id = request_id
        self._writer = writer
        self._cancelled = cancelled
        self._eta = SectionEta()

    def started(self) -> None:
        """Tell that the worker has taken the job up."""
        self._notify(
            {
                "current": 0,
                "total": 0,
                "message": STARTED_MESSAGE,
                "section": None,
                "eta_seconds": None,
                "started": True,
            }
        )

    def report(self, current: int, total: int, message: str, *, section: str | None = None) -> None:
        """Send a progress notification, with the time left when it names a section."""
        eta = None
        if section is not None:
            eta = self._eta.update(current, total, time.monotonic())
        self._notify(
            {
                "current": min(current, total),
                "total": total,
                "message": message,
                "section": section,
                "eta_seconds": eta,
            }
        )

    def _notify(self, params: dict[str, Any]) -> None:
        notification = {
            "jsonrpc": "2.0",
            "method": "progress",
            "params": {"id": self._request_id, **params},
        }
        # A report is not worth the run: one that cannot be encoded is left out.
        try:
            line = _encode(notification)
        except (TypeError, ValueError, RecursionError) as error:
            logger.error("A progress report cannot be encoded and is not sent", exc_info=error)
            return
        self._writer.write(line)

    def raise_if_cancelled(self) -> None:
        """Raise `StepCancelled` once the job has been told to stop."""
        if self._cancelled.is_set():
            raise StepCancelled


@dataclass(eq=False)
class _Job:
    """A job request that is queued or running.

    Attributes:
        run: Does the work, on the worker thread.
        cancelled: Set when the job is to stop.
        started: Whether the worker has taken the job up.
    """

    request_id: RequestId
    method: str
    run: JobRun
    cancelled: threading.Event = field(default_factory=threading.Event)
    started: bool = False


@dataclass(eq=False)
class _View:
    """A viewer request that waits or is being computed."""

    request_id: RequestId
    method: str
    run: ViewRun


class _ViewSlots:
    """The viewer requests that wait, at most one of each method, and the one being computed.

    Every request put here is answered once: by whoever computed it, or by
    whoever it was handed back to, by `put` or by `close`.
    """

    def __init__(self) -> None:
        self._changed = threading.Condition()
        self._waiting: dict[str, _View] = {}
        self._computed: _View | None = None
        self._closed = False

    def put(self, view: _View) -> _View | None:
        """Let a request wait, and return the one that will not be computed for it.

        That is the request of its method whose place it takes, or the
        request itself once the slots are closed.
        """
        with self._changed:
            if self._closed:
                return view
            replaced = self._waiting.pop(view.method, None)
            self._waiting[view.method] = view
            self._changed.notify()
        return replaced

    def take(self) -> _View | None:
        """Return the request that has waited longest, blocking until one waits or the slots close.

        Returns:
            The request, which is then the one being computed; None once the
            slots are closed.
        """
        with self._changed:
            while not self._waiting and not self._closed:
                self._changed.wait()
            if self._closed:
                return None
            self._computed = self._waiting.pop(next(iter(self._waiting)))
            return self._computed

    def answer(self, view: _View, send: Callable[[], None]) -> None:
        """Send the answer of the request that was computed, unless `close` gave it back.

        The slots stay locked while it is sent, so that a close which finds
        the request answered finds its answer written.
        """
        with self._changed:
            if self._computed is view:
                self._computed = None
                send()

    def close(self) -> list[_View]:
        """Stop handing requests out; return those that waited and the one being computed."""
        with self._changed:
            self._closed = True
            dropped = list(self._waiting.values())
            if self._computed is not None:
                dropped.append(self._computed)
            self._waiting.clear()
            self._computed = None
            self._changed.notify_all()
        return dropped


class BelljarServer:
    """The methods of the Belljar backend and the settings they work on.

    Attributes:
        config: The settings in force. ``config.set`` replaces the object and
            never changes it in place, so a job keeps the settings its
            request was read under.
    """

    def __init__(self, config: BelljarConfig | None = None, *, user_settings: bool = False) -> None:
        """Make a server.

        Args:
            config: The settings before any setting of the user; the defaults
                when omitted.
            user_settings: Whether the settings file in ``config.home_dir``
                is read, laid over ``config`` and written by the
                ``settings`` methods. Without it those methods answer with an
                error and the server touches no such file.
        """
        self.config = config or BelljarConfig()
        self._user_settings: UserSettings | None = None
        if user_settings:
            self._user_settings = UserSettings(self.config.home_dir, self.config)
            self.config = self._user_settings.applied(self.config)
        self._controls: dict[str, ControlHandler] = {}
        self._jobs: dict[str, JobHandler] = {}
        self._views: dict[str, ViewHandler] = {}
        self._atlas = SharedAtlas()
        self._models = SharedModels()
        self._log = SessionLog()
        self._log_follower = _LogFollower(self._log)
        # Only the worker thread reads or writes these two.
        self._steps: dict[str, PipelineStep[Any]] = {}
        self._steps_config: BelljarConfig | None = None
        # Only the viewer thread reads or writes this one.
        self._atlas_view: AtlasView | None = None
        self._labels_read: tuple[tuple[str, int, int], NDArray[Any]] | None = None

        self.register_control("ping", self._ping)
        self.register_control("config.get", self._get_config)
        self.register_control("config.set", self._set_config)
        self.register_control("settings.get", self._settings_get)
        self.register_control("settings.set", self._settings_set)
        self.register_control("settings.reset", self._settings_reset)
        self.register_control("pipeline.validate", self._validate_step)
        self.register_control("models.status", self._models_status)
        self.register_control("atlas.status", self._atlas_status)
        self.register_control("system.status", self._system_status)
        self.register_control("log.get", self._log_get)
        self.register_control("log.follow", self._log_follow)
        self.register_control("log.unfollow", self._log_unfollow)
        self.register_control("project.open", self._project_open)
        self.register_control("projects.recent", self._projects_recent)
        self.register_control("projects.forget", self._projects_forget)
        self.register_control("project.preview", _project_preview)
        self.register_control(
            "project.preview_edit", lambda params: _project_preview_edit(params, self.config)
        )
        self.register_control("project.status", lambda params: _project_status(params, self.config))
        self.register_control("project.set_order", _project_set_order)
        self.register_control("project.set_settings", _project_set_settings)
        self.register_control("project.rename", self._project_rename)
        self.register_control("project.own_entries", _project_own_entries)
        self.register_control("project.set_detection_images", _project_set_detection_images)
        self.register_control("project.check", _project_check)
        self.register_control("review.detections.get", _review_detections_get)
        self.register_control("review.positions.get", _positions_get)
        self.register_control("review.positions.set", _positions_set)
        self.register_control("review.positions.repredict", _positions_repredict)
        self.register_control("review.mask.get", _review_mask_get)
        self.register_control("review.mask.set", _review_mask_set)
        self.register_job("models.fetch", self._models_fetch)
        self.register_job("atlas.fetch", self._atlas_fetch)
        self.register_job("project.create", self._project_create)
        self.register_job("project.import_legacy", self._project_import_legacy)
        self.register_job("view.build_tiles", _view_build_tiles)
        self.register_control("view.tiles_status", _view_tiles_status)
        self.register_view("view.atlas_slice", self._view_atlas_slice)
        self.register_view("view.region_at", self._view_region_at)
        self.register_view("view.label_outlines", self._view_label_outlines)
        self.register_view("view.label_at", self._view_label_at)
        self.register_view("view.regions", self._view_regions)
        self.register_view("review.labels.get", self._review_labels_get)
        self.register_view("review.labels.set", self._review_labels_set)
        self.register_control("review.alignment.get", _review_alignment_get)
        self.register_control("review.alignment.set", _review_alignment_set)
        for step_name in STEP_NAMES:
            self.register_job(f"pipeline.{step_name}", self._pipeline_job(step_name))

    def register_control(self, method: str, handler: ControlHandler) -> None:
        """Add a method that is answered at once, on the thread that reads the requests.

        Args:
            method: Name of the method.
            handler: Takes the params of a request and returns its result.
                It returns within a moment, since no other request is read
                meanwhile. It raises `InvalidParams` for params it cannot
                take.

        Raises:
            ValueError: If the name is taken.
        """
        self._check_free(method)
        self._controls[method] = handler

    def register_job(self, method: str, handler: JobHandler) -> None:
        """Add a method that is queued and run on the worker thread.

        Args:
            method: Name of the method.
            handler: Takes the params of a request, on the thread that reads
                the requests, and returns the function that does the work.
                It raises `InvalidParams` for params it cannot take, and
                the request is then answered without being queued. The
                function it returns is called on the worker thread with the
                progress of the job and returns the result of the request.

        Raises:
            ValueError: If the name is taken.
        """
        self._check_free(method)
        self._jobs[method] = handler

    def register_view(self, method: str, handler: ViewHandler) -> None:
        """Add a method that is computed on the viewer thread, the newest request of it first.

        Args:
            method: Name of the method.
            handler: Takes the params of a request, on the thread that reads
                the requests, and returns the function that computes its
                result on the viewer thread. It raises `InvalidParams` for
                params it cannot take, and so may the function it returns.
                A request of the method that arrives while another
                waits takes its place, and the function of the one replaced
                is never called.

        Raises:
            ValueError: If the name is taken.
        """
        self._check_free(method)
        self._views[method] = handler

    def run(self, requests: Iterable[str | bytes], frames: FrameSink) -> None:
        """Serve requests until ``shutdown`` or the end of the requests.

        Returns once the worker thread has ended: the running job has been
        cancelled and has stopped, and every request has been answered. The
        viewer thread is not waited for; what it was computing has been
        answered as cancelled and is thrown away.

        Args:
            requests: The lines of the requests; reading the next one may
                block.
            frames: Where the responses and notifications are written.
        """
        root = logging.getLogger()
        root.addHandler(self._log)
        writer = _FrameWriter(frames)
        self._log_follower.start(writer)
        try:
            logger.info("Belljar server started")
            _Session(self._controls, self._jobs, self._views, writer).serve(requests)
            logger.info("Belljar server shut down")
        finally:
            self._log_follower.close()
            root.removeHandler(self._log)

    def _check_free(self, method: str) -> None:
        taken = (self._controls, self._jobs, self._views, _RESERVED_METHODS)
        if any(method in methods for methods in taken):
            raise ValueError(f"the method {method} is already registered")

    def _ping(self, params: Any) -> str:
        """Check that the server answers (``ping``).

        Returns:
            ``"pong"``.
        """
        return "pong"

    def _get_config(self, params: Any = None) -> dict[str, Any]:
        """Report the settings in force (``config.get``).

        Returns:
            Every setting, nested as the settings are.
        """
        return json.loads(self.config.model_dump_json())

    def _set_config(self, params: Any) -> dict[str, Any]:
        """Merge a partial update into the settings in force (``config.set``).

        A job runs on the settings in force when its request was read, so a
        change reaches the jobs requested after it. The change lasts as long
        as the process: nothing is written.

        Args:
            params: The settings to change, nested as the settings are;
                nested objects merge field by field. ``home_dir`` can be
                changed this way and no other.

        Returns:
            The settings as ``config.get`` gives them.

        Raises:
            InvalidParams: If the params are no object or hold a value its
                setting does not take.
        """
        merged = _deep_merge(self._get_config(), _require_object(params))
        try:
            self.config = BelljarConfig.model_validate(merged)
        except ValidationError as e:
            raise _invalid_params("config.set", e) from e
        return self._get_config()

    def _kept_settings(self) -> UserSettings:
        if self._user_settings is None:
            raise RuntimeError("This server keeps no settings file")
        return self._user_settings

    def _settings_get(self, params: Any = None) -> dict[str, Any]:
        """Report the settings of the user, which outlast the process (``settings.get``).

        A file that could not be made sense of does not keep the server from
        starting: ``status`` says what was found and ``problem`` is a
        sentence fit to show, the defaults are in force in its place, and
        the file is written over when a setting is next changed.
        `belljar.io.user_settings` describes the file and says which
        sections of the configuration it keeps: those of the app, and not
        ``training`` or ``estimation.data_generation``. The settings of a
        project are not among these.

        Returns:
            ``{"values": {...}, "defaults": {...}, "path": str, "status":
            "ok" | "missing" | "unreadable" | "malformed" | "newer_version" |
            "invalid", "problem": str | null}``. ``values`` holds what the
            user set and nothing else, nested as the settings are;
            ``defaults`` holds every setting at its default; ``path`` is the
            file in the data directory that keeps the values, which were
            laid over the defaults when the server started.

        Raises:
            RuntimeError: If the server keeps no settings file.
        """
        kept = self._kept_settings()
        return {
            "values": kept.values,
            "defaults": kept.defaults,
            "path": str(kept.path),
            "status": kept.status,
            "problem": kept.problem,
        }

    def _settings_set(self, params: Any) -> dict[str, Any]:
        """Change settings of the user and write them to their file (``settings.set``).

        The values given are laid over the values kept, written to the file,
        and put in force for the requests that follow, as ``config.set``
        does. The change is laid over the file as it stands, which another
        server on the same data directory may have written since this one
        started.

        Returns:
            The settings of the user as ``settings.get`` gives them.

        Raises:
            InvalidParams: If a name is no setting, ``home_dir`` and what
                the file does not keep among them, or a value is one its
                setting does not take, each problem starting with the name
                of its setting; nothing is then written or changed.
            SettingsError: If the file cannot be written, with a message fit
                to show; nothing is changed.
        """
        request = _project_request(_SettingsSetParams, "settings.set", params)
        kept = self._kept_settings()
        try:
            # Checked against the settings in force too, which may differ from the defaults by
            # what ``config.set`` changed.
            config = BelljarConfig.model_validate(
                merge_settings(self.config.model_dump(mode="json"), request.values)
            )
            kept.set(request.values)
        except NotASetting as error:
            raise _not_a_setting("settings.set", error.problems) from error
        except ValidationError as e:
            raise _invalid_params("settings.set", e) from e
        self.config = config
        return self._settings_get()

    def _settings_reset(self, params: Any = None) -> dict[str, Any]:
        """Put settings of the user back to their defaults (``settings.reset``).

        The settings named are taken out of the file of the user and their
        defaults put in force.

        Returns:
            The settings of the user as ``settings.get`` gives them.

        Raises:
            InvalidParams: If a name is no setting, or the reset would leave
                settings that do not go together; nothing is then changed.
        """
        request = _project_request(_SettingsResetParams, "settings.reset", params or {})
        kept = self._kept_settings()
        restored = [self.config]

        def check(keys: list[str]) -> None:
            # The settings in force may differ from the file by what ``config.set`` changed,
            # and have to go with the defaults that return as well.
            values = self.config.model_dump(mode="json")
            for key in keys:
                *above, last = key.split(".")
                holder = values
                for name in above:
                    holder = holder[name]
                holder[last] = kept.default_of(key)
            try:
                restored[0] = BelljarConfig.model_validate(values)
            except ValidationError as error:
                raise NotASetting(validation_problems(error)) from error

        try:
            kept.reset(request.keys, check)
        except NotASetting as error:
            raise _not_a_setting("settings.reset", error.problems) from error
        self.config = restored[0]
        return self._settings_get()

    def _validate_step(self, params: Any) -> dict[str, Any]:
        """Check the params of a step, without running or importing it (``pipeline.validate``).

        Args:
            params: ``{"step": <name>, "params": {...}}``: the name of the
                step and the params to check for it, an empty object unless
                given.

        Returns:
            ``{"valid": bool, "errors": [str]}``, with one error for each
            field that is wrong.

        Raises:
            InvalidParams: If ``step`` is missing or names no step.
        """
        request = _require_object(params)
        step_name = request.get("step")
        if not isinstance(step_name, str):
            raise InvalidParams("step: field required")
        try:
            model_class = params_model(step_name)
        except KeyError:
            raise InvalidParams(f"Unknown pipeline step: {step_name}") from None
        try:
            model_class.model_validate(request.get("params", {}))
        except ValidationError as e:
            return {"valid": False, "errors": _validation_messages(e)}
        return {"valid": True, "errors": []}

    def _pipeline_job(self, step_name: str) -> JobHandler:
        """Return the handler of ``pipeline.<step_name>``, which runs the step in a project."""

        def accept(params: Any) -> JobRun:
            """Run a step for the sections of a project (``pipeline.<step>``).

            The six methods are ``pipeline.max_projection``,
            ``pipeline.sharpen``, ``pipeline.estimate``, ``pipeline.align``,
            ``pipeline.detect`` and ``pipeline.count``. The step reads and
            writes the fixed paths of the project, does only the sections it
            has yet to be run for, as `belljar.pipeline.project_run` tells,
            and records each in the project.

            While a section is worked on, the step may send further progress
            notifications that name it, with the same ``current`` and the
            stage of the work as ``message``.

            Args:
                params: ``{"project": str, "sections": [str] | null, "force":
                    bool}`` beside the options of the step, as the params
                    model of the step in `belljar.pipeline.params` describes
                    them.

            Returns:
                ``{"success": bool, "output_path": ..., "metrics": {...},
                "errors": [str], "warnings": [str], "sections": [...]}``.
                ``sections`` holds one ``{"section": str, "outcome": "done" |
                "skipped" | "failed" | "cancelled", "reason": str | null,
                "error": str | null}`` per section asked for, in the order
                asked. ``reason`` is a code (``input_missing``,
                ``not_a_stack``, ``no_detection_image``, ``not_projected``,
                ``section_not_found``, ``image_unreadable``,
                ``out_of_memory``, ``failed``, or one of those of an atlas
                or a model that is not ready) and ``error`` a sentence fit
                to show, never the words of an exception. A step that could
                do nothing because an atlas or a model is not ready has
                ``"reason"`` in its result, and that sentence as its
                ``errors``.

            Raises:
                InvalidParams: If the params do not fit the step, or the
                    project cannot be read.
                StepCancelled: If the job is cancelled, with the list of
                    sections as ``error.data.sections``; a cancelled step
                    leaves the files of the sections it finished and no file
                    half written under its final name.
            """
            try:
                model = params_model(step_name).model_validate(_require_object(params))
            except ValidationError as e:
                raise _invalid_params(f"pipeline.{step_name}", e) from e
            config = self.config

            def run(progress: Progress) -> dict[str, Any]:
                with _project_errors():
                    result = run_in_project(
                        step_name,
                        config,
                        model,
                        progress,
                        lambda settings: self._step(step_name, settings),
                    )
                return _step_result_to_dict(result)

            return run

        return accept

    def _step(self, step_name: str, config: BelljarConfig) -> PipelineStep[Any]:
        """Return the step that runs under ``config``, importing and making it on first use.

        The steps are made again only when the settings differ in value from
        those the steps were made under. Every step reads the atlas the
        viewer reads, which outlives the steps while the atlas settings stay
        as they are, and takes its models from the holder of the server,
        which keeps each while the weight file and the settings that define
        it stay as they are.
        """
        if config != self._steps_config:
            self._steps = {}
            self._steps_config = config
        step = self._steps.get(step_name)
        if step is None:
            step = step_class(step_name)(config, self._atlas.provider(config), self._models)
            self._steps[step_name] = step
        return step

    def _view_atlas_slice(self, params: Any) -> ViewRun:
        """Cut a plane through the atlas as the align step cuts it (``view.atlas_slice``).

        The atlas is that of the settings in force when the request is
        computed, the one the pipeline uses. The first request that needs it
        loads it, and decodes its files when that was never done, and is
        answered when that is over: seconds to minutes, with no notification
        meanwhile.

        Returns:
            ``{"width": int, "height": int, "reference_png": str,
            "outlines_png": str, "pixel_um": number}``. Both images are
            base64 PNG of that width and height, the reference in 8-bit grey
            and the outlines in one bit, set where the region of a pixel
            differs from that of the pixel to its right or below. A slice
            whose longer side is over ``max_size`` is shown smaller, and
            ``pixel_um`` is the size of a pixel as shown. The reference of
            an atlas that has no reference volume is painted from the labels
            of the slice. With ``mask`` the answer also has ``"mask_png":
            str``, an image like the outlines, set where the align step
            would erase the slice for that mask.

        Raises:
            InvalidParams: If the plane holds none of the atlas, or
                ``region`` is ``"C"`` or ``"NC"`` and the atlas does not
                name the cerebrum.
            AtlasUnavailableError: If a BrainGlobe atlas is not ready on
                this machine, with the reason ``"atlas_missing"``: nothing
                is downloaded for a slice, and ``atlas.fetch`` makes it
                ready.
        """
        request = _project_request(_AtlasSliceShownParams, "view.atlas_slice", params)
        return lambda: self._on_slice(request, lambda view, plane: view.slice(plane, request.mask))

    def _view_region_at(self, params: Any) -> ViewRun:
        """Name the structure under a pixel of an atlas slice (``view.region_at``).

        The slice is named as ``view.atlas_slice`` takes it, and the pixel
        is one of the images that method gives for it.

        Returns:
            ``{"id": int, "acronym": str | null, "name": str | null}``;
            outside the brain the id is 0 and the rest null.

        Raises:
            InvalidParams: As ``view.atlas_slice``, and if the pixel is
                outside the slice.
            AtlasUnavailableError: As ``view.atlas_slice``.
        """
        request = _project_request(_RegionAtParams, "view.region_at", params)
        return lambda: self._on_slice(
            request, lambda view, plane: view.region_at(plane, request.x, request.y)
        )

    def _view_label_outlines(self, params: Any) -> ViewRun:
        """Draw the borders between the labels of an aligned section (``view.label_outlines``).

        The labels are those the count step reads, with the edits of
        ``review.labels.set`` applied.

        Returns:
            ``{"label_width": int, "label_height": int, "width": int,
            "height": int, "outlines_png": str}``: the size of the label
            map, and a base64 PNG of the width and height given, at most
            ``max_size`` on its longer side.

        Raises:
            InvalidParams: If the project cannot be read or the section is
                not aligned.
        """
        request = _project_request(_LabelOutlinesParams, "view.label_outlines", params)
        return lambda: self._label_outlines(request)

    def _view_label_at(self, params: Any) -> ViewRun:
        """Name the structure under a pixel of an aligned section (``view.label_at``).

        The pixel is one of the label map of the section, with the edits of
        ``review.labels.set`` applied.

        Returns:
            ``{"id": int, "acronym": str | null, "name": str | null}``;
            where there is no label the id is 0 and the rest null.

        Raises:
            InvalidParams: If the project cannot be read, the section is not
                aligned, or the pixel is outside the labels.
        """
        request = _project_request(_LabelAtParams, "view.label_at", params)
        return lambda: self._label_at(request)

    def _view_regions(self, params: Any) -> ViewRun:
        """List the regions of the atlas of a project (``view.regions``).

        Returns:
            ``{"regions": [{"id": int, "acronym": str, "name": str}]}``, by
            acronym.

        Raises:
            InvalidParams: If the project cannot be read.
        """
        request = _project_request(_ReviewParams, "view.regions", params)
        return lambda: self._regions(request)

    def _review_labels_get(self, params: Any) -> ViewRun:
        """Report the edits made to the labels of an aligned section (``review.labels.get``).

        The edits are those a person made; `belljar.io.label_edits` keeps
        them.

        Returns:
            ``{"section": str, "width": int, "height": int, "edits":
            [{"kind": "erase" | "repaint" | "layers_to_parents", "polygon":
            [[x, y], ...], "region": int}], "edits_limit": int,
            "vertices_limit": int}``, the size being that of the label map
            the polygons are given in. An erased area is outside the brain
            and a repainted one belongs to ``region``, which is there for it
            only. ``{"kind": "layers_to_parents"}`` has no polygon: it turns
            every cortical layer of the whole section into the region
            directly above it in the atlas.

        Raises:
            InvalidParams: If the project cannot be read or the section is
                not aligned.
        """
        request = _project_request(_LabelParams, "review.labels.get", params)
        return lambda: self._label_edits(request)

    def _review_labels_set(self, params: Any) -> ViewRun:
        """Replace the edits to the labels of an aligned section (``review.labels.set``).

        Layers are converted to their parents by adding ``{"kind":
        "layers_to_parents"}`` to the list, and the conversion is undone by
        saving the list without it. ``view.label_outlines`` and
        ``view.label_at`` then answer of the labels with these edits
        applied, as the count step reads them, and the ``Label`` and the
        ``Composite`` picture of the section are written again to show
        them.

        Returns:
            The edits as ``review.labels.get`` gives them, and ``"warning":
            str | null``: a sentence fit to show when the edits were kept
            and the two pictures could not be written, so that they still
            show the labels as they were; null when the pictures show the
            edits.

        Raises:
            InvalidParams: As ``review.labels.get``, and if there are too
                many edits or corners, a corner is outside the label map, or
                a region is one the atlas has not.
        """
        request = _project_request(_LabelEditsSetParams, "review.labels.set", params)
        return lambda: self._set_label_edits(request)

    def _structures(self, project: Project) -> dict[int, dict[str, Any]]:
        config = self.config.with_age_range(project.state.settings.age)
        return self._atlas.provider(config).structure_map

    def _regions(self, request: _ReviewParams) -> dict[str, Any]:
        with _project_errors():
            project = Project.open(request.project)
        regions = [
            {"id": structure_id, "acronym": entry["acronym"], "name": entry["name"]}
            for structure_id, entry in self._structures(project).items()
            if structure_id > 0
        ]
        return {"regions": sorted(regions, key=lambda region: region["acronym"].lower())}

    def _label_edits(self, request: _LabelParams) -> dict[str, Any]:
        from belljar.io.label_edits import EDITS_LIMIT, VERTICES_LIMIT, read_label_edits

        project, labels = self._labels(request)
        height, width = labels.shape[:2]
        with _project_errors():
            edits = read_label_edits(project, request.section)
        return {
            "section": request.section,
            "width": width,
            "height": height,
            "edits": [edit.to_dict() for edit in edits],
            "edits_limit": EDITS_LIMIT,
            "vertices_limit": VERTICES_LIMIT,
        }

    def _set_label_edits(self, request: _LabelEditsSetParams) -> dict[str, Any]:
        from belljar.io.label_edits import set_label_edits

        project, labels = self._labels(request)
        height, width = labels.shape[:2]
        # The atlas is loaded only when a region has to be looked up in it.
        repainted = any(edit.region is not None for edit in request.edits)
        try:
            with _project_errors():
                set_label_edits(
                    project,
                    request.section,
                    request.edits,
                    shape=(height, width),
                    regions=self._structures(project).keys() if repainted else (),
                )
        except ValueError as error:
            raise InvalidParams(str(error)) from error
        warning = self._write_label_pictures(request)
        return {**self._label_edits(request), "warning": warning}

    def _write_label_pictures(self, request: _LabelParams) -> str | None:
        """Write the pictures that show the labels of a section as they are counted.

        The edits are kept whether or not the pictures can be written.

        Returns:
            None, or a sentence fit to show when the pictures stay as they
            were: the image is not there or cannot be read, or the folder
            cannot be written.
        """
        from belljar.imaging.polarity import load_image, to_grey_uint8
        from belljar.io.atomic import write_whole
        from belljar.pipeline.alignment_pictures import label_pictures, picture_path
        from belljar.viewer.tile_status import best_image

        project, labels = self._labels(request)
        try:
            section = project.sections_named([request.section])[0]
            image = to_grey_uint8(load_image(best_image(project, section).path))
            pictures = label_pictures(image, labels, self._structures(project))
            for kind, picture in pictures.items():
                path = picture_path(project.folder / "annotations", kind, request.section)
                write_whole(path, picture)
        except (OSError, ValueError) as error:
            logger.warning(
                "The pictures of the labels of %s cannot be written (%s: %s)",
                request.section,
                type(error).__name__,
                error,
            )
            return (
                "The edits are saved, but the Label and Composite pictures of this section "
                "could not be written and still show the labels as they were."
            )
        return None

    def _labels(self, request: _LabelParams) -> tuple[Project, NDArray[Any]]:
        """Return the labels of a section as they are counted, read again only when a file changes.

        Raises:
            InvalidParams: If the project cannot be read or the section is
                not aligned.
        """
        from belljar.atlas.hierarchy import layer_parents
        from belljar.io.label_edits import effective_labels, label_edits_path

        with _project_errors():
            project = Project.open(request.project)
            if not project.is_done("align", request.section):
                raise InvalidParams(f"the section {request.section} is not aligned")
        path = project.output_path("align", request.section)
        edits = label_edits_path(project, request.section)
        edited = edits.stat().st_mtime_ns if edits.is_file() else 0
        key = (str(path), path.stat().st_mtime_ns, edited)
        if self._labels_read is None or self._labels_read[0] != key:
            with _project_errors():
                # The atlas is loaded only when an edit has to look a layer up in it.
                labels = effective_labels(
                    project,
                    request.section,
                    layer_parents=lambda: layer_parents(self._structures(project)),
                )
                self._labels_read = (key, labels)
        return project, self._labels_read[1]

    def _label_outlines(self, request: _LabelOutlinesParams) -> dict[str, Any]:
        from belljar.viewer.atlas_view import outlines_png

        _, labels = self._labels(request)
        height, width = labels.shape[:2]
        return {
            "label_width": width,
            "label_height": height,
            **outlines_png(labels, request.max_size),
        }

    def _label_at(self, request: _LabelAtParams) -> dict[str, Any]:
        project, labels = self._labels(request)
        height, width = labels.shape[:2]
        if not (0 <= request.x < width and 0 <= request.y < height):
            raise InvalidParams(
                f"the point ({request.x}, {request.y}) is outside the labels, which are "
                f"{width} by {height} pixels"
            )
        structure_id = int(labels[request.y, request.x])
        entry = self._structures(project).get(structure_id) if structure_id else None
        return {
            "id": structure_id,
            "acronym": None if entry is None else entry["acronym"],
            "name": None if entry is None else entry["name"],
        }

    def _on_slice(
        self,
        request: _AtlasSliceParams,
        answer: Callable[[AtlasView, SliceRequest], dict[str, Any]],
    ) -> dict[str, Any]:
        """Answer a viewer request about a plane of the atlas, on the viewer thread.

        The atlas is that of the settings in force when this runs, not of
        those the request was read under: a request that waited through a
        change of settings would otherwise bring back the atlas the change
        let go.
        """
        from belljar.viewer.atlas_view import AtlasView, SliceRequest

        config = self.config
        atlas = self._atlas.provider(config)
        view = self._atlas_view
        if view is None or view.atlas is not atlas:
            view = self._atlas_view = AtlasView(atlas, config.atlas.cerebrum_parent_ids)
        # Loaded here, so that what goes wrong with the files of the atlas is not taken for a
        # plane that cannot be cut.
        view.load()
        plane = SliceRequest(
            ap=request.ap,
            angle_x=request.angle_x,
            angle_y=request.angle_y,
            hemisphere=request.hemisphere,
            region=request.region,
            tilt_model=request.tilt_model,
            max_size=request.max_size,
        )
        try:
            return answer(view, plane)
        except ValueError as error:
            raise InvalidParams(str(error)) from error

    def _models_status(self, params: Any = None) -> dict[str, Any]:
        """Report the weight files as they stand, without hashing any (``models.status``).

        Returns:
            ``{"models_dir": str, "files": [...]}``: the weights of the
            registration, then the position estimator and the two cell
            detectors. Each file has ``name``, ``title``, ``file_name``,
            ``path``, ``state``, ``size``, ``size_on_disk``, ``sha256``,
            ``url`` and ``licence``, and ``credit`` when it has one. The
            ``state`` of a file is ``verified``, ``unverified``,
            ``wrong_size`` or ``missing``.
        """
        return _models_status(self.config)

    def _models_fetch(self, params: Any) -> JobRun:
        """Download the missing weight files and verify the ones that are there (``models.fetch``).

        A download is reported through progress notifications counting
        bytes, and is where a cancelled job stops. A file that fails does
        not stop the others.

        Returns:
            ``{"success": bool, "errors": [str]}`` and the status of every
            file as ``models.status`` gives it. The message of a file that
            failed is in ``errors``.

        Raises:
            StepCancelled: If the job is cancelled.
        """
        config = self.config

        def run(progress: Progress) -> dict[str, Any]:
            from belljar.io.model_files import model_files
            from belljar.io.verified_files import ensure_files

            errors = ensure_files(
                model_files(),
                config.models_dir,
                progress=download_progress(progress),
            )
            return {
                "success": not errors,
                "errors": [str(error) for error in errors],
                **_models_status(config),
            }

        return run

    def _atlas_status(self, params: Any = None) -> dict[str, Any]:
        """Report the files and caches of the configured atlas (``atlas.status``).

        No file is hashed, nothing is downloaded and BrainGlobe is not
        loaded.

        Returns:
            An object whose ``files`` lists the annotation and the reference
            image the configuration selects, each as ``models.status``
            describes a weight file, with ``cache_path`` and ``cache_built``
            telling whether the volume has been decoded into the atlas
            cache, and ``credit`` for a file that has one. It is empty for a
            BrainGlobe atlas, which keeps its own files. ``atlas_name``,
            ``reference_name`` and ``age_range`` are those of the settings
            as they are written there. ``selected_atlas_name`` and
            ``selected_reference_name`` are the atlas and the reference in
            use, with the age range and the default reference resolved.
            ``age_ranges`` lists every age range with its ``ages``, its
            ``atlas_name`` and whether the atlas is ``on_disk``.
            ``atlas_files_dir`` and ``atlas_cache_dir`` are the folders of
            the files and of the cache.
        """
        return _atlas_status(self.config)

    def _system_status(self, params: Any = None) -> dict[str, Any]:
        """Report what the machine offers a run (``system.status``).

        The first request takes a few seconds, during which no other request
        is read; no model is loaded.

        Returns:
            ``{"gpu": {"available": bool, "kind": "cuda" | "mps" | null,
            "name": str | null}, "disk": {"path": str, "free_bytes": int |
            null}}``. The GPU is the device the registration models pick for
            themselves: the Apple GPU when torch can use it (``"mps"``),
            then a CUDA device, and none when they would run on the CPU.
            ``name`` is that of the CUDA device, or of the Apple chip when
            the system tells it and ``"Apple GPU"`` otherwise.
            ``free_bytes`` is the space left on the volume that holds the
            data directory, and null when that cannot be told.
        """
        return {"gpu": _gpu(), "disk": _free_disk(self.config.home_dir)}

    def _log_get(self, params: Any = None) -> dict[str, Any]:
        """Report what the server has logged since it started (``log.get``).

        The server keeps the latest 5000 lines of the session; older ones
        are not given.

        Returns:
            ``{"lines": [{"level": str, "time": str, "message": str}],
            "cursor": int}``, the lines oldest first. ``level`` is
            ``"DEBUG"``, ``"INFO"``, ``"WARNING"``, ``"ERROR"`` or
            ``"CRITICAL"``, ``time`` is in ISO 8601 with its offset, and
            ``message`` is the text of the line, followed by the traceback
            when it reports an exception.

        Raises:
            InvalidParams: If the cursor is not a whole number of 0 or more.
        """
        try:
            request = _LogGetParams.model_validate(params or {})
        except ValidationError as e:
            raise _invalid_params("log.get", e) from e
        lines, cursor = self._log.since(request.after)
        return {"lines": lines, "cursor": cursor}

    def _log_follow(self, params: Any = None) -> None:
        """Send the lines the server logs as it logs them (``log.follow``).

        From here until ``log.unfollow`` the lines arrive in ``log``
        notifications, whose params are what ``log.get`` answers: the lines
        logged within a moment of each other come in one notification. The
        lines already logged after the cursor come first. Following again
        moves the cursor.

        Returns:
            ``null``.

        Raises:
            InvalidParams: If the cursor is not a whole number of 0 or more.
        """
        try:
            request = _LogGetParams.model_validate(params or {})
        except ValidationError as e:
            raise _invalid_params("log.follow", e) from e
        self._log_follower.follow(request.after)

    def _log_unfollow(self, params: Any = None) -> None:
        """Stop sending the lines the server logs (``log.unfollow``).

        Returns:
            ``null``. No ``log`` notification comes after it.
        """
        self._log_follower.unfollow()

    def _project_open(self, params: Any) -> dict[str, Any]:
        """Open a project and put it at the head of the recent projects (``project.open``).

        Returns:
            The folder and the content of its ``project.json``, which is the
            only file read: the name, the settings and the sections in
            order, each with what was read of its image and the state of the
            steps run for it. With ``sections`` false, the sections are left
            out. ``settings`` holds the settings of the project as they are
            kept, those of its steps under ``sharpen``, ``detect`` and
            ``count``, where a detection option that was never set is null.
            ``step_settings`` holds the same three with the value each step
            runs by in place of every null, as
            `belljar.pipeline.step_settings.step_settings` gives them.

        Raises:
            InvalidParams: If the folder holds no project the server can
                read.
        """
        opened = _project_open(params, self.config)
        _remember(self.config.home_dir, opened)
        return opened

    def _project_create(self, params: Any) -> JobRun:
        """Make a project of the images of a folder, or of those listed (``project.create``).

        The header of every image is read, with a progress notification
        before each that names its section, and a cancelled job stops before
        the next. The project is put at the head of the recent projects.
        Cancelled or failed, the job leaves no ``project.json`` and no
        folder it made, and the recent projects as they were.

        Returns:
            The project as ``project.open`` gives it.

        Raises:
            InvalidParams: If the project refuses what it is given, once the
                job runs: a folder that holds a project already, an image
                that cannot be read, or an image of a kind the steps do not
                read, with a sentence that names the first such file and the
                reason.
            StepCancelled: If the job is cancelled.
        """
        create = _project_create(params)
        home_dir = self.config.home_dir

        def run(progress: Progress) -> dict[str, Any]:
            created = create(progress)
            _remember(home_dir, created)
            return created

        return run

    def _project_import_legacy(self, params: Any) -> JobRun:
        """Make a project of the output folders of the desktop app (``project.import_legacy``).

        `belljar.pipeline.legacy_import` describes what is brought in. The
        images are read as ``project.create`` reads them, then the outputs
        of each section are brought in, with a progress notification before
        each section. The project is put at the head of the recent projects.
        Cancelled or failed, the job leaves no project and no file it wrote.

        Returns:
            The project as ``project.open`` gives it and, under ``import``,
            ``{"imported": {step: number of sections}, "unmatched":
            [{"source": str, "file": str | null, "section": str | null,
            "reason": str}]}``: what was brought in, and each file or
            section that was not with the reason.

        Raises:
            InvalidParams: If the project refuses what it is given.
            StepCancelled: If the job is cancelled.
        """
        request = _project_request(_ProjectImportLegacyParams, "project.import_legacy", params)
        config = self.config

        def run(progress: Progress) -> dict[str, Any]:
            from belljar.pipeline.legacy_import import LegacySources, import_legacy

            with _project_errors():
                project, report = import_legacy(
                    request.folder,
                    LegacySources(**request.sources.model_dump()),
                    config,
                    progress,
                    name=request.name,
                    settings=request.settings,
                )
            imported = {**_project_to_dict(project), "import": report}
            _remember(config.home_dir, imported)
            return imported

        return run

    def _project_rename(self, params: Any) -> dict[str, str]:
        """Give a project another name (``project.rename``).

        The name is what the project is shown by. No folder and no file is
        renamed, no output is named by it, and no step has anything to do
        again. Two projects may have the same name. The recent projects
        list the project by its new name.

        Returns:
            ``{"folder": str, "name": str}``: the name as it is kept,
            without the spaces around it.

        Raises:
            InvalidParams: If the folder holds no project the server can
                read, or the name is empty or longer than 100 characters.
        """
        request = _project_request(_ProjectRenameParams, "project.rename", params)
        with _project_errors():
            project = Project.open(request.folder)
            project.set_name(request.name)
        renamed = {"folder": str(project.folder), "name": project.state.name}
        _remember(self.config.home_dir, renamed)
        return renamed

    def _projects_recent(self, params: Any = None) -> dict[str, Any]:
        """List the projects opened or made through this server (``projects.recent``).

        The list is kept in the data directory. No project is read and no
        folder looked into.

        Returns:
            ``{"projects": [{"folder": str, "name": str, "last_opened": str,
            "missing": bool}]}``, newest first and 50 at most. ``missing``
            is true for a folder that holds no ``project.json``; such a
            project stays on the list until it is forgotten.

        Raises:
            RecentProjectsError: If the list is there and cannot be read,
                with a message fit to show; the list is left as it is.
        """
        return {"projects": recent_projects.listed(self.config.home_dir)}

    def _projects_forget(self, params: Any) -> dict[str, bool]:
        """Take a folder off the recent projects, touching nothing in it (``projects.forget``).

        Returns:
            ``{"forgotten": bool}``, false when the folder was not on the
            list.

        Raises:
            RecentProjectsError: If the list cannot be read or written, with
                a message fit to show.
        """
        request = _project_request(_ProjectParams, "projects.forget", params)
        return {"forgotten": recent_projects.forget(self.config.home_dir, request.folder)}

    def _atlas_fetch(self, params: Any) -> JobRun:
        """Make the configured atlas ready (``atlas.fetch``).

        The files of the atlas are fetched and verified, then decoded. The
        job runs and reports as ``models.fetch`` does. Once every file is
        verified, each volume that is not in the atlas cache is decoded into
        it, which takes longer than the check; meanwhile the progress
        notifications say which file is being decoded and count the passes
        over it, and a cancelled job stops before the next pass. A
        BrainGlobe atlas that is not on this machine is downloaded by
        BrainGlobe, which reports no progress here.

        Args:
            params: ``{"age_range": <name>}``, optional: the atlas of that
                age range is made ready in place of the configured one, and
                the settings stay as they are.

        Returns:
            ``{"success": bool, "errors": [str]}`` and the status of every
            file as ``atlas.status`` gives it.

        Raises:
            InvalidParams: If there is a param other than ``age_range``, or
                the age range is none.
            StepCancelled: If the job is cancelled.
        """
        request = {} if params is None else _require_object(params)
        unknown = sorted(set(request) - {"age_range"})
        if unknown:
            raise InvalidParams(f"{unknown[0]}: extra inputs are not permitted")
        config = self.config
        if "age_range" in request:
            try:
                config = config.with_age_range(request["age_range"])
            except ValidationError as e:
                raise _invalid_params("atlas.fetch", e) from e

        def run(progress: Progress) -> dict[str, Any]:
            from belljar.atlas.prepare import prepare_atlas

            errors = prepare_atlas(
                config, download=download_progress(progress), decode=decode_progress(progress)
            )
            return {
                "success": not errors,
                "errors": [str(error) for error in errors],
                **_atlas_status(config),
            }

        return run


class _Session:
    """One run of the server: the thread that reads, the worker, and the jobs between them."""

    def __init__(
        self,
        controls: dict[str, ControlHandler],
        jobs: dict[str, JobHandler],
        views: dict[str, ViewHandler],
        writer: _FrameWriter,
    ) -> None:
        self._controls = controls
        self._jobs = jobs
        self._views = views
        self._writer = writer
        # Guards the jobs in progress and whether each has started; a job is in the mapping from
        # the reading of its request until just before its response is written.
        self._lock = threading.Lock()
        self._in_progress: dict[RequestId, _Job] = {}
        self._queue: queue.SimpleQueue[_Job | None] = queue.SimpleQueue()
        self._worker = threading.Thread(target=self._work, name="belljar-worker")
        self._view_slots = _ViewSlots()
        # A daemon: the atlas it may be loading when the server stops cannot be interrupted.
        self._viewer = threading.Thread(target=self._view, name="belljar-viewer", daemon=True)

    def serve(self, requests: Iterable[str | bytes]) -> None:
        """Handle the requests until ``shutdown`` or their end, then stop the jobs."""
        self._worker.start()
        self._viewer.start()
        try:
            for line in requests:
                if line.strip() and not self._take(line):
                    break
        finally:
            self._stop()

    def _take(self, line: str | bytes) -> bool:
        """Handle one request; return False when it asks the server to shut down."""
        try:
            request = json.loads(line, parse_constant=_not_json)
        except (ValueError, RecursionError) as error:
            self._send(_error(None, PARSE_ERROR, f"Parse error: {error}"))
            return True
        if not isinstance(request, dict):
            self._send(_error(None, INVALID_REQUEST, "Invalid Request: must be a JSON object"))
            return True

        request_id = request.get("id")
        if request_id is not None and not _is_id(request_id):
            request_id, problem = None, _ID_PROBLEM
        else:
            problem = _request_problem(request)
        if problem is not None:
            self._send(_error(request_id, INVALID_REQUEST, f"Invalid Request: {problem}"))
            return True
        method: str = request["method"]
        params = request.get("params", {})

        if method == "shutdown":
            if request_id is not None:
                self._send(_result(request_id, None))
            return False
        control = self._cancel if method == "cancel" else self._controls.get(method)
        job = self._jobs.get(method)
        view = self._views.get(method)
        if control is not None:
            self._answer(request_id, method, control, params)
        elif job is not None:
            self._queue_job(request_id, method, job, params)
        elif view is not None:
            self._queue_view(request_id, method, view, params)
        elif request_id is not None:
            self._send(_error(request_id, METHOD_NOT_FOUND, f"Method not found: {method}"))
        return True

    def _answer(
        self, request_id: RequestId | None, method: str, handler: ControlHandler, params: Any
    ) -> None:
        try:
            response = _result(request_id, handler(params))
        except Exception as error:
            response = _failure(request_id, method, error)
        if request_id is not None:
            self._send(response, method)

    def _queue_job(
        self, request_id: RequestId | None, method: str, handler: JobHandler, params: Any
    ) -> None:
        if request_id is None:
            self._send(
                _error(
                    None,
                    INVALID_REQUEST,
                    f"Invalid Request: {method} runs as a job, and a job request needs an id",
                )
            )
            return
        # Only this thread adds jobs, so an id that is free here is still free below.
        with self._lock:
            taken = request_id in self._in_progress
        if taken:
            self._send(
                _error(
                    request_id,
                    INVALID_REQUEST,
                    f"Invalid Request: a job with the id {request_id!r} is still queued or running",
                )
            )
            return
        try:
            run = handler(params)
        except Exception as error:
            self._send(_failure(request_id, method, error), method)
            return
        job = _Job(request_id, method, run)
        with self._lock:
            self._in_progress[request_id] = job
        self._queue.put(job)

    def _queue_view(
        self, request_id: RequestId | None, method: str, handler: ViewHandler, params: Any
    ) -> None:
        if request_id is None:
            self._send(
                _error(
                    None,
                    INVALID_REQUEST,
                    f"Invalid Request: {method} is answered later, and such a request needs an id",
                )
            )
            return
        try:
            run = handler(params)
        except Exception as error:
            self._send(_failure(request_id, method, error), method)
            return
        dropped = self._view_slots.put(_View(request_id, method, run))
        if dropped is not None:
            self._send(_cancelled(dropped.request_id))

    def _view(self) -> None:
        while (view := self._view_slots.take()) is not None:
            self._compute(view)

    def _compute(self, view: _View) -> None:
        try:
            response = _result(view.request_id, view.run())
        # Whatever a viewer request fails by, it is answered and the next one computed.
        except BaseException as error:
            response = _failure(view.request_id, view.method, error)
        self._view_slots.answer(view, lambda: self._send(response, view.method))

    def _cancel(self, params: Any) -> dict[str, bool]:
        """Stop a job that is queued or running (``cancel``).

        A queued job is dropped and its request answered with -32800 at
        once. A running job is told to stop and answers its own request:
        with -32800 when it stopped, which it does before its next section
        or the next chunk of its download, or with its result when it had
        nothing left to stop before.

        Args:
            params: ``{"id": <id of a job request>}``.

        Returns:
            ``{"cancelled": true}`` when that job was queued or running,
            ``{"cancelled": false}`` otherwise.

        Raises:
            InvalidParams: If ``id`` is missing or is not one a request may
                have.
        """
        target = _require_object(params).get("id")
        if target is None or not _is_id(target):
            raise InvalidParams(f"id: the id of a job request is required; an {_ID_PROBLEM}")
        with self._lock:
            job = self._in_progress.get(target)
            if job is None:
                return {"cancelled": False}
            job.cancelled.set()
            queued = not job.started
            if queued:
                del self._in_progress[target]
        if queued:
            self._send(_cancelled(job.request_id))
        return {"cancelled": True}

    def _stop(self) -> None:
        """Cancel the running job and the viewer requests, drop what waits, wait for the worker.

        This is what ``shutdown`` and the end of standard input do: every
        request dropped or cancelled is answered with -32800.
        """
        for view in self._view_slots.close():
            self._send(_cancelled(view.request_id))
        with self._lock:
            for job in self._in_progress.values():
                job.cancelled.set()
            queued = [job for job in self._in_progress.values() if not job.started]
            for job in queued:
                del self._in_progress[job.request_id]
        for job in queued:
            self._send(_cancelled(job.request_id))
        self._queue.put(None)
        self._worker.join()

    def _work(self) -> None:
        while (job := self._queue.get()) is not None:
            with self._lock:
                # A job cancelled while it was queued has been answered already.
                if job.cancelled.is_set():
                    continue
                job.started = True
            self._run(job)

    def _run(self, job: _Job) -> None:
        progress = _JobProgress(job.request_id, self._writer, job.cancelled)
        progress.started()
        try:
            response = _result(job.request_id, job.run(progress))
        except StepCancelled as stopped:
            response = _cancelled(job.request_id, stopped.sections)
        # A job that exits the interpreter, or fails in any other way, is still answered, and
        # the worker goes on to the next.
        except BaseException as error:
            response = _failure(job.request_id, job.method, error)
        with self._lock:
            del self._in_progress[job.request_id]
        self._send(response, job.method)

    def _send(self, response: dict[str, Any], method: str = "a request") -> None:
        """Write a response; the thread that sends it goes on whatever the response holds."""
        line = _response_line(response, method)
        if line is not None:
            self._writer.write(line)


def serve_stdio(server: BelljarServer) -> None:
    """Serve on the standard streams of the process, until ``shutdown`` or the end of input.

    From this call on, file descriptor 1 and ``sys.stdout`` lead to standard
    error, and the frames go to a duplicate of the descriptor the process was
    started with: a ``print``, or a library that writes to descriptor 1 from
    C, cannot put a line of its own among the frames. Neither is put back
    when the server has ended, so that what such a library still holds in a
    buffer and writes as the process exits does not follow the last frame.
    """
    frames = _claim_stdout()
    try:
        server.run(sys.stdin.buffer, frames)
    finally:
        # A reader that is gone cannot be flushed to, and the process is ending either way.
        with contextlib.suppress(OSError):
            frames.close()


def _claim_stdout() -> TextIO:
    """Point descriptor 1 and ``sys.stdout`` at standard error; return the stream they left."""
    sys.stdout.flush()
    frames = os.fdopen(os.dup(1), "w", encoding="utf-8", newline="\n")
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    return frames


def _models_status(config: BelljarConfig) -> dict[str, Any]:
    from belljar.io.model_files import model_files
    from belljar.io.verified_files import file_status

    models_dir = config.models_dir
    return {
        "models_dir": str(models_dir),
        "files": [_file_status_to_dict(file_status(file, models_dir)) for file in model_files()],
    }


def _atlas_status(config: BelljarConfig) -> dict[str, Any]:
    from belljar.atlas.prepare import age_range_status, atlas_status

    return {
        "atlas_name": config.atlas.atlas_name,
        "reference_name": config.atlas.reference_name,
        "age_range": config.atlas.age_range,
        "selected_atlas_name": config.atlas.selected_atlas_name,
        "selected_reference_name": config.atlas.selected_reference_name,
        "age_ranges": [asdict(status) for status in age_range_status(config)],
        "atlas_files_dir": str(config.atlas_files_dir),
        "atlas_cache_dir": str(config.atlas_cache_dir),
        "files": [
            {
                **_file_status_to_dict(volume.file),
                "cache_path": str(volume.cache_path),
                "cache_built": volume.cache_built,
            }
            for volume in atlas_status(config)
        ],
    }


def _gpu() -> dict[str, Any]:
    """Describe the GPU the registration models pick, or say that there is none.

    An installation whose torch cannot be imported, or whose driver fails
    when asked, has no GPU to run on either, so every such failure is
    reported the same way and not as an error: a missing package, a library
    that does not load (an ``OSError``), a driver that raises.
    """
    try:
        from belljar.device import preferred_device

        kind = preferred_device()
        if kind == "cuda":
            import torch

            return {
                "available": True,
                "kind": kind,
                "name": str(torch.cuda.get_device_name(0)),
            }
        if kind == "mps":
            return {"available": True, "kind": kind, "name": _apple_gpu_name()}
    except Exception as error:
        logger.warning("No GPU can be told of (%s: %s)", type(error).__name__, error)
    return {"available": False, "kind": None, "name": None}


_APPLE_GPU = "Apple GPU"
_CHIP_NAME_SECONDS = 2


def _apple_gpu_name() -> str:
    """Return the name of the Apple chip, whose GPU it is; a general name when it is not told."""
    import subprocess

    try:
        told = subprocess.run(
            ["/usr/sbin/sysctl", "-n", "machdep.cpu.brand_string"],
            capture_output=True,
            text=True,
            timeout=_CHIP_NAME_SECONDS,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return _APPLE_GPU
    chip = told.stdout.strip()
    # An Intel Mac names its processor here, which is not the GPU that torch runs on.
    if told.returncode != 0 or not chip.startswith("Apple "):
        return _APPLE_GPU
    return chip


def _free_disk(directory: Path) -> dict[str, Any]:
    """Return the space left on the volume of a directory, which need not exist."""
    import shutil

    described: dict[str, Any] = {"path": str(directory), "free_bytes": None}
    for candidate in (directory, *directory.parents):
        try:
            described["free_bytes"] = shutil.disk_usage(candidate).free
        except FileNotFoundError:
            continue
        except OSError:
            break
        break
    return described


def _absolute(path: Path) -> Path:
    # A relative path would be taken from the folder the server happened to be started in.
    if not path.is_absolute():
        raise ValueError("an absolute path is required")
    return path


_AbsolutePath = Annotated[Path, AfterValidator(_absolute)]


class _ProjectParams(BaseModel):
    """Params shared by the methods that name a project by its folder.

    Alone, they are the params of ``projects.forget``, ``project.check``,
    ``project.own_entries``, ``review.positions.get`` and
    ``review.positions.repredict``.

    Attributes:
        folder: The folder of the project, as an absolute path.
    """

    model_config = ConfigDict(extra="forbid")

    folder: _AbsolutePath


class _ProjectPreviewParams(BaseModel):
    """Params of ``project.preview``.

    Attributes:
        images: A folder of images, or the images themselves, as absolute
            paths.
        detection_images: A folder or the images the cells are detected in,
            as absolute paths. None unless given.
        detection_multichannel: Whether the detection images have several
            channels, as the project setting of that name says. False
            unless given.
    """

    model_config = ConfigDict(extra="forbid")

    images: _AbsolutePath | list[_AbsolutePath]
    detection_images: _AbsolutePath | list[_AbsolutePath] | None = None
    detection_multichannel: bool = False


class _ProjectPreviewEditParams(_ProjectParams):
    """Params of ``project.preview_edit``.

    Attributes:
        detection_images: A folder of other detection images, as an absolute
            path, or null to take the detection images away. Left out, they
            stay as they are.
        settings: A partial update of the settings of the project, as
            ``project.set_settings`` takes it. Empty unless given.
    """

    detection_images: _AbsolutePath | None = None
    settings: dict[str, Any] = Field(default_factory=dict)


class _ProjectSetDetectionImagesParams(_ProjectParams):
    """Params of ``project.set_detection_images``.

    Attributes:
        detection_images: A folder of detection images, as an absolute path,
            or null to take the detection images away. Required.
    """

    detection_images: _AbsolutePath | None


class _ProjectCreateParams(_ProjectParams):
    """Params of ``project.create``.

    Attributes:
        images: A folder, whose supported images are taken, or the images
            themselves, as absolute paths.
        detection_images: A folder or the images the cells are detected in,
            one for each of ``images``, as absolute paths. None unless
            given: the cells are then detected in ``images`` themselves.
        name: Name of the project, 1 to 100 characters once the spaces
            around it are left out. It is shown and names no file. The name
            of the folder unless given.
        settings: Settings of the project, as
            `belljar.io.project.ProjectSettings` describes them. The
            defaults unless given.
    """

    images: _AbsolutePath | list[_AbsolutePath]
    detection_images: _AbsolutePath | list[_AbsolutePath] | None = None
    name: str | None = None
    settings: ProjectSettings = Field(default_factory=ProjectSettings)


class _LegacySourcesParams(BaseModel):
    """Params of the ``sources`` object of ``project.import_legacy``.

    Each is a folder of the desktop app, as an absolute path.
    `belljar.pipeline.legacy_import` says which files of each folder are
    brought in.

    Attributes:
        images: The folder of the images. Required.
        detection_images: The folder of the images the cells were detected
            in. None unless given.
        max: The folder of the max projections. None unless given.
        sharpened: The folder of the sharpened images. None unless given.
        alignment: The folder of the alignment outputs. None unless given.
        detections: The folder of the detections. None unless given.
        counts: The folder of the count table. None unless given.
    """

    model_config = ConfigDict(extra="forbid")

    images: _AbsolutePath
    detection_images: _AbsolutePath | None = None
    max: _AbsolutePath | None = None
    sharpened: _AbsolutePath | None = None
    alignment: _AbsolutePath | None = None
    detections: _AbsolutePath | None = None
    counts: _AbsolutePath | None = None


class _ProjectImportLegacyParams(_ProjectParams):
    """Params of ``project.import_legacy``.

    Attributes:
        sources: The folders of the desktop app, as ``{"images": str,
            "detection_images": str, "max": str, "sharpened": str,
            "alignment": str, "detections": str, "counts": str}``, of which
            only ``images`` is required.
        name: Name of the project, as ``project.create`` takes it. The
            name of the folder unless given.
        settings: Settings of the project, as
            `belljar.io.project.ProjectSettings` describes them. The
            defaults unless given.
    """

    sources: _LegacySourcesParams
    name: str | None = None
    settings: ProjectSettings = Field(default_factory=ProjectSettings)


class _ProjectStatusParams(_ProjectParams):
    """Params of ``project.status``.

    Attributes:
        sections: Whether the status of every step is also given section by
            section. False unless given.
    """

    sections: bool = False


class _ProjectOpenParams(_ProjectParams):
    """Params of ``project.open``.

    Attributes:
        sections: Whether the sections are part of the answer. True unless
            given.
    """

    sections: bool = True


class _ProjectSetOrderParams(_ProjectParams):
    """Params of ``project.set_order``.

    Attributes:
        order: The sections in their new order: every stem of the project
            once. Required.
    """

    order: list[str]


class _ProjectRenameParams(_ProjectParams):
    """Params of ``project.rename``.

    Attributes:
        name: The new name, 1 to 100 characters once the spaces around it
            are left out. Required.
    """

    name: str


class _ProjectSetSettingsParams(_ProjectParams):
    """Params of ``project.set_settings``.

    Attributes:
        settings: The settings to change, nested as the settings of a
            project are; nested objects merge field by field. Required.
    """

    settings: dict[str, Any]


class _SettingsSetParams(BaseModel):
    """Params of ``settings.set``.

    Attributes:
        values: The settings to change, nested as the settings are.
            Required.
    """

    model_config = ConfigDict(extra="forbid")

    values: dict[str, Any]


class _SettingsResetParams(BaseModel):
    """Params of ``settings.reset``.

    Attributes:
        keys: The settings to reset, each named by its fields joined by
            dots, or a name above several settings for all of them. Every
            value is reset unless given.
    """

    model_config = ConfigDict(extra="forbid")

    keys: list[str] | None = None


class _LogGetParams(BaseModel):
    """Params of ``log.get`` and ``log.follow``.

    Attributes:
        after: The ``cursor`` of the answer before, so that only the lines
            logged since then are given; a whole number of 0 or more. 0
            unless given, for every line still kept.
    """

    model_config = ConfigDict(extra="forbid")

    after: int = Field(default=0, ge=0)


class _BuildTilesParams(_ProjectParams):
    """Params of ``view.build_tiles`` and ``view.tiles_status``.

    Attributes:
        sections: The stems of the sections asked for. Every section of the
            project unless given.
    """

    sections: list[str] | None = None


class _PositionsSetParams(_ProjectParams):
    """Params of ``review.positions.set``.

    Attributes:
        sections: The reviewed positions, each ``{"section": str, "ap":
            number, "angle_x": number, "angle_y": number, "angles_linked":
            bool, "region": "A" | "C" | "NC"}`` with every key required, as
            ``review.positions.get`` gives them. Required.
    """

    sections: list[SectionPosition]


class _ReviewParams(BaseModel):
    """Params shared by the methods that name a project by ``project``.

    Alone, they are the params of ``view.regions`` and
    ``review.alignment.get``.

    Attributes:
        project: The folder of the project, as an absolute path.
    """

    model_config = ConfigDict(extra="forbid")

    project: _AbsolutePath


class _ReviewSetParams(_ReviewParams):
    """Params of ``review.alignment.set``.

    Attributes:
        sections: The verdict of each section to change, by its stem:
            ``"accepted"``, ``"flagged"``, or null to take a verdict away.
            Required.
    """

    sections: dict[str, Verdict | None]


class _LabelParams(_ReviewParams):
    """Params shared by the methods that work on one section of a project.

    Alone, they are the params of ``review.labels.get``,
    ``review.detections.get`` and ``review.mask.get``.

    Attributes:
        section: The stem of the section.
    """

    section: str


class _LabelEditsSetParams(_LabelParams):
    """Params of ``review.labels.set``.

    Attributes:
        edits: The whole list that takes the place of the one kept, each
            edit as ``review.labels.get`` gives it and applied in the order
            listed. Required.
    """

    edits: list[LabelEdit]


class _MaskSetParams(_LabelParams):
    """Params of ``review.mask.set``.

    Attributes:
        strokes: The whole list that takes the place of the one kept, each
            stroke as ``review.mask.get`` gives it, and no more of them than
            its ``strokes_limit``. An empty list takes the mask away.
            Required.
    """

    strokes: list[Stroke] = Field(max_length=STROKES_LIMIT)


class _LabelOutlinesParams(_LabelParams):
    """Params of ``view.label_outlines``.

    Attributes:
        max_size: The most pixels the longer side of the image has, from 16
            to 8192. 1024 unless given.
    """

    max_size: int = Field(default=1024, ge=16, le=8192)


class _LabelAtParams(_LabelParams):
    """Params of ``view.label_at``.

    Attributes:
        x: Column of the pixel in the label map, from the left.
        y: Row of the pixel in the label map, from the top.
    """

    x: int
    y: int


class _AtlasSliceParams(BaseModel):
    """Params shared by the methods that cut a plane through the atlas.

    Attributes:
        ap: Position along the anterior-posterior axis, in planes.
        angle_x: Tilt about the medial-lateral axis, in degrees.
        angle_y: Tilt about the dorsal-ventral axis, in degrees.
        hemisphere: ``"W"`` for the whole slice, ``"L"`` for the half on its
            left as it is shown, ``"R"`` for the half on its right; the
            caller passes the hemisphere of the alignment it shows. ``"W"``
            unless given.
        region: ``"A"`` for all of the slice; with ``"C"`` everything
            outside the cerebrum is erased from both images, with ``"NC"``
            the cerebrum is. ``"A"`` unless given.
        tilt_model: The model the position and the angles are stated in,
            ``"rotation"`` or ``"linear"``. ``"rotation"`` unless given.
        max_size: The most pixels the longer side of the images has, from 16
            to 8192. 1024 unless given.
    """

    model_config = ConfigDict(extra="forbid")

    ap: float
    angle_x: float
    angle_y: float
    hemisphere: Literal["W", "L", "R"] = "W"
    region: Literal["A", "C", "NC"] = "A"
    tilt_model: TiltModel = "rotation"
    max_size: int = Field(default=1024, ge=16, le=8192)


class _AtlasSliceShownParams(_AtlasSliceParams):
    """Params of ``view.atlas_slice``.

    Attributes:
        mask: The strokes of a painted mask, as ``review.mask.get`` gives
            them, saved or not, and no more of them than its
            ``strokes_limit``. None unless given.
    """

    mask: list[Stroke] | None = Field(default=None, max_length=STROKES_LIMIT)


class _RegionAtParams(_AtlasSliceParams):
    """Params of ``view.region_at``.

    Attributes:
        x: Column of the pixel in the images of the slice, from the left.
        y: Row of the pixel in the images of the slice, from the top.
    """

    x: int
    y: int


_ProjectRequest = TypeVar("_ProjectRequest", bound=BaseModel)


def _project_request(model: type[_ProjectRequest], method: str, params: Any) -> _ProjectRequest:
    try:
        return model.model_validate(_require_object(params))
    except ValidationError as e:
        raise _invalid_params(method, e) from e


@contextlib.contextmanager
def _project_errors() -> Iterator[None]:
    """Report what a project refuses as params that do not fit the method."""
    try:
        yield
    except ProjectError as error:
        raise InvalidParams(str(error)) from error


def _project_to_dict(project: Project) -> dict[str, Any]:
    return {"folder": str(project.folder), **project.state.model_dump(mode="json")}


def _remember(home_dir: Path, project: dict[str, Any]) -> None:
    """Put a project that was opened or made on the recent projects.

    The project is there and its request is answered whether or not the list
    can be written: a home that is read-only loses the list, not the work.
    """
    try:
        recent_projects.record(home_dir, Path(project["folder"]), project["name"])
    except OSError as error:
        logger.warning(
            "The recent projects cannot be written (%s: %s)", type(error).__name__, error
        )


def _project_create(params: Any) -> JobRun:
    """Return the job that makes a project, as `BelljarServer._project_create` describes."""
    request = _project_request(_ProjectCreateParams, "project.create", params)

    def run(progress: Progress) -> dict[str, Any]:
        with _project_errors():
            project = Project.create(
                request.folder,
                request.images,
                detection_images=request.detection_images,
                name=request.name,
                settings=request.settings,
                progress=progress,
            )
        return _project_to_dict(project)

    return run


def _project_preview(params: Any) -> dict[str, Any]:
    """Tell the sections ``project.create`` would make of some images (``project.preview``).

    Nothing is made.

    Returns:
        ``{"sections": [...]}``, in the order of ``project.create`` and
        paired as it pairs them, each as ``project.open`` gives one. Each
        section, and its ``detection`` image when it has one, also carries
        ``size``: ``{"level": "ok" | "large", "reason": str | null}``, where
        the reason of a large image says what to expect of it on this
        machine (`belljar.io.image_size`); it is a warning, and no image is
        refused for its size. Each also carries ``format``: ``{"ok": bool,
        "reason": str | null}``, whether the steps read an image of its kind
        (`belljar.io.project.image_format`).

    Raises:
        InvalidParams: If the images are such as ``project.create`` refuses.
    """
    request = _project_request(_ProjectPreviewParams, "project.preview", params)
    with _project_errors():
        sections = Project.preview(
            request.images,
            request.detection_images,
            multichannel=request.detection_multichannel,
        )
    return {
        "sections": _judged(
            sections,
            alignment=True,
            detection=True,
            multichannel=request.detection_multichannel,
        )
    }


def _judged(
    sections: Iterable[Section], *, alignment: bool, detection: bool, multichannel: bool
) -> list[dict[str, Any]]:
    """Return the sections as a preview gives them: each image with its size and format verdict.

    An image that is not judged, since the project holds it already, is
    given as one that is read.
    """
    read: ImageFormat = {"ok": True, "reason": None}
    rows = []
    for section in sections:
        row = section.model_dump(mode="json")
        row["size"] = _size_of(row, "alignment")
        row["format"] = image_format(section, "alignment") if alignment else read
        if section.detection is not None:
            row["detection"]["size"] = _size_of(row["detection"], "detection")
            row["detection"]["format"] = (
                image_format(section.detection, "detection", multichannel)
                if detection
                else read
            )
        rows.append(row)
    return rows


def _size_of(image: dict[str, Any], role: Role) -> ImageSize:
    return check_image_size(
        image["width"],
        image["height"],
        image["channels"],
        image["planes"],
        image["bit_depth"],
        role,
    )


def _view_build_tiles(params: Any) -> JobRun:
    """Build the display tiles of sections of a project (``view.build_tiles``).

    `belljar.viewer.tiles` describes the files. Each section is built from
    its max projection, else its source, whichever is there, with a progress
    notification before each. A section whose tiles were made of that image
    as it stands is passed over. The folder of a section appears whole or
    not at all: a cancelled job leaves the tiles of the sections it
    finished, and of the one under way those it had before.

    Returns:
        ``{"built": [stem], "current": [stem], "failed": [{"section": stem,
        "error": str}]}``.

    Raises:
        InvalidParams: If the project cannot be read or has not a section
            asked for.
        StepCancelled: If the job is cancelled.
    """
    request = _project_request(_BuildTilesParams, "view.build_tiles", params)

    def run(progress: Progress) -> dict[str, Any]:
        from belljar.viewer.tiles import build_tiles

        with _project_errors():
            return build_tiles(Project.open(request.folder), request.sections, progress)

    return run


def _view_tiles_status(params: Any) -> dict[str, Any]:
    """Tell how the display tiles of sections of a project stand (``view.tiles_status``).

    Per section one small file is read and, where there are tiles, a handful
    of files are looked up; no image is opened.

    Returns:
        ``{"sections": [{"section": stem, "tiles": "none" | "current" |
        "stale" | "unreadable", "detection_tiles": ...}]}``, in the order
        asked for; ``detection_tiles`` is the same of the detection image,
        and null for a section without one. ``"current"`` tiles are those
        ``view.build_tiles`` would pass over: made of the best image the
        section has, as its file stands, wherever that file is. ``"stale"``
        ones were made of another image, or of that image before it changed,
        or have lost a tile the window starts from, or belong to a section
        with no image left; ``"unreadable"`` ones have a ``meta.json`` that
        does not say what they were made of.

    Raises:
        InvalidParams: If the project cannot be read or has not a section
            asked for.
    """
    request = _project_request(_BuildTilesParams, "view.tiles_status", params)
    from belljar.viewer.tile_status import tiles_status

    with _project_errors():
        status = tiles_status(Project.open(request.folder), request.sections)
    return {
        "sections": [
            {"section": stem, "tiles": tiles, "detection_tiles": of_cells}
            for stem, (tiles, of_cells) in status.items()
        ]
    }


def _project_open(params: Any, config: BelljarConfig) -> dict[str, Any]:
    """Return a project as ``project.open`` answers it; `BelljarServer._project_open` has more."""
    request = _project_request(_ProjectOpenParams, "project.open", params)
    with _project_errors():
        project = Project.open(request.folder)
        opened = {**_project_to_dict(project), "step_settings": step_settings(project, config)}
    if not request.sections:
        del opened["sections"]
    return opened


def _project_status(params: Any, config: BelljarConfig) -> dict[str, Any]:
    """Report how far the steps and the reviews of a project are (``project.status``).

    All of it tells what ``project.json`` and the reviews say, without
    looking for the outputs.

    Returns:
        ``{"folder": str, "name": str, "section_count": int, "steps": {...},
        "due": {...}, "reviews": {...}}``. ``steps`` counts, for each step,
        the sections it is pending, done and failed for; a max projection is
        pending only for a section that has a stack. ``due`` names, for each
        step that has any, the sections it is counted done for and a run of
        it would do again, as `belljar.pipeline.project_run.due` tells them.
        ``reviews`` is ``{"positions": {"accepted": [str], "total": int,
        "regions": {<stem>: "C" | "NC"}}, "alignment": {"sections": {<stem>:
        "accepted" | "flagged"}, "total": int}}``: the sections whose
        position was accepted, the sections whose position is of the
        cerebrum alone or of all but the cerebrum, and what was said of each
        aligned section, the totals being the sections that have a position
        and those that are aligned. With ``sections`` true, ``sections``
        gives the status and summary of every step section by section.

    Raises:
        InvalidParams: If the folder holds no project the server can read.
    """
    request = _project_request(_ProjectStatusParams, "project.status", params)
    with _project_errors():
        project = Project.open(request.folder)
        status: dict[str, Any] = {
            "folder": str(project.folder),
            "name": project.state.name,
            "section_count": len(project.state.sections),
            "steps": project.step_counts(),
            "due": due(project, config),
        }
    verdicts = read_alignment_review(project)
    counts = project.step_counts()
    said = {
        section.stem: verdicts[section.stem]
        for section in project.state.sections
        if section.stem in verdicts
        and (state := section.steps.get("align")) is not None
        and state.status == "done"
    }
    status["reviews"] = {
        "positions": {
            "accepted": accepted_positions(project),
            "total": counts["estimate"]["done"],
            "regions": partial_regions(project),
        },
        "alignment": {"sections": said, "total": counts["align"]["done"]},
    }
    if request.sections:
        pending = {"status": "pending", "summary": {}}
        status["sections"] = [
            {
                "stem": section.stem,
                "steps": {
                    step: state.model_dump(mode="json")
                    if (state := section.steps.get(step)) is not None
                    else pending
                    for step in STEPS
                },
            }
            for section in project.state.sections
        ]
    return status


def _alignment_review(project: Project, verdicts: dict[str, Verdict]) -> dict[str, Any]:
    regions = partial_regions(project)
    return {
        "sections": [
            {
                "section": section.stem,
                "aligned": project.is_done("align", section.stem),
                "review": verdicts.get(section.stem),
                "region": regions.get(section.stem, "A"),
            }
            for section in project.state.sections
        ]
    }


def _review_alignment_get(params: Any) -> dict[str, Any]:
    """Report the alignment review of every section (``review.alignment.get``).

    Each section is told of: whether it is aligned and what the review said
    of it.

    Returns:
        ``{"sections": [{"section": str, "aligned": bool, "review":
        "accepted" | "flagged" | null, "region": "A" | "C" | "NC"}]}``, in
        the order of the project; ``region`` is that of the position of the
        section.

    Raises:
        InvalidParams: If the folder holds no project the server can read.
    """
    request = _project_request(_ReviewParams, "review.alignment.get", params)
    with _project_errors():
        project = Project.open(request.project)
        return _alignment_review(project, read_alignment_review(project))


def _review_alignment_set(params: Any) -> dict[str, Any]:
    """Change the verdict of the review on some sections (``review.alignment.set``).

    Returns:
        The review as ``review.alignment.get`` gives it afterwards.

    Raises:
        InvalidParams: If the project cannot be read or the change does not
            fit it.
    """
    request = _project_request(_ReviewSetParams, "review.alignment.set", params)
    with _project_errors(), project_lock(request.project):
        project = Project.open(request.project)
        return _alignment_review(project, set_alignment_review(project, request.sections))


def _review_detections_get(params: Any) -> dict[str, Any]:
    """Report the cells detected in a section, to draw over its image (``review.detections.get``).

    Returns:
        ``{"section": str, "count": int, "channels": [{"channel": int,
        "width": int, "height": int, "count": int, "boxes": [[x1, y1, x2,
        y2], ...], "scores": [float], "confidence": float, "model": str,
        "picture": str | null}]}``, with one entry for every channel cells
        were detected in, in order, also for a channel without a cell. A box
        is the left, top, right and bottom edge of a cell in pixels of the
        image the cells were detected in, which has the ``width`` and
        ``height`` given and the grid of the detection image of the section;
        ``scores`` holds how sure the model was of each cell, in the order
        of the boxes. ``confidence`` is the confidence the run kept cells
        above, ``model`` the weight file of its model, and ``picture`` the
        path of the picture the detect step wrote of the channel with its
        boxes, null when it is not there. ``count`` is the number of cells,
        of the channel and of the section. Every cell is given, however many
        there are.

    Raises:
        InvalidParams: If the project cannot be read, or the section has no
            detections.
    """
    from belljar.io.detection_files import detection_pictures, read_detections

    request = _project_request(_LabelParams, "review.detections.get", params)
    with _project_errors():
        project = Project.open(request.project)
        if not project.is_done("detect", request.section):
            raise InvalidParams(f"the section {request.section} has no detections")
    try:
        results = read_detections(project.output_path("detect", request.section))
    except (OSError, ValueError) as error:
        raise InvalidParams(
            f"the detections of the section {request.section} cannot be read: {error}"
        ) from error
    pictures = detection_pictures(project.folder / "detections", request.section, len(results))
    return {
        "section": request.section,
        "count": sum(result.count for result in results),
        "channels": [
            {
                "channel": result.channel_index,
                "width": result.image_width,
                "height": result.image_height,
                "count": result.count,
                "boxes": result.boxes,
                "scores": result.scores,
                "confidence": result.confidence_threshold,
                "model": result.model_name,
                "picture": str(picture) if picture.is_file() else None,
            }
            for result, picture in zip(results, pictures, strict=True)
        ],
    }


def _project_set_order(params: Any) -> dict[str, Any]:
    """Put the sections of a project in another order (``project.set_order``).

    Returns:
        ``{"order": [str]}`` as it stands afterwards.

    Raises:
        InvalidParams: If the project cannot be read or the order does not
            fit it.
    """
    request = _project_request(_ProjectSetOrderParams, "project.set_order", params)
    with _project_errors(), project_lock(request.folder):
        project = Project.open(request.folder)
        project.set_order(request.order)
    return {"order": [section.stem for section in project.state.sections]}


def _positions_get(params: Any) -> dict[str, Any]:
    """Tell where the sections of a project lie in the atlas (``review.positions.get``).

    The positions are those of the estimates the align step reads.

    Returns:
        ``{"sections": [{"section": str, "ap": number, "angle_x": number,
        "angle_y": number, "angles_linked": bool, "region": "A" | "C" |
        "NC", "hemisphere": "W" | "L" | "R", "tilt_model": "rotation" |
        "linear", "source": "estimated" | "edited", "accepted": bool,
        "masked": bool}], "ap_range": [number, number], "angle_range":
        [number, number], "reviewed": bool}``. ``ap`` is a plane and the
        angles are degrees, as ``view.atlas_slice`` takes them; ``region``
        is what of the slice the section shows: all of it, the cerebrum
        alone, or all but the cerebrum; ``masked`` is whether a painted mask
        is saved for the section, as ``review.mask.get`` gives it;
        ``ap_range`` is the first and last plane that hold the brain.

    Raises:
        InvalidParams: If the project cannot be read or has no estimates.
    """
    request = _project_request(_ProjectParams, "review.positions.get", params)
    with _project_errors():
        return get_positions(Project.open(request.folder))


def _positions_set(params: Any) -> dict[str, Any]:
    """Write reviewed positions into the estimates of a project (``review.positions.set``).

    The positions named are written whole or not at all, marked accepted,
    and one line is added to the history.

    Returns:
        The positions as ``review.positions.get`` gives them.

    Raises:
        InvalidParams: If a section has no estimate or is named twice, or a
            value is out of its range.
    """
    request = _project_request(_PositionsSetParams, "review.positions.set", params)
    with _project_errors(), project_lock(request.folder):
        return set_positions(Project.open(request.folder), request.sections)


def _positions_repredict(params: Any) -> dict[str, Any]:
    """Predict unaccepted positions from the accepted ones (``review.positions.repredict``).

    The accepted sections, taken in the order of the project, give a smooth
    trend of position along the series, and every section that is not
    accepted is moved onto it. Accepted sections never move, the angles and
    the region of a moved section stay as they were, and a moved section is
    not marked accepted. With the ``section_spacing_um`` setting of the
    project set, no section is moved nearer the front of the atlas than a
    tenth of it, in planes. Nothing moves while fewer than two sections are
    accepted. A section that moved is aligned again by the next run of the
    align step.

    Returns:
        The positions as ``review.positions.get`` gives them, and
        ``"repredicted": [str]``, the sections that moved.

    Raises:
        InvalidParams: If the project cannot be read or has no estimates.
    """
    request = _project_request(_ProjectParams, "review.positions.repredict", params)
    with _project_errors(), project_lock(request.folder):
        return repredict_positions(Project.open(request.folder))


def _review_mask_get(params: Any) -> dict[str, Any]:
    """Report the mask a person painted on the atlas slice of a section (``review.mask.get``).

    What the strokes cover is erased from the atlas slice and from its
    regions before the section is aligned, in place of the damage the align
    step looks for by itself, so that no label of the section comes from
    there. Gaps and holes up to 200 micrometres wide between painted places
    are erased with them.

    Returns:
        ``{"section": str, "strokes": [{"radius_um": number, "points": [[x,
        y], ...]}], "strokes_limit": int, "points_limit": int}``. A stroke
        is the path of a round brush of that radius, which covers the
        straight line from each point to the next. The radius and the points
        are in micrometres, the points counted from the top left corner of
        the slice ``view.atlas_slice`` gives for the position of the
        section: the centre of the pixel ``(x, y)`` of that image lies at
        ``((x + 0.5) * pixel_um, (y + 0.5) * pixel_um)``, whatever size the
        image has. A section that has no mask has no strokes; the limits are
        the most strokes a mask may have, and the most points a stroke.

    Raises:
        InvalidParams: If the project cannot be read or has not the section.
    """
    request = _project_request(_LabelParams, "review.mask.get", params)
    with _project_errors():
        return _painted_mask(Project.open(request.project), request.section)


def _review_mask_set(params: Any) -> dict[str, Any]:
    """Replace the mask painted on the atlas slice of a section (``review.mask.set``).

    One line is added to the history, and the section is aligned again by
    the next run of the align step.

    Returns:
        The mask as ``review.mask.get`` gives it.

    Raises:
        InvalidParams: As ``review.mask.get``, and if there are too many
            strokes or points, a radius is not above zero, or a number is
            not finite.
    """
    request = _project_request(_MaskSetParams, "review.mask.set", params)
    with _project_errors(), project_lock(request.project):
        project = Project.open(request.project)
        set_painted_mask(project, request.section, request.strokes)
        return _painted_mask(project, request.section)


def _painted_mask(project: Project, stem: str) -> dict[str, Any]:
    project.sections_named([stem])
    return {
        "section": stem,
        "strokes": [stroke.model_dump() for stroke in read_painted_mask(project, stem)],
        "strokes_limit": STROKES_LIMIT,
        "points_limit": POINTS_LIMIT,
    }


def _project_set_settings(params: Any) -> dict[str, Any]:
    """Merge a partial update into the settings of a project (``project.set_settings``).

    Nested objects merge field by field, as ``config.set`` merges the
    settings of the server. The settings are those of
    `belljar.io.project.ProjectSettings`. ``section_spacing_um`` is the
    distance between one section and the next in micrometres, a whole number
    from 10 to 200 or null, and null unless set;
    ``review.positions.repredict`` reads it. The settings of the steps are
    nested under the name of each:

    - ``sharpen``: ``{"equalize": bool, "radius": float, "amount": float}``,
      as `belljar.pipeline.params.SharpenOptions` describes them: on, 3 and
      2 unless set.
    - ``detect``: ``{"model": "cell_bodies" | "nuclei" | null, "model_path":
      str | null, "confidence": float | null, "tile_size": int | null,
      "min_area": float | null, "max_eccentricity": float | null}``, as
      `belljar.pipeline.params.DetectSettings` describes them. Null leaves
      an option to the application settings: the model for cell bodies, 0.5,
      640, 200 and 0.95 unless those were changed. A ``model_path`` is used
      in place of ``model`` until it is set to null.
    - ``count``: ``{"include_layers": bool, "colocalization_method":
      "centroid_distance" | "centroid_in_box" | "iou",
      "colocalization_threshold": float | null}``, as
      `belljar.pipeline.params.CountOptions` describes them: layers on,
      centres within 10 micrometres unless set. A threshold belongs to its
      rule, so a change of the rule states the new threshold or null with
      it.

    A step whose setting changed has its sections to do again, and so have
    the steps that read what it writes; ``project.preview_edit`` tells
    which before anything is written.

    Returns:
        The settings of the project.

    Raises:
        InvalidParams: If the project cannot be read or a value is one its
            setting does not take.
    """
    request = _project_request(_ProjectSetSettingsParams, "project.set_settings", params)
    # Held from the reading of the settings to their writing, so that two partial updates
    # are both kept.
    with _project_errors(), project_lock(request.folder):
        project = Project.open(request.folder)
        project.set_settings(_edited_settings("project.set_settings", project, request.settings))
    return project.state.settings.model_dump(mode="json")


def _edited_settings(method: str, project: Project, changes: dict[str, Any]) -> ProjectSettings:
    merged = _deep_merge(project.state.settings.model_dump(mode="json"), changes)
    try:
        return ProjectSettings.model_validate(merged)
    except ValidationError as e:
        raise _invalid_params(method, e) from e


def _project_preview_edit(params: Any, config: BelljarConfig) -> dict[str, Any]:
    """Tell what a project would be after an edit (``project.preview_edit``).

    The edit is of the detection images, of the settings, or of both.
    Nothing is written.

    Returns:
        ``{"sections": [...], "redo": [str]}``: the sections as
        ``project.preview`` gives them, and the steps that are done for a
        section and would have it to do again.

    Raises:
        InvalidParams: If the project cannot be read or the edit does not
            fit it.
    """
    request = _project_request(_ProjectPreviewEditParams, "project.preview_edit", params)
    with _project_errors():
        project = Project.open(request.folder)
        sections, was = project.state.sections, project.state.settings
        settings = _edited_settings("project.preview_edit", project, request.settings)
        multichannel = settings.detection_multichannel
        if "detection_images" in request.model_fields_set:
            sections = project.with_detection_images(request.detection_images, multichannel)
        elif multichannel != was.detection_multichannel:
            sections = project.with_multichannel(multichannel)
        edited = Project(
            project.folder,
            project.state.model_copy(update={"settings": settings, "sections": sections}),
        )
        return {
            "sections": _judged(
                sections,
                alignment=False,
                detection=request.detection_images is not None
                or settings.detection_multichannel != was.detection_multichannel,
                multichannel=settings.detection_multichannel,
            ),
            "redo": redo_after(project, edited, config),
        }


def _project_set_detection_images(params: Any) -> dict[str, Any]:
    """Give the sections of a project other detection images (``project.set_detection_images``).

    The images of the folder are paired with the sections as
    ``project.create`` pairs them, or with null the detection images are
    taken away, in one write of ``project.json``.

    Returns:
        The project as ``project.open`` gives it.

    Raises:
        InvalidParams: If the project cannot be read, or an image is of a
            kind the steps do not read, with a sentence that names the first
            such file and the reason.
    """
    request = _project_request(
        _ProjectSetDetectionImagesParams, "project.set_detection_images", params
    )
    with _project_errors():
        project = Project.open(request.folder)
        project.set_detection_images(request.detection_images)
    return _project_to_dict(project)


def _project_check(params: Any) -> dict[str, Any]:
    """Compare the ``project.json`` of a project with the files on disk (``project.check``).

    Each folder is listed once and nothing is changed.

    Returns:
        ``{"consistent": bool, "mismatches": [{"kind": "source_missing" |
        "output_missing" | "output_unrecorded", "section": str | null,
        "step": str | null, "path": str}]}``. ``section`` is null for an
        output that all the sections of a step share, which is reported
        once.

    Raises:
        InvalidParams: If the folder holds no project the server can read.
    """
    request = _project_request(_ProjectParams, "project.check", params)
    with _project_errors():
        mismatches = Project.open(request.folder).check()
    return {
        "consistent": not mismatches,
        "mismatches": [
            {
                "kind": found.kind,
                "section": found.section,
                "step": found.step,
                "path": str(found.path),
            }
            for found in mismatches
        ],
    }


def _project_own_entries(params: Any) -> dict[str, Any]:
    """List what of a project's folder is the project's own (``project.own_entries``).

    These are what deleting the project removes: the project file, its
    history and the folders of its results, among them positions,
    alignments, counts, pictures and what the window shows of each section.
    A folder of results counts only while every file in it is one Belljar
    writes there. The images the project was made of are never among them,
    wherever they are. Nothing is changed.

    Returns:
        ``{"folder": str, "entries": [str], "kept": [str]}``, each an
        absolute path. ``entries`` is the folder itself when it holds
        nothing else; otherwise the entries in it that are the project's,
        ``project.json`` last. ``kept`` names the folders that would be
        among them by their name and are left out because they hold other
        files.

    Raises:
        InvalidParams: If the folder holds no project the server can read.
    """
    request = _project_request(_ProjectParams, "project.own_entries", params)
    with _project_errors():
        project = Project.open(request.folder)
        own = project.own_entries()
    return {
        "folder": str(project.folder),
        "entries": [str(entry) for entry in own.entries],
        "kept": [str(entry) for entry in own.kept],
    }


def _validation_messages(error: ValidationError) -> list[str]:
    """Return one ``field: problem`` line per pydantic error."""
    lines: list[str] = []
    for item in error.errors():
        location = ".".join(str(part) for part in item["loc"]) or "params"
        lines.append(f"{location}: {item['msg']}")
    return lines


def _step_result_to_dict(result: StepResult) -> dict[str, Any]:
    """Describe a StepResult as strict JSON holds it.

    The metrics of a step carry NumPy numbers, and numbers that are not
    finite, which become built-in numbers and null.
    """
    from belljar.io.strict_json import strict

    told: dict[str, Any] = {
        "success": result.success,
        "output_path": result.output_path,
        "metrics": strict(result.metrics),
        "errors": result.errors,
        "warnings": result.warnings,
    }
    if result.reason is not None:
        told["reason"] = result.reason
    if result.sections is not None:
        told["sections"] = result.sections
    return told


def _file_status_to_dict(status: FileStatus) -> dict[str, Any]:
    """Describe a file and how it stands; ``credit`` is there for a file that has one."""
    file = status.file
    described = {
        "name": file.name,
        "title": file.title,
        "file_name": file.file_name,
        "path": str(status.path),
        "state": status.state,
        "size": file.size,
        "size_on_disk": status.size_on_disk,
        "sha256": file.sha256,
        "url": file.url,
        "licence": file.licence,
    }
    if file.credit is not None:
        described["credit"] = file.credit
    return described


def _deep_merge(base: dict[str, Any], updates: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for key, value in updates.items():
        current = merged.get(key)
        if isinstance(current, dict) and isinstance(value, dict):
            merged[key] = _deep_merge(current, value)
        else:
            merged[key] = value
    return merged


def _invalid_params(method: str, error: ValidationError) -> InvalidParams:
    messages = _validation_messages(error)
    return InvalidParams(
        f"Invalid params for {method}: " + "; ".join(messages), data="\n".join(messages)
    )


def _not_a_setting(method: str, problems: list[str]) -> InvalidParams:
    return InvalidParams(
        f"Invalid params for {method}: " + "; ".join(problems), data="\n".join(problems)
    )


def _require_object(params: Any) -> dict[str, Any]:
    if not isinstance(params, dict):
        raise InvalidParams("params must be a JSON object")
    return params


def _request_problem(request: dict[str, Any]) -> str | None:
    """Say what keeps an object from being a request; None for a request."""
    if request.get("jsonrpc") != "2.0":
        return 'jsonrpc must be "2.0"'
    if not isinstance(request.get("method"), str):
        return "method must be a string"
    if not isinstance(request.get("params", {}), (dict, list)):
        return "params must be an object or array"
    return None


def _is_id(value: Any) -> bool:
    """Check whether a value can be the id of a request.

    A string can, and an integer that JavaScript holds exactly. No float
    can, even one that is whole: a response has to carry the id back as it
    came, which a number that is not finite cannot be, and ``1`` and ``1.0``
    would name the same job. A boolean is not an integer here.
    """
    if isinstance(value, str):
        return True
    return type(value) is int and abs(value) <= MAX_INTEGER_ID


def _not_json(constant: str) -> NoReturn:
    raise ValueError(f"{constant} is not JSON")


def _encode(frame: dict[str, Any]) -> str:
    """Encode one frame as its line.

    Raises:
        TypeError: If the frame holds a value JSON has no form for.
        ValueError: If it holds a number that is not finite.
    """
    return json.dumps(frame, allow_nan=False) + "\n"


def _response_line(response: dict[str, Any], method: str) -> str | None:
    """Encode a response, or an internal error in its place when it cannot be encoded.

    The error is made of the id, which was checked when the request was read,
    and of text, so it can be encoded whatever the response held. Were it not,
    that is logged and there is no line: nothing here raises.
    """
    try:
        return _encode(response)
    except Exception as error:
        logger.error("The response to %s cannot be encoded", method, exc_info=error)
        try:
            return _encode(
                _error(
                    response.get("id"),
                    INTERNAL_ERROR,
                    f"The response to {method} cannot be sent as JSON: {error}",
                    data={
                        "type": type(error).__name__,
                        "traceback": "".join(traceback.format_exception(error)),
                    },
                )
            )
        except Exception:
            logger.exception("No response to %s is sent", method)
            return None


def _result(request_id: RequestId | None, result: Any) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "result": result, "id": request_id}


def _error(
    request_id: RequestId | None, code: int, message: str, data: Any = None
) -> dict[str, Any]:
    error: dict[str, Any] = {"code": code, "message": message}
    if data is not None:
        error["data"] = data
    return {"jsonrpc": "2.0", "error": error, "id": request_id}


def _cancelled(
    request_id: RequestId, sections: list[dict[str, Any]] | None = None
) -> dict[str, Any]:
    data = None if sections is None else {"sections": sections}
    return _error(request_id, REQUEST_CANCELLED, "Request cancelled", data=data)


def _failure(request_id: RequestId | None, method: str, error: BaseException) -> dict[str, Any]:
    """Return the error response for what a handler raised, logging it unless the params did.

    Params that do not fit are answered with -32602, anything else with
    -32603 and the ``type`` and ``traceback`` of the exception as ``data``.
    When what was raised says that an atlas or a weight file is not ready,
    ``message`` and ``data`` are as the module docstring describes them
    under -32603.
    """
    if isinstance(error, InvalidParams):
        return _error(request_id, INVALID_PARAMS, str(error), data=error.data)
    logger.error("Error handling %s", method, exc_info=error)
    message = str(error) or type(error).__name__
    data = {
        "type": type(error).__name__,
        "traceback": "".join(traceback.format_exception(error)),
    }
    not_ready = _not_ready(error)
    if not_ready is not None:
        data = {**data, **not_ready.data, "detail": message}
        message = not_ready.message
    return _error(request_id, INTERNAL_ERROR, message, data=data)


def main() -> None:
    """Run the server on the standard streams, with the settings file of the user."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        stream=sys.stderr,
    )
    serve_stdio(BelljarServer(BelljarConfig(), user_settings=True))


if __name__ == "__main__":
    main()
