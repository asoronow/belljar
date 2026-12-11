"""The log lines of one run of the server, kept in memory for the window to show."""

from __future__ import annotations

import logging
import threading
from collections import deque
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Callable

__all__ = ["LINES_KEPT", "SessionLog"]

LINES_KEPT = 5000
"""How many of the latest lines are kept; the lines before them are dropped."""


class SessionLog(logging.Handler):
    """Keeps the latest lines that are logged and gives those that follow a cursor.

    Every line has a number, counted from 1 in the order the lines were
    logged, and the cursor of a reader is the number of the last line it was
    given. At most ``capacity`` lines are held, the oldest making room for
    the newest.

    Attributes:
        on_line: Called after each line is kept, on the thread that logged
            it, or None for no call. It must return at once and must not
            log.
    """

    def __init__(self, capacity: int = LINES_KEPT) -> None:
        """Make an empty log.

        Args:
            capacity: How many of the latest lines are kept.
        """
        super().__init__()
        self.setFormatter(logging.Formatter("%(message)s"))
        self._lines: deque[dict[str, Any]] = deque(maxlen=capacity)
        self._logged = 0
        self._guard = threading.Lock()
        self.on_line: Callable[[], None] | None = None

    def emit(self, record: logging.LogRecord) -> None:
        """Keep a record as a line: its level, its time and its message, with any traceback."""
        line = {
            "level": record.levelname,
            "time": datetime.fromtimestamp(record.created, timezone.utc).isoformat(),
            "message": self.format(record),
        }
        with self._guard:
            self._lines.append(line)
            self._logged += 1
        told = self.on_line
        if told is not None:
            told()

    def since(self, cursor: int = 0) -> tuple[list[dict[str, Any]], int]:
        """Return the lines logged after a cursor that are still kept, and the cursor after them.

        Args:
            cursor: The number of the last line the reader has; 0 for a
                reader that has none.
        """
        with self._guard:
            unread = min(max(self._logged - cursor, 0), len(self._lines))
            lines = list(self._lines)[len(self._lines) - unread :]
            return lines, self._logged
