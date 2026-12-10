"""Files that are fetched once and checked against a registered hash before they are used.

    registry   Each file is described once: its name, the file it is stored as
               in its directory, the URL it is downloaded from, its SHA-256,
               its size and its licence.
    checking   A file found in the directory is hashed before it is used. The
               check is recorded in a manifest in that directory, and a file
               whose size and modification time are those of its record is
               not hashed again.
    fetching   A missing file is downloaded beside its place under a name
               ending in ``.part``, hashed as it arrives, and moved into place
               only when its size and hash are the registered ones. A
               download that starts on https stays on https through every
               redirect.

Each kind of file subclasses :class:`RegisteredFile` to say what its files are
called in messages, which command fetches them, and which errors report them.
"""

from __future__ import annotations

import contextlib
import hashlib
import http.client
import json
import logging
import os
import secrets
import urllib.error
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import IO, TYPE_CHECKING, Any, BinaryIO, ClassVar, Generic, Literal, TypeVar
from urllib.parse import urlsplit

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable
    from http.client import HTTPMessage
    from pathlib import Path

__all__ = [
    "MANIFEST_NAME",
    "FileMismatchError",
    "FileState",
    "FileStatus",
    "FileUnavailableError",
    "RegisteredFile",
    "RegisteredFileError",
    "ensure_file",
    "ensure_files",
    "file_status",
]

logger = logging.getLogger(__name__)

MANIFEST_NAME = "manifest.json"

_CHUNK_BYTES = 1 << 20
_TIMEOUT_SECONDS = 60.0


class RegisteredFileError(Exception):
    """A registered file could not be made ready for use.

    Attributes:
        file: The file concerned.
    """

    def __init__(self, message: str, file: RegisteredFile) -> None:
        super().__init__(message)
        self.file = file


class FileUnavailableError(RegisteredFileError):
    """A file is not in its directory and was not obtained.

    Raised when no download was asked for, when the download failed or
    brought fewer bytes than registered, and when the directory cannot be
    read or written. Nothing is wrong with the files that are there, and
    trying again may succeed.
    """


class FileMismatchError(RegisteredFileError):
    """A file is not the registered one: its size or its hash differs.

    Raised for a file found in the directory, which is left as it is, and for
    a download that brought the registered number of bytes with another hash,
    or more bytes than registered, of which nothing is kept.

    Attributes:
        actual_sha256: SHA-256 of the file or of the download; None when the
            size alone told it apart: a file of another size is not hashed,
            and a download is cut off once it exceeds the registered size.
        actual_size: Size in bytes of the file, or the bytes read of the
            download.
    """

    def __init__(
        self, message: str, file: RegisteredFile, actual_sha256: str | None, actual_size: int
    ) -> None:
        super().__init__(message, file)
        self.actual_sha256 = actual_sha256
        self.actual_size = actual_size


@dataclass(frozen=True)
class RegisteredFile:
    """One file with a registered size and hash.

    Attributes:
        name: Short name the file goes by in the manifest.
        title: What the file is, for people.
        file_name: Name of the file in its directory.
        url: Where the file is downloaded from.
        sha256: SHA-256 of the file, in lowercase hexadecimal.
        size: Size of the file in bytes.
        licence: Licence the file is published under.
        credit: The credit to show with the file, where its licence asks for
            one: who made it, where it is published, and what was changed.
        noun: What a file of this kind is called after its title in messages.
        kind: What files of this kind make up, in one word a program can
            tell them apart by.
        fetch_command: The command that fetches files of this kind, as typed.
        unavailable_error: Raised for a file of this kind that was not obtained.
        mismatch_error: Raised for a file of this kind that is not the
            registered one.
    """

    name: str
    title: str
    file_name: str
    url: str
    sha256: str
    size: int
    licence: str
    credit: str | None = None

    noun: ClassVar[str] = "file"
    kind: ClassVar[str] = "file"
    fetch_command: ClassVar[str]
    unavailable_error: ClassVar[type[FileUnavailableError]] = FileUnavailableError
    mismatch_error: ClassVar[type[FileMismatchError]] = FileMismatchError


F = TypeVar("F", bound=RegisteredFile)

FileState = Literal["verified", "unverified", "wrong_size", "missing"]


@dataclass(frozen=True)
class FileStatus(Generic[F]):
    """How a registered file stands in its directory, as far as can be told without hashing.

    Attributes:
        file: The file.
        path: Where it is, or would be.
        state: ``"verified"`` when the manifest records a check of the file as
            it is now, ``"unverified"`` when the file is there with the
            registered size and no such record, ``"wrong_size"`` when it is
            there with another size, ``"missing"`` when it is not there.
        size_on_disk: Size of the file in bytes; None when it is missing.
    """

    file: F
    path: Path
    state: FileState
    size_on_disk: int | None


def file_status(file: F, directory: Path) -> FileStatus[F]:
    """Tell how a registered file stands in its directory, without hashing it.

    Nothing is written: a file reported as ``"unverified"`` is hashed, and the
    check recorded, by :func:`ensure_file`.
    """
    path = directory / file.file_name
    try:
        found = path.stat()
    except OSError:
        return FileStatus(file, path, "missing", None)
    state: FileState
    if found.st_size != file.size:
        state = "wrong_size"
    elif _is_recorded(_read_manifest(directory).get(file.file_name), file, found):
        state = "verified"
    else:
        state = "unverified"
    return FileStatus(file, path, state, found.st_size)


def ensure_file(
    file: F,
    directory: Path,
    *,
    progress: Callable[[F, int, int], None] | None = None,
    fetch: bool = True,
) -> Path:
    """Return the path of a file that is known to be the registered one.

    A file already in the directory is refused when its size is not the
    registered one, and otherwise hashed, unless the manifest records a check
    of a file of its size and modification time. A missing file is downloaded
    when ``fetch`` allows it.

    The record is trusted on size and modification time alone: a file
    swapped by someone who can write the directory and set both is not
    noticed.

    Args:
        file: The file wanted.
        directory: Directory the file is kept in; created for a download.
        progress: Called with the file, the bytes received and the bytes
            expected: once before a download starts and after every chunk of
            it. Not called for a file that is already there. Whatever it
            raises ends the download and is passed on, and nothing of the
            download is kept.
        fetch: Whether a missing file may be downloaded.

    Returns:
        The path of the verified file.

    Raises:
        FileUnavailableError: If the file is missing and ``fetch`` is off, if
            its download fails or brings fewer bytes than registered, or if
            the directory cannot be read or written. The error raised is the
            file's ``unavailable_error``.
        FileMismatchError: If the file in the directory does not have the
            registered size and hash, or if a download brings the registered
            number of bytes with another hash, or more bytes. A file in the
            directory is left untouched. The error raised is the file's
            ``mismatch_error``.
    """
    path = directory / file.file_name
    try:
        found = path.stat()
    except FileNotFoundError:
        found = None
    except OSError as error:
        raise file.unavailable_error(
            f"{path} cannot be read ({type(error).__name__}: {error})", file
        ) from error

    if found is None:
        if not fetch:
            raise file.unavailable_error(
                f"{file.file_name} is not in {directory} and no download was asked for. "
                f"Run `{file.fetch_command}`, or save {file.url} as {path}.",
                file,
            )
        logger.info("Downloading %s from %s", file.file_name, file.url)
        _record(directory, file, _download(file, directory, progress), fetched=True)
        logger.info("Downloaded and verified %s", path)
        return path

    left_as_it_is = (
        f"The file was left as it is. Move it away or delete it and run `{file.fetch_command}`, "
        f"or replace it with {file.url}."
    )
    if found.st_size != file.size:
        raise file.mismatch_error(
            f"{path} is not the registered {file.title} {file.noun}: expected {file.size} "
            f"bytes, found {found.st_size} bytes. {left_as_it_is}",
            file,
            None,
            found.st_size,
        )
    if _is_recorded(_read_manifest(directory).get(file.file_name), file, found):
        return path
    try:
        sha256 = _sha256(path)
    except OSError as error:
        raise file.unavailable_error(
            f"{path} cannot be read ({type(error).__name__}: {error})", file
        ) from error
    if sha256 != file.sha256:
        raise file.mismatch_error(
            f"{path} is not the registered {file.title} {file.noun}: expected sha256 "
            f"{file.sha256}, found sha256 {sha256}. {left_as_it_is}",
            file,
            sha256,
            found.st_size,
        )
    # The stat taken before hashing is the one recorded: a file changed while it was being
    # read then differs from its record and is hashed again.
    _record(directory, file, found, fetched=False)
    logger.info("Verified %s", path)
    return path


def ensure_files(
    files: Iterable[F],
    directory: Path,
    *,
    progress: Callable[[F, int, int], None] | None = None,
    fetch: bool = True,
) -> list[RegisteredFileError]:
    """Make each file ready as :func:`ensure_file` does, going on past one that fails.

    Returns:
        The errors of the files that could not be made ready, in the order of
        the files; none when every file is ready.
    """
    errors: list[RegisteredFileError] = []
    for file in files:
        try:
            ensure_file(file, directory, progress=progress, fetch=fetch)
        except RegisteredFileError as error:
            errors.append(error)
    return errors


def _download(
    file: F,
    directory: Path,
    progress: Callable[[F, int, int], None] | None,
) -> os.stat_result:
    """Download a file into its place, keeping nothing unless it is the registered one.

    Returns:
        The stat of the file that was put in place.

    Raises:
        FileUnavailableError: If the file could not be fetched or written.
        FileMismatchError: If what arrived is not the registered file.
    """
    part_path = directory / f"{file.file_name}.{secrets.token_hex(4)}.part"
    try:
        directory.mkdir(parents=True, exist_ok=True)
        with open(part_path, "xb") as part:
            sha256 = _receive(file, part, progress)
            # The bytes are on disk before the file takes its name, so that a crash cannot
            # leave the name on a file the manifest vouches for and the disk does not hold.
            part.flush()
            os.fsync(part.fileno())
        if sha256 != file.sha256:
            raise file.mismatch_error(
                f"The download of {file.file_name} from {file.url} is not the registered "
                f"file: expected sha256 {file.sha256}, received sha256 {sha256} in the "
                f"{file.size} bytes expected. Nothing was kept.",
                file,
                sha256,
                file.size,
            )
        # Renaming changes neither the size nor the modification time, so the stat is taken
        # here, where a failure is reported as the rest of the download is.
        placed = part_path.stat()
        os.replace(part_path, directory / file.file_name)
    except (OSError, http.client.HTTPException) as error:
        raise file.unavailable_error(
            f"{file.file_name} could not be downloaded from {file.url} into {directory} "
            f"({type(error).__name__}: {error}). Run `{file.fetch_command}` to try again, or "
            f"save the file as {directory / file.file_name} by hand.",
            file,
        ) from error
    finally:
        # Removing the part file fails where creating it did, and that failure must not
        # replace the error being raised.
        with contextlib.suppress(OSError):
            part_path.unlink()
    return placed


class _HttpsRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Follows redirects as urllib does, except from https to any other scheme.

    Each hop is checked against the request it answers, so a chain that
    starts on https cannot leave it. The host may change.
    """

    def redirect_request(
        self,
        req: urllib.request.Request,
        fp: IO[bytes],
        code: int,
        msg: str,
        headers: HTTPMessage,
        newurl: str,
    ) -> urllib.request.Request | None:
        if urlsplit(req.full_url).scheme == "https" and urlsplit(newurl).scheme != "https":
            raise urllib.error.URLError(
                f"the redirect from {req.full_url} to {newurl} leaves https and was not followed"
            )
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _receive(
    file: F,
    part: BinaryIO,
    progress: Callable[[F, int, int], None] | None,
) -> str:
    """Write the registered number of bytes from the URL to ``part`` and return their SHA-256.

    Raises:
        FileMismatchError: Once more bytes than registered have arrived; the
            rest is not read, so that a source that never ends cannot fill
            the disk.
        FileUnavailableError: If the stream ends with fewer bytes than
            registered.
    """
    digest = hashlib.sha256()
    received = 0
    if progress is not None:
        progress(file, 0, file.size)
    # No header is added: the request goes out under urllib's own user agent, which names the
    # version of Python and nothing of the user, the machine or the application.
    opener = urllib.request.build_opener(_HttpsRedirectHandler)
    with opener.open(file.url, timeout=_TIMEOUT_SECONDS) as response:
        while chunk := response.read(_CHUNK_BYTES):
            part.write(chunk)
            digest.update(chunk)
            received += len(chunk)
            if progress is not None:
                progress(file, received, file.size)
            if received > file.size:
                raise file.mismatch_error(
                    f"The download of {file.file_name} from {file.url} is not the "
                    f"registered file: expected {file.size} bytes with sha256 "
                    f"{file.sha256}, and more bytes than that were sent. Nothing was kept.",
                    file,
                    None,
                    received,
                )
    # A response read in chunks ends quietly when the connection drops, and a page sent in
    # place of the file is short as well: either way another attempt may bring the file.
    if received < file.size:
        raise file.unavailable_error(
            f"The download of {file.file_name} from {file.url} ended after {received} of "
            f"{file.size} bytes. Nothing was kept; run `{file.fetch_command}` to try again.",
            file,
        )
    return digest.hexdigest()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        while chunk := file.read(_CHUNK_BYTES):
            digest.update(chunk)
    return digest.hexdigest()


def _read_manifest(directory: Path) -> dict[str, dict[str, Any]]:
    """The manifest's records by file name; none when there is no manifest that can be read."""
    path = directory / MANIFEST_NAME
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    except (OSError, ValueError) as error:
        logger.warning(
            "The manifest %s could not be read (%s: %s); the files beside it are hashed again",
            path,
            type(error).__name__,
            error,
        )
        return {}
    files = document.get("files") if isinstance(document, dict) else None
    if not isinstance(files, dict):
        return {}
    return {name: record for name, record in files.items() if isinstance(record, dict)}


def _is_recorded(
    record: dict[str, Any] | None, file: RegisteredFile, found: os.stat_result
) -> bool:
    """Whether the record is of a check of the registered file as it is found now."""
    return (
        record is not None
        and record.get("sha256") == file.sha256
        and record.get("size") == file.size == found.st_size
        and record.get("modified_ns") == found.st_mtime_ns
    )


def _record(directory: Path, file: RegisteredFile, found: os.stat_result, *, fetched: bool) -> None:
    """Record in the manifest that the file, as found, is the registered one.

    A file that was already recorded with this hash keeps the times of its
    first record. A manifest that cannot be written is logged and otherwise
    ignored: the file is then hashed again the next time it is asked for.
    """
    records = _read_manifest(directory)
    previous = records.get(file.file_name, {})
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    if fetched:
        fetched_at, verified_at = now, now
    elif previous.get("sha256") == file.sha256:
        fetched_at, verified_at = previous.get("fetched_at"), previous.get("verified_at", now)
    else:
        fetched_at, verified_at = None, now
    records[file.file_name] = {
        "name": file.name,
        "sha256": file.sha256,
        "size": file.size,
        "url": file.url,
        "fetched_at": fetched_at,
        "verified_at": verified_at,
        "modified_ns": found.st_mtime_ns,
    }

    path = directory / MANIFEST_NAME
    part_path = directory / f"{MANIFEST_NAME}.{secrets.token_hex(4)}.part"
    try:
        part_path.write_text(json.dumps({"files": records}, indent=2) + "\n", encoding="utf-8")
        os.replace(part_path, path)
    except OSError as error:
        logger.warning(
            "The manifest %s could not be written (%s: %s)", path, type(error).__name__, error
        )
        with contextlib.suppress(OSError):
            part_path.unlink()
