"""The pretrained weights the registration runs on: what they are and how they are obtained.

    registry   Each weight file is described once: its name, the file it is
               stored as under the models directory, the URL it is downloaded
               from, its SHA-256, its size and its licence.
    checking   A file found in the models directory is hashed before it is
               used. The check is recorded in a manifest in that directory,
               and a file whose size and modification time are those of its
               record is not hashed again.
    fetching   A missing file is downloaded beside its place under a name
               ending in ``.part``, hashed as it arrives, and moved into place
               only when its size and hash are the registered ones. A
               download that starts on https stays on https through every
               redirect.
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
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import IO, TYPE_CHECKING, Any, BinaryIO, Literal
from urllib.parse import urlsplit

if TYPE_CHECKING:
    from http.client import HTTPMessage
    from pathlib import Path

    from belljar.config import BelljarConfig

__all__ = [
    "DINOV2_VIT_S14",
    "MANIFEST_NAME",
    "REGISTRATION_WEIGHTS",
    "SAM_VIT_B",
    "RegistrationWeights",
    "WeightFile",
    "WeightProgress",
    "WeightState",
    "WeightStatus",
    "WeightsError",
    "WeightsMismatchError",
    "WeightsUnavailableError",
    "ensure_registration_weights",
    "ensure_weight",
    "weight_status",
]

logger = logging.getLogger(__name__)

MANIFEST_NAME = "manifest.json"

_CHUNK_BYTES = 1 << 20
_TIMEOUT_SECONDS = 60.0


@dataclass(frozen=True)
class WeightFile:
    """One file of pretrained weights.

    Attributes:
        name: Short name the file goes by in the manifest.
        title: What the weights are, for people.
        file_name: Name of the file under the models directory.
        url: Where the file is downloaded from.
        sha256: SHA-256 of the file, in lowercase hexadecimal.
        size: Size of the file in bytes.
        licence: SPDX identifier of the licence the weights are published under.
    """

    name: str
    title: str
    file_name: str
    url: str
    sha256: str
    size: int
    licence: str


SAM_VIT_B = WeightFile(
    name="sam_vit_b",
    title="Segment Anything ViT-B",
    file_name="sam_vit_b.pth",
    url="https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth",
    sha256="ec2df62732614e57411cdcf32a23ffdf28910380d03139ee0f4fcbe91eb8c912",
    size=375042383,
    licence="Apache-2.0",
)

DINOV2_VIT_S14 = WeightFile(
    name="dinov2_vit_s14",
    title="DINOv2 ViT-S/14",
    file_name="dinov2_vit_s14.safetensors",
    url=(
        "https://huggingface.co/timm/vit_small_patch14_dinov2.lvd142m/resolve/"
        "4610ca143709d58a633b6397a74412c2c3842454/model.safetensors"
    ),
    sha256="04d27f3400d059fc0cfd7d17dd1909a75bf3ea8fb3eeb48b97cb99e57ee20081",
    size=88240510,
    licence="Apache-2.0",
)

REGISTRATION_WEIGHTS = (SAM_VIT_B, DINOV2_VIT_S14)

WeightProgress = Callable[[WeightFile, int, int], None]
"""Called while a file downloads, with the file, the bytes received and the bytes expected."""

WeightState = Literal["verified", "unverified", "wrong_size", "missing"]


class WeightsError(Exception):
    """A weight file could not be made ready for use.

    Attributes:
        weight: The file concerned.
    """

    def __init__(self, message: str, weight: WeightFile) -> None:
        super().__init__(message)
        self.weight = weight


class WeightsUnavailableError(WeightsError):
    """A weight file is not in the models directory and was not obtained.

    Raised when no download was asked for, when the download failed or
    brought fewer bytes than registered, and when the models directory cannot
    be read or written. Nothing is wrong with the files that are there, and
    trying again may succeed, so a caller may go on without the model the
    file belongs to.
    """


class WeightsMismatchError(WeightsError):
    """A file is not the registered one: its size or its hash differs.

    Raised for a file found in the models directory, which is left as it is,
    and for a download that brought the registered number of bytes with
    another hash, or more bytes than registered, of which nothing is kept.

    Attributes:
        actual_sha256: SHA-256 of the file or of the download; None when the
            size alone told it apart: a file of another size is not hashed,
            and a download is cut off once it exceeds the registered size.
        actual_size: Size in bytes of the file, or the bytes read of the
            download.
    """

    def __init__(
        self, message: str, weight: WeightFile, actual_sha256: str | None, actual_size: int
    ) -> None:
        super().__init__(message, weight)
        self.actual_sha256 = actual_sha256
        self.actual_size = actual_size


@dataclass(frozen=True)
class WeightStatus:
    """How a weight file stands in a models directory, as far as can be told without hashing.

    Attributes:
        weight: The file.
        path: Where it is, or would be.
        state: ``"verified"`` when the manifest records a check of the file as
            it is now, ``"unverified"`` when the file is there with the
            registered size and no such record, ``"wrong_size"`` when it is
            there with another size, ``"missing"`` when it is not there.
        size_on_disk: Size of the file in bytes; None when it is missing.
    """

    weight: WeightFile
    path: Path
    state: WeightState
    size_on_disk: int | None


@dataclass(frozen=True)
class RegistrationWeights:
    """The verified weight files of the registration.

    Attributes:
        sam: The Segment Anything checkpoint, for
            :func:`belljar.registration.sam.load_sam_predictor`.
        dinov2: The DINOv2 weights, for
            :func:`belljar.registration.dense.load_feature_extractor`.
    """

    sam: Path
    dinov2: Path


def weight_status(weight: WeightFile, models_dir: Path) -> WeightStatus:
    """Tell how a weight file stands in the models directory, without hashing it.

    Nothing is written: a file reported as ``"unverified"`` is hashed, and the
    check recorded, by :func:`ensure_weight`.
    """
    path = models_dir / weight.file_name
    try:
        found = path.stat()
    except OSError:
        return WeightStatus(weight, path, "missing", None)
    state: WeightState
    if found.st_size != weight.size:
        state = "wrong_size"
    elif _is_recorded(_read_manifest(models_dir).get(weight.file_name), weight, found):
        state = "verified"
    else:
        state = "unverified"
    return WeightStatus(weight, path, state, found.st_size)


def ensure_weight(
    weight: WeightFile,
    models_dir: Path,
    *,
    progress: WeightProgress | None = None,
    fetch: bool = True,
) -> Path:
    """Return the path of a weight file that is known to be the registered one.

    A file already in the models directory is refused when its size is not
    the registered one, and otherwise hashed, unless the manifest records a
    check of a file of its size and modification time. A missing file is
    downloaded when ``fetch`` allows it.

    The record is trusted on size and modification time alone: a file
    swapped by someone who can write the models directory and set both is
    not noticed.

    Args:
        weight: The file wanted.
        models_dir: Directory the file is kept in; created for a download.
        progress: Called with the file, the bytes received and the bytes
            expected: once before a download starts and after every chunk of
            it. Not called for a file that is already there.
        fetch: Whether a missing file may be downloaded.

    Returns:
        The path of the verified file.

    Raises:
        WeightsUnavailableError: If the file is missing and ``fetch`` is off,
            if its download fails or brings fewer bytes than registered, or
            if the models directory cannot be read or written.
        WeightsMismatchError: If the file in the models directory does not
            have the registered size and hash, or if a download brings the
            registered number of bytes with another hash, or more bytes. A
            file in the models directory is left untouched.
    """
    path = models_dir / weight.file_name
    try:
        found = path.stat()
    except FileNotFoundError:
        found = None
    except OSError as error:
        raise WeightsUnavailableError(
            f"{path} cannot be read ({type(error).__name__}: {error})", weight
        ) from error

    if found is None:
        if not fetch:
            raise WeightsUnavailableError(
                f"{weight.file_name} is not in {models_dir} and no download was asked for. "
                f"Run `belljar models fetch`, or save {weight.url} as {path}.",
                weight,
            )
        logger.info("Downloading %s from %s", weight.file_name, weight.url)
        _record(models_dir, weight, _download(weight, models_dir, progress), fetched=True)
        logger.info("Downloaded and verified %s", path)
        return path

    left_as_it_is = (
        "The file was left as it is. Move it away or delete it and run `belljar models fetch`, "
        f"or replace it with {weight.url}."
    )
    if found.st_size != weight.size:
        raise WeightsMismatchError(
            f"{path} is not the registered {weight.title} weights: expected {weight.size} "
            f"bytes, found {found.st_size} bytes. {left_as_it_is}",
            weight,
            None,
            found.st_size,
        )
    if _is_recorded(_read_manifest(models_dir).get(weight.file_name), weight, found):
        return path
    try:
        sha256 = _sha256(path)
    except OSError as error:
        raise WeightsUnavailableError(
            f"{path} cannot be read ({type(error).__name__}: {error})", weight
        ) from error
    if sha256 != weight.sha256:
        raise WeightsMismatchError(
            f"{path} is not the registered {weight.title} weights: expected sha256 "
            f"{weight.sha256}, found sha256 {sha256}. {left_as_it_is}",
            weight,
            sha256,
            found.st_size,
        )
    # The stat taken before hashing is the one recorded: a file changed while it was being
    # read then differs from its record and is hashed again.
    _record(models_dir, weight, found, fetched=False)
    logger.info("Verified %s", path)
    return path


def ensure_registration_weights(
    config: BelljarConfig,
    *,
    progress: WeightProgress | None = None,
    fetch: bool = True,
) -> RegistrationWeights:
    """Return the weight files of the registration, verified, fetching the missing ones.

    The files are looked for in ``config.models_dir``, each as
    :func:`ensure_weight` does it.

    A caller that can register without the models catches
    :class:`WeightsUnavailableError`. A :class:`WeightsMismatchError` is not
    one: it reports a file that someone has to look at.

    Args:
        config: Application settings; ``models_dir`` is read here.
        progress: Called with the file, the bytes received and the bytes
            expected while a file downloads.
        fetch: Whether missing files may be downloaded.

    Returns:
        The paths of the verified files.

    Raises:
        WeightsUnavailableError: If a file is missing and could not be fetched.
        WeightsMismatchError: If a file does not have the registered size and
            hash.
    """
    models_dir = config.models_dir
    return RegistrationWeights(
        sam=ensure_weight(SAM_VIT_B, models_dir, progress=progress, fetch=fetch),
        dinov2=ensure_weight(DINOV2_VIT_S14, models_dir, progress=progress, fetch=fetch),
    )


def _download(
    weight: WeightFile,
    models_dir: Path,
    progress: WeightProgress | None,
) -> os.stat_result:
    """Download a weight file into its place, keeping nothing unless it is the registered one.

    Returns:
        The stat of the file that was put in place.

    Raises:
        WeightsUnavailableError: If the file could not be fetched or written.
        WeightsMismatchError: If what arrived is not the registered file.
    """
    part_path = models_dir / f"{weight.file_name}.{secrets.token_hex(4)}.part"
    try:
        models_dir.mkdir(parents=True, exist_ok=True)
        with open(part_path, "xb") as part:
            sha256 = _receive(weight, part, progress)
            # The bytes are on disk before the file takes its name, so that a crash cannot
            # leave the name on a file the manifest vouches for and the disk does not hold.
            part.flush()
            os.fsync(part.fileno())
        if sha256 != weight.sha256:
            raise WeightsMismatchError(
                f"The download of {weight.file_name} from {weight.url} is not the registered "
                f"file: expected sha256 {weight.sha256}, received sha256 {sha256} in the "
                f"{weight.size} bytes expected. Nothing was kept.",
                weight,
                sha256,
                weight.size,
            )
        # Renaming changes neither the size nor the modification time, so the stat is taken
        # here, where a failure is reported as the rest of the download is.
        placed = part_path.stat()
        os.replace(part_path, models_dir / weight.file_name)
    except (OSError, http.client.HTTPException) as error:
        raise WeightsUnavailableError(
            f"{weight.file_name} could not be downloaded from {weight.url} into {models_dir} "
            f"({type(error).__name__}: {error}). Run `belljar models fetch` to try again, or "
            f"save the file as {models_dir / weight.file_name} by hand.",
            weight,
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
    weight: WeightFile,
    part: BinaryIO,
    progress: WeightProgress | None,
) -> str:
    """Write the registered number of bytes from the URL to ``part`` and return their SHA-256.

    Raises:
        WeightsMismatchError: Once more bytes than registered have arrived;
            the rest is not read, so that a source that never ends cannot
            fill the disk.
        WeightsUnavailableError: If the stream ends with fewer bytes than
            registered.
    """
    digest = hashlib.sha256()
    received = 0
    if progress is not None:
        progress(weight, 0, weight.size)
    # No header is added: the request goes out under urllib's own user agent, which names the
    # version of Python and nothing of the user, the machine or the application.
    opener = urllib.request.build_opener(_HttpsRedirectHandler)
    with opener.open(weight.url, timeout=_TIMEOUT_SECONDS) as response:
        while chunk := response.read(_CHUNK_BYTES):
            part.write(chunk)
            digest.update(chunk)
            received += len(chunk)
            if progress is not None:
                progress(weight, received, weight.size)
            if received > weight.size:
                raise WeightsMismatchError(
                    f"The download of {weight.file_name} from {weight.url} is not the "
                    f"registered file: expected {weight.size} bytes with sha256 "
                    f"{weight.sha256}, and more bytes than that were sent. Nothing was kept.",
                    weight,
                    None,
                    received,
                )
    # A response read in chunks ends quietly when the connection drops, and a page sent in
    # place of the file is short as well: either way another attempt may bring the file.
    if received < weight.size:
        raise WeightsUnavailableError(
            f"The download of {weight.file_name} from {weight.url} ended after {received} of "
            f"{weight.size} bytes. Nothing was kept; run `belljar models fetch` to try again.",
            weight,
        )
    return digest.hexdigest()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        while chunk := file.read(_CHUNK_BYTES):
            digest.update(chunk)
    return digest.hexdigest()


def _read_manifest(models_dir: Path) -> dict[str, dict[str, Any]]:
    """The manifest's records by file name; none when there is no manifest that can be read."""
    path = models_dir / MANIFEST_NAME
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    except (OSError, ValueError) as error:
        logger.warning(
            "The manifest %s could not be read (%s: %s); the weight files are hashed again",
            path,
            type(error).__name__,
            error,
        )
        return {}
    files = document.get("files") if isinstance(document, dict) else None
    if not isinstance(files, dict):
        return {}
    return {name: record for name, record in files.items() if isinstance(record, dict)}


def _is_recorded(record: dict[str, Any] | None, weight: WeightFile, found: os.stat_result) -> bool:
    """Whether the record is of a check of the registered file as it is found now."""
    return (
        record is not None
        and record.get("sha256") == weight.sha256
        and record.get("size") == weight.size == found.st_size
        and record.get("modified_ns") == found.st_mtime_ns
    )


def _record(models_dir: Path, weight: WeightFile, found: os.stat_result, *, fetched: bool) -> None:
    """Record in the manifest that the file, as found, is the registered one.

    A file that was already recorded with this hash keeps the times of its
    first record. A manifest that cannot be written is logged and otherwise
    ignored: the file is then hashed again the next time it is asked for.
    """
    records = _read_manifest(models_dir)
    previous = records.get(weight.file_name, {})
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    if fetched:
        fetched_at, verified_at = now, now
    elif previous.get("sha256") == weight.sha256:
        fetched_at, verified_at = previous.get("fetched_at"), previous.get("verified_at", now)
    else:
        fetched_at, verified_at = None, now
    records[weight.file_name] = {
        "name": weight.name,
        "sha256": weight.sha256,
        "size": weight.size,
        "url": weight.url,
        "fetched_at": fetched_at,
        "verified_at": verified_at,
        "modified_ns": found.st_mtime_ns,
    }

    path = models_dir / MANIFEST_NAME
    part_path = models_dir / f"{MANIFEST_NAME}.{secrets.token_hex(4)}.part"
    try:
        part_path.write_text(json.dumps({"files": records}, indent=2) + "\n", encoding="utf-8")
        os.replace(part_path, path)
    except OSError as error:
        logger.warning(
            "The manifest %s could not be written (%s: %s)", path, type(error).__name__, error
        )
        with contextlib.suppress(OSError):
            part_path.unlink()
