"""Model manager for discovering and downloading estimator models.

Resolves model paths in priority order:
1. Explicit path (user-provided)
2. Local cache (~/.belljar/models/)
3. GCS download (if URI provided)
"""

from __future__ import annotations

import logging
import subprocess
from pathlib import Path

logger = logging.getLogger(__name__)

DEFAULT_MODEL_DIR = Path.home() / ".belljar" / "models"
DEFAULT_MODEL_NAME = "best_model.pt"
# The estimator the desktop app installs: the 3-output network of the first version.
INSTALLED_MODEL_NAME = "predictor.pt"


def ensure_model(
    model_path: Path | None = None,
    gcs_uri: str | None = None,
    models_dir: Path | None = None,
) -> Path:
    """Resolve model path: explicit > local cache > GCS download.

    Args:
        model_path: Explicit path to a model checkpoint.
        gcs_uri: GCS URI to download from (e.g. gs://bucket/checkpoints/best_model.pt).
        models_dir: The models folder of the home in use; that of the home
            of the user when None. ``best_model.pt`` in it is taken before
            the ``predictor.pt`` of the desktop app.

    Returns:
        Path to the model file.

    Raises:
        FileNotFoundError: If model cannot be found or downloaded.
    """
    # 1. Explicit path
    if model_path is not None:
        model_path = Path(model_path)
        if model_path.exists():
            logger.info("Using model: %s", model_path)
            return model_path
        raise FileNotFoundError(f"Model not found at explicit path: {model_path}")

    # 2. Local cache
    folder = DEFAULT_MODEL_DIR if models_dir is None else models_dir
    cached = folder / DEFAULT_MODEL_NAME
    for candidate in (cached, folder / INSTALLED_MODEL_NAME):
        if candidate.exists():
            logger.info("Using cached model: %s", candidate)
            return candidate

    # 3. GCS download
    if gcs_uri is not None:
        return _download_from_gcs(gcs_uri, folder)

    raise FileNotFoundError(
        f"No model found. Provide --model-path, place a model at {cached}, "
        "or provide --gcs-model-uri to download."
    )


def _download_from_gcs(gcs_uri: str, folder: Path) -> Path:
    """Download a model checkpoint from GCS into a models folder."""
    folder.mkdir(parents=True, exist_ok=True)
    dest = folder / DEFAULT_MODEL_NAME
    logger.info("Downloading model from %s to %s", gcs_uri, dest)
    try:
        subprocess.run(
            ["gsutil", "cp", gcs_uri, str(dest)],
            check=True,
            capture_output=True,
            text=True,
        )
        logger.info("Download complete: %s", dest)
        return dest
    except FileNotFoundError as e:
        raise FileNotFoundError(
            "gsutil not found. Install the Google Cloud SDK to download models from GCS."
        ) from e
    except subprocess.CalledProcessError as e:
        raise FileNotFoundError(
            f"Failed to download model from {gcs_uri}: {e.stderr.strip()}"
        ) from e
