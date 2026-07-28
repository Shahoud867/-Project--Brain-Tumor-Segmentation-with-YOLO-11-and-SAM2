"""Scripted, verifiable dataset download.

Replaces the original notebook's `google.colab.files.upload()` step, which
required a human to click through a browser dialog and made the notebook
impossible to run headlessly or in CI. This module downloads a dataset
archive over HTTPS, verifies its SHA-256 checksum, and extracts it.
"""

from __future__ import annotations

import hashlib
import logging
import zipfile
from pathlib import Path

import requests

logger = logging.getLogger(__name__)

_CHUNK_SIZE = 1 << 20  # 1 MiB


class DownloadError(RuntimeError):
    """Raised when a dataset fails to download or fails checksum verification."""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(_CHUNK_SIZE), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download_dataset(
    url: str,
    destination_dir: str | Path,
    *,
    expected_sha256: str | None = None,
    archive_name: str = "dataset.zip",
    timeout_seconds: int = 60,
) -> Path:
    """Download and extract a zipped dataset, verifying its checksum if provided.

    Parameters
    ----------
    url: HTTPS URL of the dataset archive (e.g. a Roboflow export link).
    destination_dir: directory the archive is extracted into.
    expected_sha256: if given, the download is rejected when the hash doesn't match.
    archive_name: filename used for the downloaded archive before extraction.
    timeout_seconds: network timeout for the download request.

    Returns
    -------
    Path to ``destination_dir``.
    """
    if not url.lower().startswith("https://"):
        raise DownloadError(f"Refusing to download over a non-HTTPS URL: {url}")

    destination_dir = Path(destination_dir)
    destination_dir.mkdir(parents=True, exist_ok=True)
    archive_path = destination_dir / archive_name

    logger.info("Downloading dataset from %s", url)
    with requests.get(url, stream=True, timeout=timeout_seconds) as response:
        response.raise_for_status()
        with archive_path.open("wb") as fh:
            for chunk in response.iter_content(chunk_size=_CHUNK_SIZE):
                fh.write(chunk)

    if expected_sha256 is not None:
        actual = _sha256(archive_path)
        if actual.lower() != expected_sha256.lower():
            archive_path.unlink(missing_ok=True)
            raise DownloadError(
                f"Checksum mismatch for {url}: expected {expected_sha256}, got {actual}"
            )
        logger.info("Checksum verified: %s", actual)
    else:
        logger.warning(
            "No expected_sha256 provided; downloaded archive integrity was not verified."
        )

    logger.info("Extracting %s to %s", archive_path, destination_dir)
    with zipfile.ZipFile(archive_path) as zf:
        zf.extractall(destination_dir)

    return destination_dir
