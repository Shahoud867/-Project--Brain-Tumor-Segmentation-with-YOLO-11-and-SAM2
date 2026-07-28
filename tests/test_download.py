import hashlib
import io
import zipfile
from unittest.mock import MagicMock, patch

import pytest

from tumorseg.data.download import DownloadError, download_dataset


def _zip_bytes(filename: str, content: bytes) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr(filename, content)
    return buf.getvalue()


def _mock_response(body: bytes) -> MagicMock:
    response = MagicMock()
    response.raise_for_status = MagicMock()
    response.iter_content = MagicMock(return_value=[body])
    response.__enter__ = MagicMock(return_value=response)
    response.__exit__ = MagicMock(return_value=False)
    return response


def test_rejects_non_https_url(tmp_path):
    with pytest.raises(DownloadError, match="non-HTTPS"):
        download_dataset("http://example.com/data.zip", tmp_path)


def test_downloads_and_extracts_when_checksum_matches(tmp_path):
    body = _zip_bytes("labels.txt", b"0 0.5 0.5 0.2 0.2")
    expected_hash = hashlib.sha256(body).hexdigest()

    with patch("tumorseg.data.download.requests.get", return_value=_mock_response(body)):
        result_dir = download_dataset(
            "https://example.com/data.zip",
            tmp_path,
            expected_sha256=expected_hash,
        )

    assert (result_dir / "labels.txt").read_text() == "0 0.5 0.5 0.2 0.2"


def test_checksum_mismatch_raises_and_removes_archive(tmp_path):
    body = _zip_bytes("labels.txt", b"data")

    with patch("tumorseg.data.download.requests.get", return_value=_mock_response(body)):
        with pytest.raises(DownloadError, match="Checksum mismatch"):
            download_dataset(
                "https://example.com/data.zip",
                tmp_path,
                expected_sha256="0" * 64,
            )

    assert not (tmp_path / "dataset.zip").exists()


def test_missing_checksum_still_downloads(tmp_path, caplog):
    body = _zip_bytes("labels.txt", b"data")
    with patch("tumorseg.data.download.requests.get", return_value=_mock_response(body)):
        result_dir = download_dataset("https://example.com/data.zip", tmp_path)
    assert (result_dir / "labels.txt").exists()
