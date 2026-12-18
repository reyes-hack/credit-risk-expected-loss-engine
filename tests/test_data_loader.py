import hashlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import requests

from src import data_loader


class FakeResponse:
    def __init__(self, content, status_error=None):
        self.content = content
        self.status_error = status_error

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def raise_for_status(self):
        if self.status_error:
            raise self.status_error

    def iter_content(self, chunk_size):
        yield self.content


class DownloadDataTests(unittest.TestCase):
    def test_valid_download_is_cached_and_verified(self):
        content = b"example dataset bytes"
        checksum = hashlib.md5(content).hexdigest()
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(data_loader, "DATASET_MD5", checksum), patch.object(
                data_loader.requests, "get", return_value=FakeResponse(content)
            ) as get:
                path = data_loader.download_data(Path(directory))
                self.assertEqual(path.read_bytes(), content)
                self.assertEqual(data_loader.download_data(Path(directory)), path)
                self.assertEqual(get.call_count, 1)

    def test_bad_cache_is_not_overwritten(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / data_loader.DATASET_NAME
            path.write_bytes(b"corrupt")
            with patch.object(data_loader.requests, "get") as get:
                with self.assertRaisesRegex(ValueError, "Cached dataset checksum"):
                    data_loader.download_data(Path(directory))
                self.assertEqual(path.read_bytes(), b"corrupt")
                get.assert_not_called()

    def test_bad_download_is_rejected_and_temporary_file_removed(self):
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(data_loader.requests, "get", return_value=FakeResponse(b"corrupt")):
                with self.assertRaisesRegex(ValueError, "Downloaded dataset checksum"):
                    data_loader.download_data(Path(directory))
            self.assertEqual(list(Path(directory).iterdir()), [])

    def test_http_failure_is_not_silenced(self):
        with tempfile.TemporaryDirectory() as directory:
            response = FakeResponse(b"", requests.HTTPError("network failure"))
            with patch.object(data_loader.requests, "get", return_value=response):
                with self.assertRaisesRegex(requests.HTTPError, "network failure"):
                    data_loader.download_data(Path(directory))
            self.assertEqual(list(Path(directory).iterdir()), [])


if __name__ == "__main__":
    unittest.main()
