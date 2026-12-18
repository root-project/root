import tempfile
import unittest
from unittest.mock import Mock, patch

from build_utils import upload_file


class UploadFileTest(unittest.TestCase):
    def test_upload_stops_after_success(self):
        for failures in (0, 1, 5):
            with self.subTest(failures=failures), tempfile.NamedTemporaryFile() as source:
                connection = Mock()
                connection.create_object.side_effect = [OSError()] * failures + [None]
                with patch("build_utils.time.sleep"):
                    upload_file(connection, "container", "artifact", source.name)
                self.assertEqual(connection.create_object.call_count, failures + 1)
