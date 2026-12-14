import tempfile
import unittest
from pathlib import Path

from app.ingestion.uploads import UploadError, persist_upload, safe_upload_filename


async def byte_chunks(*values):
    for value in values:
        yield value


class UploadPersistenceTests(unittest.IsolatedAsyncioTestCase):
    def test_filename_is_reduced_to_a_safe_supported_leaf(self):
        self.assertEqual(safe_upload_filename("../../My Resume.PDF"), "My_Resume.pdf")
        with self.assertRaises(UploadError) as error:
            safe_upload_filename("../../script.html")
        self.assertEqual(error.exception.status_code, 415)

    async def test_upload_is_saved_under_generated_directory(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            directory = await persist_upload(
                "resume.txt", byte_chunks(b"name: Ada", b" Lovelace"), root=root
            )

            saved = directory / "resume.txt"
            self.assertTrue(saved.is_file())
            self.assertEqual(saved.read_bytes(), b"name: Ada Lovelace")
            self.assertEqual(directory.parent.resolve(), root.resolve())

    async def test_actual_stream_size_is_enforced_and_partial_file_removed(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            with self.assertRaises(UploadError) as error:
                await persist_upload(
                    "large.pdf", byte_chunks(b"1234", b"5678"), root=root, max_bytes=7
                )

            self.assertEqual(error.exception.status_code, 413)
            self.assertEqual(list(root.iterdir()), [])

    async def test_empty_upload_is_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            with self.assertRaises(UploadError) as error:
                await persist_upload("empty.txt", byte_chunks(b"", b""), root=Path(temporary))
            self.assertEqual(error.exception.status_code, 400)


if __name__ == "__main__":
    unittest.main()
