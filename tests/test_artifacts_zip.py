from __future__ import annotations

import io
import unittest
import zipfile

from welllogsai.experiment.artifacts import zip_bytes_from_files


class TestArtifactsZip(unittest.TestCase):
    def test_zip_bytes_from_files_roundtrip(self) -> None:
        files = {"a.txt": b"hello", "b.bin": b"\x00\x01\x02"}
        z = zip_bytes_from_files(files)

        with zipfile.ZipFile(io.BytesIO(z), "r") as zf:
            names = sorted(zf.namelist())
            self.assertEqual(names, ["a.txt", "b.bin"])
            self.assertEqual(zf.read("a.txt"), b"hello")
            self.assertEqual(zf.read("b.bin"), b"\x00\x01\x02")


if __name__ == "__main__":
    unittest.main()

