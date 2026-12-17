"""Regenerate the measured CUDA sources without importing PyTorch or starting a GPU."""
import hashlib
from pathlib import Path
import runpy
from shutil import copyfile
from tempfile import TemporaryDirectory
import unittest

SOURCE = Path(__file__).resolve().parents[1] / "benchmarks" / "v2"
# Hash the original measured sources with LF line endings and line-end spaces stripped.
DIGESTS = {
    "route.cu": "c847604cd8ac8e82dbc434c74f05b416935983e14f71e388c234512abfad0402",
    "qfuse.cu": "39e26d4b955291aa1a02079f21facadd47ea7447da7a915c581a3792199fbb6a",
    "frozen_control.cu": "e0ce3fff5219812d8df6d6490dbcdcff0d8e28de796040ec01f04e506da03e00",
    "fuse.cu": "dc9d0c4f85395e3bc6a549e8f55e8f3f743d21f287278614019df0c6e5cd31e2",
}


class KernelSourceTests(unittest.TestCase):
    def test_generate_and_match(self):
        with TemporaryDirectory() as folder:
            tmp = Path(folder)
            for name in ("frozen_control.cu", "certificate.cuh", "fuse.cu"):
                copyfile(SOURCE / name, tmp / name)
            modes = list(range(8))
            runpy.run_path(str(SOURCE / "router.py"))["generate"](tmp, modes)
            runpy.run_path(str(SOURCE / "qfusebuild.py"))["kernels"](tmp)
            self.assertEqual(modes[12:], ["prune", "last", "route", "ratio"])
            for name, digest in DIGESTS.items():
                text = (tmp / name).read_text(encoding="utf8")
                normalized = "\n".join(line.rstrip(" \t") for line in text.split("\n")).encode()
                self.assertEqual(hashlib.sha256(normalized).hexdigest(), digest, name)
