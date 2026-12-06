#!/usr/bin/python3
"""Behavioral boundary tests for swarm torrent piece sizing."""
import contextlib
import importlib.util
import io
import tempfile
import unittest
from pathlib import Path
from unittest import mock

MODULE_PATH = Path(__file__).resolve().parents[2] / "libexec" / "swarm_make.py"
SPEC = importlib.util.spec_from_file_location("swarm_make", MODULE_PATH)
swarm_make = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(swarm_make)


class PieceSizeTests(unittest.TestCase):
    def test_64_gib_uses_16_mib_pieces(self):
        self.assertEqual(swarm_make.piece_size_for(64 * swarm_make.GIB), 16 * swarm_make.MIB)

    def test_above_64_gib_uses_32_mib_pieces(self):
        self.assertEqual(swarm_make.piece_size_for(64 * swarm_make.GIB + 1), 32 * swarm_make.MIB)

    def test_above_256_gib_uses_64_mib_pieces(self):
        self.assertEqual(swarm_make.piece_size_for(256 * swarm_make.GIB + 1), 64 * swarm_make.MIB)


class CheckedPathTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(lambda: __import__("shutil").rmtree(self.tmp))
        self.root = self.tmp / "torrents"
        self.root.mkdir()
        patcher = mock.patch.object(swarm_make, "TORRENTS_ROOT", self.root)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.images = self.tmp / "images"
        self.images.mkdir()
        self.image = self.images / "base.img"
        self.image.write_bytes(b"x")

    def test_accepts_the_published_layout(self):
        image, torrent = swarm_make.checked_paths(str(self.image), str(self.root / "base.img.torrent"), "base.img")
        self.assertEqual(image, self.image.resolve())
        self.assertEqual(torrent, self.root.resolve() / "base.img.torrent")

    def test_refuses_torrent_outside_root_or_misnamed(self):
        for out in (self.tmp / "base.img.torrent", self.root / ".." / "base.img.torrent",
                    self.root / "sub" / "base.img.torrent", self.root / "other.torrent"):
            with self.assertRaises(ValueError):
                swarm_make.checked_paths(str(self.image), str(out), "base.img")

    def test_refuses_bad_image_or_name(self):
        out = str(self.root / "base.img.torrent")
        for image, name in ((self.images, "images"), (self.images / "missing.img", "missing.img"),
                            (self.image, "other.img"), (self.image, "../base.img")):
            with self.assertRaises(ValueError):
                swarm_make.checked_paths(str(image), out, name)

    def test_cli_rejects_before_writing(self):
        err = io.StringIO()
        with contextlib.redirect_stderr(err), self.assertRaises(SystemExit):
            swarm_make.main([str(self.image), str(self.tmp / "base.img.torrent"), "base.img"])
        self.assertIn("torrent must be", err.getvalue())
        self.assertFalse((self.tmp / "base.img.torrent").exists())


if __name__ == "__main__":
    unittest.main()
