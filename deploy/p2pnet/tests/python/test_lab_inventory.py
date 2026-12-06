#!/usr/bin/python3
"""lab_inventory.py writes only inside the lab directory lab.sh uses."""
import base64
import contextlib
import importlib.util
import io
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import yaml

MODULE_PATH = Path(__file__).resolve().parents[2] / "lab" / "lab_inventory.py"
SPEC = importlib.util.spec_from_file_location("lab_inventory", MODULE_PATH)
lab_inventory = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(lab_inventory)

SSH = "ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA lab"


class LabInventoryPathTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(lambda: __import__("shutil").rmtree(self.tmp))
        self.lab = self.tmp / "lab"
        keys = self.lab / "keys"
        wg = base64.b64encode(bytes(32)).decode()
        for index in range(1, 4):
            node = keys / f"node{index}"
            node.mkdir(parents=True)
            for name in ("wg0.pub", "wg1.pub"):
                (node / name).write_text(wg + "\n", encoding="utf-8")
            for name in ("ssh.pub", "bulk.pub", "host.pub"):
                (node / name).write_text(SSH + "\n", encoding="utf-8")
        patcher = mock.patch.dict(os.environ, {"P2PNET_LAB_DIR": str(self.lab)})
        patcher.start()
        self.addCleanup(patcher.stop)

    def run_main(self, keys, output):
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            return lab_inventory.main(["--keys-dir", str(keys), "--output", str(output)]), err.getvalue()

    def test_writes_inventory_inside_the_lab_dir(self):
        output = self.lab / "run" / "inventory.yaml"
        self.assertEqual(self.run_main(self.lab / "keys", output), (0, ""))
        data = yaml.safe_load(output.read_text(encoding="utf-8"))
        self.assertEqual([n["name"] for n in data["nodes"]], ["node1", "node2", "node3"])

    def test_refuses_paths_outside_the_lab_dir(self):
        for keys, output in ((self.lab / "keys", self.tmp / "inventory.yaml"),
                             (self.lab / "keys", self.lab / ".." / "inventory.yaml"),
                             (self.tmp, self.lab / "run" / "inventory.yaml")):
            code, err = self.run_main(keys, output)
            self.assertEqual(code, 1)
            self.assertIn("outside the lab directory", err)
        self.assertFalse((self.tmp / "inventory.yaml").exists())

    def test_refuses_output_that_is_a_directory(self):
        code, err = self.run_main(self.lab / "keys", self.lab / "keys")
        self.assertEqual(code, 1)
        self.assertIn("is a directory", err)


if __name__ == "__main__":
    unittest.main()
