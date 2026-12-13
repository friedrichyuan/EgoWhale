"""The shell entry uses the repository YAML and the split scheduler."""
import os
import subprocess
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/hand_reconstruction.sh"
CONFIG = ROOT / "egowhale/hand_reconstruction/cfgs/hand_reconstruction.yaml"


class BatchEntryTests(unittest.TestCase):
    def test_shell_entry_is_unique(self):
        self.assertEqual(list((ROOT / "scripts").glob("*hand_reconstruction*.sh")), [SCRIPT])

    def test_shell_entry_uses_repository_yaml(self):
        with TemporaryDirectory() as directory:
            python = Path(directory) / "python"
            python.write_text('#!/bin/sh\nprintf "%s\\n" "$@"\n')
            python.chmod(0o755)
            result = subprocess.run(
                ["bash", str(SCRIPT), "--dry-run"], cwd=directory, check=True,
                capture_output=True, text=True,
                env={**os.environ, "EGOWHALE_PYTHON": str(python), "SPLIT_CONFIG": "/other.yaml"},
            )
        self.assertEqual(result.stdout.splitlines(), [
            "-u", "-m", "egowhale.hand_reconstruction.pipeline.split_batch", "--config", str(CONFIG),
            "--python", str(python), "--dry-run",
        ])

    def test_shell_entry_rejects_command_line_config(self):
        result = subprocess.run(
            ["bash", str(SCRIPT), "--config=/other.yaml"], capture_output=True, text=True,
        )
        self.assertEqual(result.returncode, 2)
        self.assertIn(str(CONFIG), result.stderr)
