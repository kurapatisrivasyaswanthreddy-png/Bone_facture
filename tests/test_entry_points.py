"""Check that every documented command-line script starts without import errors.

Each script runs with --help in a fresh process, the way the README launches it.
torch, ultralytics and cv2 are replaced by empty stand-ins, so this covers the
project's own import paths and argument parsers, not model behaviour.
"""

import os
import subprocess
import sys
import tempfile
import unittest

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

ENTRY_POINTS = [
    "full_pipeline.py",
    "predict.py",
    "scripts/train_yolo11.py",
    "scripts/train_yolo26.py",
    "scripts/yolo11/train.py",
    "scripts/yolo11/evaluate.py",
    "scripts/yolo26/train.py",
    "scripts/yolo26/evaluate.py",
]

STAND_INS = {"torch.py": "", "cv2.py": "", "ultralytics.py": "YOLO = None\n"}


class TestEntryPoints(unittest.TestCase):
    def test_scripts_start(self):
        with tempfile.TemporaryDirectory() as stub_dir:
            for name, source in STAND_INS.items():
                with open(os.path.join(stub_dir, name), "w", encoding="utf-8") as f:
                    f.write(source)
            # Only the stand-ins go on PYTHONPATH. Adding the repository root
            # here would hide the import errors this test exists to catch.
            env = dict(os.environ, PYTHONPATH=stub_dir)

            for script in ENTRY_POINTS:
                with self.subTest(script=script):
                    result = subprocess.run(
                        [sys.executable, script, "--help"],
                        cwd=REPO_ROOT,
                        env=env,
                        capture_output=True,
                        text=True,
                        timeout=60,
                    )
                    self.assertEqual(result.returncode, 0, result.stderr)
                    self.assertIn("usage:", result.stdout)


if __name__ == "__main__":
    unittest.main()
