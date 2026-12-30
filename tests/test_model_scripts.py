"""Behaviour tests for the evaluate and train scripts using a fake YOLO model.

torch, ultralytics and cv2 are replaced by small stand-ins, so no GPU, dataset
or real inference is needed.
"""

import contextlib
import importlib
import logging
import os
import sys
import tempfile
import types
import unittest
from unittest import mock

import numpy as np

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
MODEL_PACKAGES = ("yolo11", "yolo26")


class FakeOutOfMemoryError(RuntimeError):
    pass


@contextlib.contextmanager
def import_with_fakes(module_name, yolo_class):
    """Import a project module against stand-in ML packages, then clean up."""
    torch = types.ModuleType("torch")
    torch.cuda = types.SimpleNamespace(
        is_available=lambda: False, OutOfMemoryError=FakeOutOfMemoryError
    )
    ultralytics = types.ModuleType("ultralytics")
    ultralytics.YOLO = yolo_class
    fakes = {"torch": torch, "ultralytics": ultralytics, "cv2": types.ModuleType("cv2")}
    with mock.patch.dict(sys.modules, fakes):
        for name in list(sys.modules):
            if name == "full_pipeline" or name.startswith(("scripts.yolo11", "scripts.yolo26")):
                del sys.modules[name]
        yield importlib.import_module(module_name)


class FakeConfidences(np.ndarray):
    """NumPy array with the few torch tensor methods the scripts call."""

    def max(self):
        value = float(np.max(np.asarray(self)))
        tensor = types.SimpleNamespace(numpy=lambda: value)
        return types.SimpleNamespace(cpu=lambda: tensor)


class FakeBoxes:
    def __init__(self, confidences):
        self.conf = np.array(confidences, dtype=float).view(FakeConfidences)

    def __len__(self):
        return len(self.conf)


class FakeDetector:
    """Reads the score from the file name and applies YOLO's 0.25 default cutoff."""

    def __init__(self, weights):
        pass

    def __call__(self, path, conf=0.25, **kwargs):
        score = float(os.path.splitext(os.path.basename(path))[0].split("_")[1])
        return [types.SimpleNamespace(boxes=FakeBoxes([score] if score >= conf else []))]


class TestImageLevelCalibration(unittest.TestCase):
    def test_threshold_below_yolo_default_is_found(self):
        # Fractures score 0.18 or more and normals 0.115 or less, so the best
        # threshold lies between them, below YOLO's default cutoff.
        images = {"f1_0.18": True, "f2_0.60": True, "n1_0.115": False, "n2_0.08": False}
        for package in MODEL_PACKAGES:
            with self.subTest(package=package), tempfile.TemporaryDirectory() as root:
                for split in ("val", "test"):
                    img_dir = os.path.join(root, "images", split)
                    lbl_dir = os.path.join(root, "labels", split)
                    os.makedirs(img_dir)
                    os.makedirs(lbl_dir)
                    for stem, fractured in images.items():
                        open(os.path.join(img_dir, stem + ".png"), "w").close()
                        with open(os.path.join(lbl_dir, stem + ".txt"), "w") as f:
                            f.write("0 0.5 0.5 0.1 0.1\n" if fractured else "")

                with import_with_fakes(f"scripts.{package}.evaluate", FakeDetector) as module:
                    val, test = module.compute_image_level(
                        data_base=root,
                        output_dir=os.path.join(root, "metrics"),
                        logger=logging.getLogger("test"),
                    )
                self.assertGreater(val["threshold"], 0.115)
                self.assertLessEqual(val["threshold"], 0.18)
                self.assertEqual((test["fn"], test["fp"]), (0, 0))


def out_of_memory_model(attempts, fits_at=None):
    """Build a fake YOLO class that runs out of memory above batch size fits_at."""

    class FakeTrainer:
        def __init__(self, weights):
            pass

        def train(self, **kwargs):
            attempts.append(kwargs["batch"])
            if fits_at is None or kwargs["batch"] > fits_at:
                raise FakeOutOfMemoryError("out of memory")
            return "trained"

    return FakeTrainer


class TestBatchSizeFallback(unittest.TestCase):
    TRAINERS = (
        ("full_pipeline", "train_model"),
        ("scripts.yolo11.train", "train"),
        ("scripts.yolo26.train", "train"),
    )

    def run_training(self, module_name, function_name, batch_size, fits_at=None):
        attempts = []
        logger = logging.getLogger("test")
        with import_with_fakes(module_name, out_of_memory_model(attempts, fits_at)) as module:
            try:
                result = getattr(module, function_name)(batch_size=batch_size, logger=logger)
            except FakeOutOfMemoryError:
                result = "out of memory"
        return attempts, result

    def test_error_is_raised_when_no_batch_size_fits(self):
        expected = {8: [8, 4, 2], 4: [4, 2], 3: [3, 2], 2: [2], 1: [1]}
        for module_name, function_name in self.TRAINERS:
            for batch_size, attempts in expected.items():
                with self.subTest(module=module_name, batch_size=batch_size):
                    self.assertEqual(
                        self.run_training(module_name, function_name, batch_size),
                        (attempts, "out of memory"),
                    )

    def test_falls_back_to_a_batch_size_that_fits(self):
        for module_name, function_name in self.TRAINERS:
            with self.subTest(module=module_name):
                self.assertEqual(
                    self.run_training(module_name, function_name, 8, fits_at=4),
                    ([8, 4], "trained"),
                )


if __name__ == "__main__":
    unittest.main()
