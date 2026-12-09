"""Unit tests for pure-Python CLI/configuration helpers in predict.py."""

import os
import tempfile
import unittest

from predict import (
    DEFAULT_THRESHOLDS,
    MODEL_WEIGHTS,
    build_parser,
    resolve_model_config,
    validate_image_path,
)


class TestPredictCLI(unittest.TestCase):
    """Test model resolution, threshold validation, and image path checks."""

    def test_resolve_model_defaults(self):
        weights, conf = resolve_model_config("yolo26n")
        self.assertEqual(weights, MODEL_WEIGHTS["yolo26n"])
        self.assertEqual(conf, DEFAULT_THRESHOLDS["yolo26n"])

        weights11, conf11 = resolve_model_config("yolo11n")
        self.assertEqual(weights11, MODEL_WEIGHTS["yolo11n"])
        self.assertEqual(conf11, DEFAULT_THRESHOLDS["yolo11n"])

    def test_resolve_model_invalid_inputs(self):
        with self.assertRaises(ValueError):
            resolve_model_config("unknown_model")
        with self.assertRaises(ValueError):
            resolve_model_config("yolo26n", conf_override=0.0)
        with self.assertRaises(ValueError):
            resolve_model_config("yolo26n", conf_override=1.5)

    def test_validate_image_path(self):
        with self.assertRaises(FileNotFoundError):
            validate_image_path("nonexistent_xray.png")

        with tempfile.NamedTemporaryFile(suffix=".txt", delete=False) as tmp:
            tmp_path = tmp.name
        try:
            with self.assertRaises(ValueError):
                validate_image_path(tmp_path)
        finally:
            os.remove(tmp_path)

        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp_img:
            img_path = tmp_img.name
        try:
            self.assertEqual(validate_image_path(img_path), os.path.abspath(img_path))
        finally:
            os.remove(img_path)

    def test_build_parser_parses_args(self):
        parser = build_parser()
        args = parser.parse_args(["--image", "sample.png", "--model", "yolo11n", "--json"])
        self.assertEqual(args.image, "sample.png")
        self.assertEqual(args.model, "yolo11n")
        self.assertTrue(args.json)


if __name__ == "__main__":
    unittest.main()
