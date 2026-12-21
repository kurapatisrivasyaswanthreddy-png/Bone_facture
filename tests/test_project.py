"""Automated unit and integrity tests for the FracAtlas Bone Fracture Detection project."""

import csv
import os
import py_compile
import unittest
import yaml

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


class TestProjectIntegrity(unittest.TestCase):
    """Validate source syntax, dataset configuration, metrics CSVs, and model weights."""

    def test_python_files_compile(self):
        py_files = [
            os.path.join(REPO_ROOT, "full_pipeline.py"),
            os.path.join(REPO_ROOT, "predict.py"),
            os.path.join(REPO_ROOT, "scripts", "train_yolo11.py"),
            os.path.join(REPO_ROOT, "scripts", "train_yolo26.py"),
            os.path.join(REPO_ROOT, "scripts", "generate_plots.py"),
            os.path.join(REPO_ROOT, "scripts", "utils.py"),
            os.path.join(REPO_ROOT, "scripts", "yolo11", "train.py"),
            os.path.join(REPO_ROOT, "scripts", "yolo11", "evaluate.py"),
            os.path.join(REPO_ROOT, "scripts", "yolo11", "visualize.py"),
            os.path.join(REPO_ROOT, "scripts", "yolo26", "train.py"),
            os.path.join(REPO_ROOT, "scripts", "yolo26", "evaluate.py"),
            os.path.join(REPO_ROOT, "scripts", "yolo26", "visualize.py"),
        ]
        for path in py_files:
            self.assertTrue(os.path.exists(path), f"Missing Python file: {path}")
            py_compile.compile(path, doraise=True)

    def test_data_yaml_schema(self):
        yaml_path = os.path.join(REPO_ROOT, "data", "prepared", "fracatlas_yolo", "data.yaml")
        self.assertTrue(os.path.exists(yaml_path), "data.yaml not found")
        with open(yaml_path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
        self.assertEqual(cfg["nc"], 1)
        self.assertEqual(cfg["names"][0], "fracture")
        for key in ("path", "train", "val", "test"):
            self.assertIn(key, cfg)

    def test_comparison_metrics_csvs(self):
        expected_files = [
            os.path.join(REPO_ROOT, "comparision", "metrics", "model_comparison.csv"),
            os.path.join(REPO_ROOT, "comparision", "metrics", "test_comparison.csv"),
            os.path.join(REPO_ROOT, "comparision", "metrics", "validation_comparison.csv"),
        ]
        for csv_path in expected_files:
            self.assertTrue(os.path.exists(csv_path), f"Missing metrics CSV: {csv_path}")
            with open(csv_path, "r", encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 2, f"Expected 2 model rows in {csv_path}")
            models = {r["model"] for r in rows}
            self.assertEqual(models, {"YOLO11n", "YOLO26n"})

    def test_results_metrics_ranges(self):
        for folder in ("yolov11 results", "yolov26n results"):
            fm_path = os.path.join(REPO_ROOT, folder, "metrics", "final_metrics.csv")
            self.assertTrue(os.path.exists(fm_path), f"Missing {fm_path}")
            with open(fm_path, "r", encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 2)
            for row in rows:
                for metric in ("precision", "recall", "mAP50", "mAP50_95"):
                    val = float(row[metric])
                    self.assertGreaterEqual(val, 0.0)
                    self.assertLessEqual(val, 1.0)

    def test_model_weights_present(self):
        weights = [
            os.path.join(REPO_ROOT, "models", "yolo11n_best.pt"),
            os.path.join(REPO_ROOT, "models", "yolo26n_best.pt"),
            os.path.join(REPO_ROOT, "yolov11 results", "weights", "best.pt"),
            os.path.join(REPO_ROOT, "yolov26n results", "weights", "best.pt"),
        ]
        for w in weights:
            self.assertTrue(os.path.exists(w), f"Missing model weights: {w}")
            self.assertGreater(os.path.getsize(w), 1_000_000, f"Weights file too small: {w}")


if __name__ == "__main__":
    unittest.main()
