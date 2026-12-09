"""Unit tests for pure-Python utilities in scripts/utils.py."""

import os
import unittest
import numpy as np

from scripts.utils import (
    calibrate_optimal_threshold,
    check_overfitting_from_rows,
    compute_binary_classification_metrics,
    evaluate_threshold_sweep,
    load_results_csv,
)

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


class TestUtils(unittest.TestCase):
    """Test CSV parsing, overfitting diagnostics, and threshold calibration."""

    def test_load_results_csv_real_files(self):
        for folder in ("yolov11 results", "yolov26n results"):
            csv_path = os.path.join(REPO_ROOT, folder, "metrics", "results.csv")
            headers, rows = load_results_csv(csv_path)
            self.assertIn("epoch", headers)
            self.assertIn("metrics/mAP50(B)", headers)
            self.assertEqual(len(rows), 50)
            overfitting, _ = check_overfitting_from_rows(rows)
            self.assertFalse(overfitting)

    def test_load_results_csv_missing_file(self):
        with self.assertRaises(FileNotFoundError):
            load_results_csv(os.path.join(REPO_ROOT, "nonexistent_results.csv"))

    def test_check_overfitting_insufficient_epochs(self):
        overfitting, reason = check_overfitting_from_rows([{"epoch": 1}] * 3)
        self.assertFalse(overfitting)
        self.assertEqual(reason, "Insufficient epochs")

    def test_check_overfitting_detects_divergence(self):
        rows = [
            {"train/box_loss": 1.0 - 0.1 * i, "val/box_loss": 0.5 + 0.1 * i, "metrics/mAP50(B)": 0.9 - 0.05 * i}
            for i in range(6)
        ]
        rows[0]["metrics/mAP50(B)"] = 0.95
        overfitting, _ = check_overfitting_from_rows(rows, min_consecutive=4)
        self.assertTrue(overfitting)

    def test_calibrate_and_compute_metrics(self):
        y_true = np.array([1, 1, 0, 0])
        confs = np.array([0.85, 0.45, 0.20, 0.05])
        tau, val_metrics = calibrate_optimal_threshold(y_true, confs)
        self.assertGreaterEqual(tau, 0.21)
        self.assertLessEqual(tau, 0.45)
        self.assertAlmostEqual(val_metrics["accuracy"], 1.0)
        self.assertAlmostEqual(val_metrics["f1_score"], 1.0)

        test_metrics = compute_binary_classification_metrics(
            y_true=np.array([1, 0, 1, 0]),
            confidences=np.array([0.9, 0.1, 0.1, 0.8]),
            threshold=0.5,
            split_name="test",
        )
        self.assertEqual(test_metrics["tp"], 1)
        self.assertEqual(test_metrics["tn"], 1)
        self.assertEqual(test_metrics["fp"], 1)
        self.assertEqual(test_metrics["fn"], 1)
        self.assertAlmostEqual(test_metrics["accuracy"], 0.5)

    def test_compute_metrics_empty_raises(self):
        with self.assertRaises(ValueError):
            compute_binary_classification_metrics(np.array([]), np.array([]), 0.5, "test")

    def test_evaluate_threshold_sweep_monotonic_sensitivity(self):
        y_true = np.array([1, 1, 0, 0])
        confs = np.array([0.8, 0.4, 0.3, 0.1])
        sweep = evaluate_threshold_sweep(y_true, confs, thresholds=[0.1, 0.5, 0.9], split_name="test")
        self.assertEqual(len(sweep), 3)
        recalls = [m["recall"] for m in sweep]
        self.assertEqual(recalls, [1.0, 0.5, 0.0])


if __name__ == "__main__":
    unittest.main()
