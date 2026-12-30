"""Shared pure-Python and NumPy utilities for FracAtlas training, evaluation, and diagnostics.

This module intentionally avoids heavyweight ML imports (such as PyTorch or Ultralytics)
so that CSV parsing, overfitting diagnostics, and clinical triage threshold calibration
can be unit-tested and reused across environments.
"""

import csv
import os
from typing import Dict, List, Sequence, Tuple, Union

import numpy as np

# Lowest score kept when collecting predictions for threshold calibration. YOLO
# drops everything under 0.25 by default, which would hide lower optimal thresholds.
CALIBRATION_MIN_CONF = 0.01


def load_results_csv(csv_path: str) -> Tuple[List[str], List[Dict[str, Union[float, str]]]]:
    """Load a YOLO results.csv file into (headers, row_dicts)."""
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Results CSV not found: {csv_path}")

    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.reader(f)
        headers = [h.strip() for h in next(reader)]
        rows: List[Dict[str, Union[float, str]]] = []
        for row in reader:
            if not row or not any(field.strip() for field in row):
                continue
            row_dict: Dict[str, Union[float, str]] = {}
            for h, val in zip(headers, row):
                val_s = val.strip()
                try:
                    row_dict[h] = float(val_s)
                except ValueError:
                    row_dict[h] = val_s
            rows.append(row_dict)
    return headers, rows


def check_overfitting_from_rows(
    rows: Sequence[Dict[str, Union[float, str]]], min_consecutive: int = 4
) -> Tuple[bool, str]:
    """Detect sustained overfitting from parsed training/validation metric rows."""
    if len(rows) < 5:
        return False, "Insufficient epochs"

    val_box_losses = [float(r["val/box_loss"]) for r in rows if "val/box_loss" in r]
    val_map50 = [float(r["metrics/mAP50(B)"]) for r in rows if "metrics/mAP50(B)" in r]
    train_box_losses = [float(r["train/box_loss"]) for r in rows if "train/box_loss" in r]

    n = min(len(val_box_losses), len(val_map50), len(train_box_losses))
    if n < 5:
        return False, "Insufficient metric columns"

    overfitting_detected = False
    consecutive_increases = 0
    for i in range(1, n):
        if (val_box_losses[i] > val_box_losses[i - 1]) and (
            train_box_losses[i] < train_box_losses[i - 1]
        ):
            consecutive_increases += 1
            if consecutive_increases >= min_consecutive:
                best_map_prior = max(val_map50[:i])
                if val_map50[i] < best_map_prior * 0.98:
                    overfitting_detected = True
                    break
        else:
            consecutive_increases = 0

    reason = (
        f"Consecutive loss increase count: {consecutive_increases}. "
        f"Overfitting: {overfitting_detected}"
    )
    return overfitting_detected, reason


def compute_binary_classification_metrics(
    y_true: np.ndarray,
    confidences: np.ndarray,
    threshold: float,
    split_name: str,
) -> Dict[str, Union[str, float, int]]:
    """Compute image-level binary fracture classification metrics at a given threshold."""
    y_true_arr = np.asarray(y_true, dtype=int)
    conf_arr = np.asarray(confidences, dtype=float)
    total = int(len(y_true_arr))
    if total == 0:
        raise ValueError("y_true must contain at least one sample")
    if len(conf_arr) != total:
        raise ValueError("y_true and confidences must have the same length")

    preds = (conf_arr >= threshold).astype(int)
    tp = int(np.sum((preds == 1) & (y_true_arr == 1)))
    fp = int(np.sum((preds == 1) & (y_true_arr == 0)))
    tn = int(np.sum((preds == 0) & (y_true_arr == 0)))
    fn = int(np.sum((preds == 0) & (y_true_arr == 1)))

    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    f1 = (2 * prec * rec) / (prec + rec) if (prec + rec) > 0 else 0.0

    return {
        "split": split_name,
        "threshold": round(float(threshold), 4),
        "accuracy": (tp + tn) / total,
        "precision": prec,
        "recall": rec,
        "specificity": spec,
        "f1_score": f1,
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "total": total,
    }


def evaluate_threshold_sweep(
    y_true: np.ndarray,
    confidences: np.ndarray,
    thresholds: Sequence[float] = (),
    split_name: str = "val",
) -> List[Dict[str, Union[str, float, int]]]:
    """Evaluate precision, sensitivity (recall), specificity, and F1 across thresholds."""
    sweep_thresholds = (
        list(thresholds) if len(thresholds) > 0 else np.linspace(0.05, 0.90, 86).tolist()
    )
    return [
        compute_binary_classification_metrics(
            y_true=y_true, confidences=confidences, threshold=float(t), split_name=split_name
        )
        for t in sweep_thresholds
    ]


def calibrate_optimal_threshold(
    y_true: np.ndarray,
    confidences: np.ndarray,
    start: float = 0.05,
    stop: float = 0.90,
    num: int = 86,
) -> Tuple[float, Dict[str, Union[str, float, int]]]:
    """Sweep thresholds on validation predictions and return (tau*, metrics) maximizing F1."""
    thresholds = np.linspace(start, stop, num).tolist()
    sweep = evaluate_threshold_sweep(
        y_true=y_true, confidences=confidences, thresholds=thresholds, split_name="val"
    )
    best_metrics = max(sweep, key=lambda m: float(m["f1_score"]))
    return float(best_metrics["threshold"]), best_metrics
