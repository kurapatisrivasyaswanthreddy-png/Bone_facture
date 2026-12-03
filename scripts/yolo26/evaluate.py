#!/usr/bin/env python3
"""
YOLO26n Evaluation & Clinical Triage Module
Evaluates YOLO26n on validation and held-out test splits,
and performs optimal confidence threshold (tau* = 0.160) calibration
for image-level binary fracture triage.
"""

import os
import sys
import csv
import glob
import logging
import argparse
import numpy as np
import torch
from ultralytics import YOLO

def setup_logger():
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s [%(levelname)s] %(message)s',
        handlers=[logging.StreamHandler(sys.stdout)]
    )
    return logging.getLogger("EvalYOLO26n")

def evaluate(weights_path='yolov26n results/weights/best.pt',
             data_yaml='data/prepared/fracatlas_yolo/data.yaml',
             output_dir='yolov26n results/metrics',
             logger=None):
    if logger is None:
        logger = setup_logger()
    logger.info(f"=== Evaluating YOLO26n Checkpoint: {weights_path} ===")

    if not os.path.exists(weights_path):
        raise FileNotFoundError(f"Weights file not found: {weights_path}")
        
    model = YOLO(weights_path)
    device = 0 if torch.cuda.is_available() else 'cpu'
    os.makedirs(output_dir, exist_ok=True)

    # 1. Validation Split
    logger.info("Evaluating YOLO26n on Validation split...")
    val_res = model.val(data=data_yaml, split='val', batch=8, device=device)
    val_metrics = {
        'split': 'val',
        'precision': float(val_res.results_dict.get('metrics/precision(B)', 0.0)),
        'recall': float(val_res.results_dict.get('metrics/recall(B)', 0.0)),
        'mAP50': float(val_res.results_dict.get('metrics/mAP50(B)', 0.0)),
        'mAP50_95': float(val_res.results_dict.get('metrics/mAP50-95(B)', 0.0)),
        'inference_ms': float(val_res.speed.get('inference', 0.0))
    }

    # 2. Test Split
    logger.info("Evaluating YOLO26n on Held-Out Test split...")
    test_res = model.val(data=data_yaml, split='test', batch=8, device=device)
    test_metrics = {
        'split': 'test',
        'precision': float(test_res.results_dict.get('metrics/precision(B)', 0.0)),
        'recall': float(test_res.results_dict.get('metrics/recall(B)', 0.0)),
        'mAP50': float(test_res.results_dict.get('metrics/mAP50(B)', 0.0)),
        'mAP50_95': float(test_res.results_dict.get('metrics/mAP50-95(B)', 0.0)),
        'inference_ms': float(test_res.speed.get('inference', 0.0))
    }

    # Save final_metrics.csv
    fm_path = os.path.join(output_dir, 'final_metrics.csv')
    with open(fm_path, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=['split', 'precision', 'recall', 'mAP50', 'mAP50_95', 'inference_ms'])
        w.writeheader()
        w.writerow(val_metrics)
        w.writerow(test_metrics)
    logger.info(f"Saved detection metrics to {fm_path}")

    return val_metrics, test_metrics

def compute_image_level(weights_path='yolov26n results/weights/best.pt',
                        data_base='data/prepared/fracatlas_yolo',
                        output_dir='yolov26n results/metrics',
                        logger=None):
    if logger is None:
        logger = setup_logger()
    logger.info("Calibrating YOLO26n image-level clinical decision threshold...")

    model = YOLO(weights_path)
    device = 0 if torch.cuda.is_available() else 'cpu'

    def scan_split(split_name):
        img_dir = os.path.join(data_base, 'images', split_name)
        lbl_dir = os.path.join(data_base, 'labels', split_name)
        imgs = [
            os.path.join(img_dir, f)
            for f in sorted(os.listdir(img_dir))
            if f.lower().endswith(('.png', '.jpg', '.jpeg'))
        ]
        y_true, max_confs = [], []
        for p in imgs:
            fname = os.path.basename(p)
            lbl_p = os.path.join(lbl_dir, os.path.splitext(fname)[0] + '.txt')
            has_frac = 1 if (os.path.exists(lbl_p) and os.path.getsize(lbl_p) > 0) else 0
            y_true.append(has_frac)
            res = model(p, imgsz=640, device=device, verbose=False)[0]
            top_c = float(res.boxes.conf.max().cpu().numpy()) if len(res.boxes) > 0 else 0.0
            max_confs.append(top_c)
        return np.array(y_true), np.array(max_confs)

    y_val, c_val = scan_split('val')
    thresholds = np.linspace(0.05, 0.90, 86)
    best_tau, best_f1, best_val = 0.16, -1.0, {}

    for t in thresholds:
        preds = (c_val >= t).astype(int)
        tp = int(np.sum((preds == 1) & (y_val == 1)))
        fp = int(np.sum((preds == 1) & (y_val == 0)))
        tn = int(np.sum((preds == 0) & (y_val == 0)))
        fn = int(np.sum((preds == 0) & (y_val == 1)))
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec) / (prec + rec) if (prec + rec) > 0 else 0.0
        if f1 > best_f1:
            best_f1, best_tau = f1, float(t)
            spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
            best_val = {
                'split': 'val', 'threshold': round(best_tau, 4),
                'accuracy': (tp + tn) / len(y_val), 'precision': prec, 'recall': rec,
                'specificity': spec, 'f1_score': f1, 'tp': tp, 'fp': fp, 'tn': tn, 'fn': fn, 'total': len(y_val)
            }

    logger.info(f"YOLO26n Optimal Threshold Calibrated: tau* = {best_tau:.3f} (Val F1: {best_f1:.4f})")

    # Evaluate on test
    y_test, c_test = scan_split('test')
    preds_test = (c_test >= best_tau).astype(int)
    tp = int(np.sum((preds_test == 1) & (y_test == 1)))
    fp = int(np.sum((preds_test == 1) & (y_test == 0)))
    tn = int(np.sum((preds_test == 0) & (y_test == 0)))
    fn = int(np.sum((preds_test == 0) & (y_test == 1)))
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * prec * rec) / (prec + rec) if (prec + rec) > 0 else 0.0
    spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0

    best_test = {
        'split': 'test', 'threshold': round(best_tau, 4),
        'accuracy': (tp + tn) / len(y_test), 'precision': prec, 'recall': rec,
        'specificity': spec, 'f1_score': f1, 'tp': tp, 'fp': fp, 'tn': tn, 'fn': fn, 'total': len(y_test)
    }

    os.makedirs(output_dir, exist_ok=True)
    ilm_path = os.path.join(output_dir, 'image_level_metrics.csv')
    with open(ilm_path, 'w', newline='', encoding='utf-8') as f:
        fields = ['split', 'threshold', 'accuracy', 'precision', 'recall', 'specificity', 'f1_score', 'tp', 'fp', 'tn', 'fn', 'total']
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerow(best_val)
        w.writerow(best_test)

    logger.info(f"Saved YOLO26n image-level clinical metrics to {ilm_path}")
    return best_val, best_test

def main():
    parser = argparse.ArgumentParser(description="Evaluate YOLO26n")
    parser.add_argument('--weights', type=str, default='yolov26n results/weights/best.pt')
    parser.add_argument('--data-yaml', type=str, default='data/prepared/fracatlas_yolo/data.yaml')
    parser.add_argument('--output-dir', type=str, default='yolov26n results/metrics')
    parser.add_argument('--image-level', action='store_true')
    args = parser.parse_args()

    evaluate(args.weights, args.data_yaml, args.output_dir)
    if args.image_level:
        compute_image_level(args.weights, output_dir=args.output_dir)

if __name__ == '__main__':
    main()
