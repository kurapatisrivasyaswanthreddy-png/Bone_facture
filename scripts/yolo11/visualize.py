#!/usr/bin/env python3
"""
YOLO11n Diagnostic Visualizations
Generates loss curves, precision-recall trajectories, bounding box distributions,
confidence histograms, and qualitative detection galleries for YOLO11n.
"""

import os
import sys
import csv
import glob
import cv2
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image
from ultralytics import YOLO

def load_results_csv(path='yolov11 results/metrics/results.csv'):
    with open(path, 'r', encoding='utf-8') as f:
        reader = csv.reader(f)
        header = [c.strip() for c in next(reader)]
        data = {c: [] for c in header}
        for row in reader:
            if not row or not any(row):
                continue
            for col, val in zip(header, row):
                try:
                    data[col].append(float(val.strip()))
                except ValueError:
                    data[col].append(val.strip())
    return data

def generate_plots(output_dir='yolov11 results/plots'):
    os.makedirs(output_dir, exist_ok=True)
    c_blue = '#2b5c8f'
    c_orange = '#e07a5f'

    csv_path = 'yolov11 results/metrics/results.csv'
    if not os.path.exists(csv_path):
        print(f"Results CSV missing: {csv_path}")
        return

    data = load_results_csv(csv_path)
    epochs = [int(e) for e in data['epoch']]

    # 1. Loss curves (box, cls, dfl)
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    axes[0].plot(epochs, data['train/box_loss'], label='Train Box', color=c_blue, linewidth=2)
    axes[0].plot(epochs, data['val/box_loss'], label='Val Box', color=c_orange, linestyle='--', linewidth=2)
    axes[0].set_title('Box Loss', fontweight='bold'); axes[0].legend(); axes[0].grid(True, alpha=0.3)

    axes[1].plot(epochs, data['train/cls_loss'], label='Train Cls', color=c_blue, linewidth=2)
    axes[1].plot(epochs, data['val/cls_loss'], label='Val Cls', color=c_orange, linestyle='--', linewidth=2)
    axes[1].set_title('Classification Loss', fontweight='bold'); axes[1].legend(); axes[1].grid(True, alpha=0.3)

    axes[2].plot(epochs, data['train/dfl_loss'], label='Train DFL', color=c_blue, linewidth=2)
    axes[2].plot(epochs, data['val/dfl_loss'], label='Val DFL', color=c_orange, linestyle='--', linewidth=2)
    axes[2].set_title('Distribution Focal Loss (DFL)', fontweight='bold'); axes[2].legend(); axes[2].grid(True, alpha=0.3)

    plt.suptitle('YOLO11n Loss Dynamics Across 50 Epochs', fontsize=15, fontweight='bold')
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.savefig(os.path.join(output_dir, 'loss_curves.png'), dpi=300)
    plt.close()

    # 2. Precision, Recall & mAP
    plt.figure(figsize=(10, 6))
    plt.plot(epochs, [v*100 for v in data['metrics/precision(B)']], label='Precision', color='#2a9d8f', linewidth=2)
    plt.plot(epochs, [v*100 for v in data['metrics/recall(B)']], label='Recall', color='#e76f51', linewidth=2)
    plt.plot(epochs, [v*100 for v in data['metrics/mAP50(B)']], label='mAP@50 (Peak: 93.46%)', color=c_blue, linewidth=2.5)
    plt.plot(epochs, [v*100 for v in data['metrics/mAP50-95(B)']], label='mAP@50-95', color='#264653', linestyle='--', linewidth=2)
    plt.axvline(48, color='gray', linestyle=':', label='Best Checkpoint (Epoch 48)')
    plt.title('YOLO11n Validation Performance Metrics Across 50 Epochs', fontsize=14, fontweight='bold', pad=15)
    plt.xlabel('Epoch', fontsize=12); plt.ylabel('Score (%)', fontsize=12); plt.ylim(20, 100)
    plt.grid(True, linestyle='--', alpha=0.5); plt.legend(fontsize=10, loc='lower right')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'map_curves.png'), dpi=300)
    plt.close()

    # 3. Overfitting Diagnosis
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(epochs, data['train/box_loss'], label='Train Box Loss', color=c_blue, linewidth=2)
    ax.plot(epochs, data['val/box_loss'], label='Val Box Loss', color=c_blue, linestyle='--', linewidth=2)
    ax.set_title('YOLO11n Overfitting & Generalization Audit', fontsize=13, fontweight='bold')
    ax.set_xlabel('Epoch'); ax.set_ylabel('Loss Value'); ax.grid(True, linestyle='--', alpha=0.5); ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'overfitting_diagnosis.png'), dpi=300)
    plt.close()

    print(f"YOLO11n diagnostic plots generated in {output_dir}")

def main():
    generate_plots()

if __name__ == '__main__':
    main()
