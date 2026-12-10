#!/usr/bin/env python3
"""
Generate comprehensive individual diagnostic plots for YOLO11n and YOLO26n.
Each model gets its own full plot suite in its own results folder.
Cross-model comparison plots go ONLY to comparision/plots/.
"""

import os
import sys
import csv
import glob
import shutil
import cv2
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
from matplotlib.ticker import MaxNLocator
from PIL import Image
import torch
from ultralytics import YOLO

# ─────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────

def load_csv(path):
    with open(path, 'r', encoding='utf-8') as f:
        reader = csv.reader(f)
        header = [c.strip() for c in next(reader)]
        data = {c: [] for c in header}
        for row in reader:
            if not row or not any(r.strip() for r in row):
                continue
            for col, val in zip(header, row):
                try:
                    data[col].append(float(val.strip()))
                except ValueError:
                    data[col].append(val.strip())
    return data

def save(fig, path, dpi=300):
    fig.savefig(path, dpi=dpi, bbox_inches='tight')
    plt.close(fig)
    print(f"  Saved: {os.path.basename(path)}")

def label_bars(ax, rects, fmt="{:.2f}%", fontsize=9):
    for r in rects:
        h = r.get_height()
        ax.annotate(fmt.format(h), xy=(r.get_x() + r.get_width()/2, h),
                    xytext=(0, 3), textcoords="offset points",
                    ha='center', va='bottom', fontsize=fontsize, fontweight='bold')

# ─────────────────────────────────────────────
# DATA SOURCES
# ─────────────────────────────────────────────

class ModelData:
    def __init__(self, name, results_dir, color, aux_loss_key):
        self.name = name
        self.results_dir = results_dir
        self.plots_dir = os.path.join(results_dir, 'plots')
        self.metrics_dir = os.path.join(results_dir, 'metrics')
        self.color = color
        self.aux_loss_key = aux_loss_key  # 'train/dfl_loss' or 'train/l1_loss'
        self.val_aux_key = aux_loss_key.replace('train/', 'val/')
        self.color_light = color + '55'

        csv_path = os.path.join(self.metrics_dir, 'results.csv')
        self.csv = load_csv(csv_path)
        self.epochs = [int(e) for e in self.csv['epoch']]

        fm = load_csv(os.path.join(self.metrics_dir, 'final_metrics.csv'))
        self.val_metrics = {fm['split'][i]: {
            'precision': fm['precision'][i],
            'recall': fm['recall'][i],
            'mAP50': fm['mAP50'][i],
            'mAP50_95': fm['mAP50_95'][i],
            'inference_ms': fm['inference_ms'][i]
        } for i in range(len(fm['split']))}

        ilm = load_csv(os.path.join(self.metrics_dir, 'image_level_metrics.csv'))
        self.image_metrics = {ilm['split'][i]: {k: ilm[k][i] for k in ilm if k != 'split'} for i in range(len(ilm['split']))}

        os.makedirs(self.plots_dir, exist_ok=True)

# Colours per model
Y11 = ModelData(
    name='YOLO11n',
    results_dir='yolov11 results',
    color='#2b5c8f',
    aux_loss_key='train/dfl_loss'
)
Y26 = ModelData(
    name='YOLO26n',
    results_dir='yolov26n results',
    color='#c0392b',
    aux_loss_key='train/l1_loss'
)

# ─────────────────────────────────────────────
# INDIVIDUAL PLOTS  (one model at a time)
# ─────────────────────────────────────────────

def individual_plots(m: ModelData):
    """Generate ~15 detailed individual plots for a single model."""
    od = m.plots_dir
    c  = m.color
    ep = m.epochs

    # ── 1. Training vs Validation Loss (3 sub-plots) ──────────────────────
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    loss_pairs = [
        ('train/box_loss', 'val/box_loss', 'Box Loss'),
        ('train/cls_loss', 'val/cls_loss', 'Classification Loss'),
        (m.aux_loss_key,   m.val_aux_key,  f'Regression Loss ({m.aux_loss_key.split("/")[1].upper()})'),
    ]
    for ax, (tk, vk, title) in zip(axes, loss_pairs):
        ax.plot(ep, m.csv[tk], color=c,      linewidth=2, label='Train')
        ax.plot(ep, m.csv[vk], color=c, linewidth=2, linestyle='--', alpha=0.7, label='Validation')
        ax.fill_between(ep, m.csv[tk], m.csv[vk], alpha=0.08, color=c)
        ax.set_title(title, fontsize=12, fontweight='bold')
        ax.set_xlabel('Epoch'); ax.set_ylabel('Loss')
        ax.legend(fontsize=10); ax.grid(True, linestyle='--', alpha=0.4)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=10))
    fig.suptitle(f'{m.name} — Training vs Validation Loss Curves (50 Epochs)', fontsize=15, fontweight='bold')
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    save(fig, f'{od}/loss_curves.png')

    # ── 2. All Metrics Per Epoch (precision, recall, mAP50, mAP50-95) ─────
    fig, ax = plt.subplots(figsize=(12, 6))
    metric_defs = [
        ('metrics/precision(B)', 'Precision', 'solid',  '#1a6faf'),
        ('metrics/recall(B)',    'Recall',    'dashed',  '#e07b39'),
        ('metrics/mAP50(B)',     'mAP@50',    'solid',   '#27ae60'),
        ('metrics/mAP50-95(B)', 'mAP@50-95', 'dotted',  '#8e44ad'),
    ]
    best_ep_idx = list(m.csv['metrics/mAP50(B)']).index(max(m.csv['metrics/mAP50(B)']))
    for key, label, ls, col in metric_defs:
        vals = [v * 100 for v in m.csv[key]]
        ax.plot(ep, vals, label=label, linewidth=2.5, linestyle=ls, color=col)
    ax.axvline(ep[best_ep_idx], color='gray', linewidth=1.5, linestyle=':', label=f'Best Epoch ({ep[best_ep_idx]})')
    ax.set_title(f'{m.name} — Validation Metrics Across 50 Epochs', fontsize=14, fontweight='bold', pad=15)
    ax.set_xlabel('Epoch', fontsize=12); ax.set_ylabel('Score (%)', fontsize=12)
    ax.set_ylim(30, 100); ax.grid(True, linestyle='--', alpha=0.4)
    ax.legend(fontsize=11, loc='lower right')
    ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=10))
    plt.tight_layout()
    save(fig, f'{od}/metric_curves.png')

    # ── 3. mAP@50 Epoch Curve with rolling average ────────────────────────
    fig, ax = plt.subplots(figsize=(12, 5))
    map50_raw = [v * 100 for v in m.csv['metrics/mAP50(B)']]
    window = 5
    map50_smooth = np.convolve(map50_raw, np.ones(window)/window, mode='same')
    ax.plot(ep, map50_raw,    color=c, linewidth=1.5, alpha=0.5, label='mAP@50 (raw)')
    ax.plot(ep, map50_smooth, color=c, linewidth=2.5, label=f'mAP@50 ({window}-epoch rolling avg)')
    ax.fill_between(ep, 0, map50_raw, alpha=0.06, color=c)
    ax.axvline(ep[best_ep_idx], color='gray', linestyle=':', linewidth=1.5,
               label=f'Best Checkpoint (Epoch {ep[best_ep_idx]}, mAP50={max(map50_raw):.2f}%)')
    ax.set_title(f'{m.name} — mAP@50 Convergence', fontsize=14, fontweight='bold', pad=15)
    ax.set_xlabel('Epoch', fontsize=12); ax.set_ylabel('mAP@50 (%)', fontsize=12)
    ax.set_ylim(40, 100); ax.grid(True, linestyle='--', alpha=0.4); ax.legend(fontsize=10)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=10))
    plt.tight_layout()
    save(fig, f'{od}/map50_curve.png')

    # ── 4. mAP@50-95 Epoch Curve ──────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(12, 5))
    map95_raw = [v * 100 for v in m.csv['metrics/mAP50-95(B)']]
    best_idx95 = map95_raw.index(max(map95_raw))
    ax.plot(ep, map95_raw, color=c, linewidth=2.5, label='mAP@50-95')
    ax.fill_between(ep, 0, map95_raw, alpha=0.08, color=c)
    ax.axvline(ep[best_idx95], color='gray', linestyle=':', linewidth=1.5,
               label=f'Best mAP@50-95 (Epoch {ep[best_idx95]}, {max(map95_raw):.2f}%)')
    ax.set_title(f'{m.name} — mAP@50-95 (Strict Localisation) Convergence', fontsize=14, fontweight='bold', pad=15)
    ax.set_xlabel('Epoch', fontsize=12); ax.set_ylabel('mAP@50-95 (%)', fontsize=12)
    ax.set_ylim(20, 65); ax.grid(True, linestyle='--', alpha=0.4); ax.legend(fontsize=10)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=10))
    plt.tight_layout()
    save(fig, f'{od}/map50_95_curve.png')

    # ── 5. Precision & Recall Side-by-Side ────────────────────────────────
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    prec_vals = [v * 100 for v in m.csv['metrics/precision(B)']]
    rec_vals  = [v * 100 for v in m.csv['metrics/recall(B)']]

    ax1.plot(ep, prec_vals, color='#1a6faf', linewidth=2.5, label='Precision')
    ax1.fill_between(ep, 60, prec_vals, alpha=0.1, color='#1a6faf')
    ax1.axhline(max(prec_vals), color='#1a6faf', linestyle=':', alpha=0.7,
                label=f'Peak: {max(prec_vals):.2f}% (Ep {prec_vals.index(max(prec_vals))+1})')
    ax1.set_title('Validation Precision', fontsize=12, fontweight='bold')
    ax1.set_xlabel('Epoch'); ax1.set_ylabel('Precision (%)'); ax1.set_ylim(60, 100)
    ax1.grid(True, linestyle='--', alpha=0.4); ax1.legend(fontsize=10)

    ax2.plot(ep, rec_vals, color='#e07b39', linewidth=2.5, label='Recall')
    ax2.fill_between(ep, 40, rec_vals, alpha=0.1, color='#e07b39')
    ax2.axhline(max(rec_vals), color='#e07b39', linestyle=':', alpha=0.7,
                label=f'Peak: {max(rec_vals):.2f}% (Ep {rec_vals.index(max(rec_vals))+1})')
    ax2.set_title('Validation Recall', fontsize=12, fontweight='bold')
    ax2.set_xlabel('Epoch'); ax2.set_ylabel('Recall (%)'); ax2.set_ylim(40, 95)
    ax2.grid(True, linestyle='--', alpha=0.4); ax2.legend(fontsize=10)

    fig.suptitle(f'{m.name} — Precision & Recall Over 50 Epochs', fontsize=14, fontweight='bold')
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    save(fig, f'{od}/precision_recall_curves.png')

    # ── 6. Learning Rate Schedule ─────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(ep, m.csv['lr/pg0'], color=c, linewidth=2.5, label='LR (backbone/pg0)')
    ax.plot(ep, m.csv['lr/pg1'], color=c, linewidth=2, linestyle='--', alpha=0.7, label='LR (pg1)')
    ax.plot(ep, m.csv['lr/pg2'], color=c, linewidth=1.5, linestyle=':', alpha=0.5, label='LR head (pg2)')
    ax.set_title(f'{m.name} — Learning Rate Schedule (Cosine Annealing + Warmup)', fontsize=13, fontweight='bold', pad=15)
    ax.set_xlabel('Epoch'); ax.set_ylabel('Learning Rate'); ax.set_yscale('log')
    ax.grid(True, linestyle='--', alpha=0.4); ax.legend(fontsize=10)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=10))
    plt.tight_layout()
    save(fig, f'{od}/learning_rate_curves.png')

    # ── 7. Overfitting Diagnosis (all 3 loss pairs) ───────────────────────
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    for ax, (tk, vk, title) in zip(axes, loss_pairs):
        train_v = m.csv[tk]
        val_v   = m.csv[vk]
        gap = [v - t for t, v in zip(train_v, val_v)]
        ax.plot(ep, train_v, color=c,      linewidth=2.5, label='Train')
        ax.plot(ep, val_v,   color='#e74c3c', linewidth=2.5, linestyle='--', label='Validation')
        ax2_twin = ax.twinx()
        ax2_twin.bar(ep, gap, color='#f0e68c', alpha=0.35, label='Val−Train gap')
        ax2_twin.set_ylabel('Gap (Val−Train)', fontsize=9, color='#b8860b')
        ax2_twin.tick_params(axis='y', labelcolor='#b8860b')
        ax.set_title(f'Overfitting — {title}', fontsize=11, fontweight='bold')
        ax.set_xlabel('Epoch'); ax.set_ylabel('Loss')
        ax.legend(fontsize=9, loc='upper right'); ax.grid(True, linestyle='--', alpha=0.3)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=8))
    fig.suptitle(f'{m.name} — Train vs Val Loss (Overfitting Diagnostic)', fontsize=14, fontweight='bold')
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    save(fig, f'{od}/overfitting_diagnosis.png')

    # ── 8. Training Dashboard (6-panel) ───────────────────────────────────
    fig = plt.figure(figsize=(18, 10))
    gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.35, wspace=0.3)

    for idx, (tk, vk, title) in enumerate(loss_pairs):
        ax = fig.add_subplot(gs[0, idx])
        ax.plot(ep, m.csv[tk], color=c, linewidth=2, label='Train')
        ax.plot(ep, m.csv[vk], color=c, linewidth=2, linestyle='--', alpha=0.7, label='Val')
        ax.set_title(title, fontweight='bold'); ax.legend(fontsize=9); ax.grid(True, alpha=0.3)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=8))

    ax4 = fig.add_subplot(gs[1, 0])
    ax4.plot(ep, [v*100 for v in m.csv['metrics/mAP50(B)']], color='#27ae60', linewidth=2.5, label='mAP@50')
    ax4.plot(ep, [v*100 for v in m.csv['metrics/mAP50-95(B)']], color='#8e44ad', linewidth=2, linestyle='--', label='mAP@50-95')
    ax4.axvline(ep[best_ep_idx], color='gray', linestyle=':', linewidth=1.2)
    ax4.set_title('mAP Convergence', fontweight='bold'); ax4.legend(fontsize=9); ax4.grid(True, alpha=0.3)

    ax5 = fig.add_subplot(gs[1, 1])
    ax5.plot(ep, [v*100 for v in m.csv['metrics/precision(B)']], color='#1a6faf', linewidth=2, label='Precision')
    ax5.plot(ep, [v*100 for v in m.csv['metrics/recall(B)']], color='#e07b39', linewidth=2, label='Recall')
    ax5.set_title('Precision & Recall', fontweight='bold'); ax5.legend(fontsize=9); ax5.grid(True, alpha=0.3)

    ax6 = fig.add_subplot(gs[1, 2])
    ax6.plot(ep, m.csv['lr/pg0'], color=c, linewidth=2)
    ax6.set_title('Learning Rate Schedule', fontweight='bold'); ax6.set_yscale('log'); ax6.grid(True, alpha=0.3)

    fig.suptitle(f'{m.name} — Comprehensive Training Dashboard (50 Epochs)', fontsize=16, fontweight='bold')
    save(fig, f'{od}/training_dashboard.png')

    # ── 9. Validation vs Test Bar Chart ───────────────────────────────────
    metrics = ['Precision', 'Recall', 'mAP@50', 'mAP@50-95']
    vm = m.val_metrics.get('val', {})
    tm = m.val_metrics.get('test', {})
    v_vals = [vm.get('precision',0)*100, vm.get('recall',0)*100, vm.get('mAP50',0)*100, vm.get('mAP50_95',0)*100]
    t_vals = [tm.get('precision',0)*100, tm.get('recall',0)*100, tm.get('mAP50',0)*100, tm.get('mAP50_95',0)*100]

    fig, ax = plt.subplots(figsize=(11, 6))
    x = np.arange(len(metrics)); width = 0.35
    r1 = ax.bar(x - width/2, v_vals, width, label='Validation (4,065 imgs)', color=c, edgecolor='black', linewidth=0.8)
    r2 = ax.bar(x + width/2, t_vals, width, label='Test — Held-Out (2,033 imgs)', color=c, edgecolor='black', linewidth=0.8, alpha=0.6, hatch='//')
    label_bars(ax, r1); label_bars(ax, r2)
    ax.set_title(f'{m.name} — Validation vs Held-Out Test Detection Metrics', fontsize=13, fontweight='bold', pad=15)
    ax.set_xticks(x); ax.set_xticklabels(metrics, fontsize=11, fontweight='bold')
    ax.set_ylabel('Score (%)'); ax.set_ylim(0, 105); ax.legend(fontsize=11); ax.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    save(fig, f'{od}/val_vs_test_metrics.png')

    # ── 10. Clinical Image-Level Metrics Bar Chart ─────────────────────────
    img_m = m.image_metrics.get('test', {})
    if img_m:
        cl_labels = ['Accuracy', 'Sensitivity\n(Recall)', 'Specificity', 'Precision', 'F1-Score']
        cl_vals   = [
            img_m.get('accuracy',0)*100,
            img_m.get('recall',0)*100,
            img_m.get('specificity',0)*100,
            img_m.get('precision',0)*100,
            img_m.get('f1_score',0)*100,
        ]
        cl_colors = ['#2980b9','#27ae60','#e74c3c','#f39c12','#8e44ad']
        fig, ax = plt.subplots(figsize=(12, 6))
        bars = ax.bar(cl_labels, cl_vals, color=cl_colors, edgecolor='black', linewidth=0.8, width=0.55)
        for bar, val in zip(bars, cl_vals):
            ax.annotate(f'{val:.2f}%', xy=(bar.get_x()+bar.get_width()/2, val),
                        xytext=(0, 4), textcoords='offset points',
                        ha='center', fontsize=11, fontweight='bold')
        tau = img_m.get('threshold', 'N/A')
        ax.set_title(f'{m.name} — Image-Level Clinical Triage Performance\n'
                     f'(Held-Out Test Set, τ* = {tau:.3f}, N = {int(img_m.get("total",0))})',
                     fontsize=13, fontweight='bold', pad=15)
        ax.set_ylabel('Score (%)'); ax.set_ylim(80, 102); ax.grid(axis='y', alpha=0.3)
        tp = int(img_m.get('tp',0)); fp = int(img_m.get('fp',0))
        tn = int(img_m.get('tn',0)); fn = int(img_m.get('fn',0))
        ax.text(0.98, 0.03, f'TP={tp}  FP={fp}  TN={tn}  FN={fn}',
                transform=ax.transAxes, ha='right', fontsize=10, color='#555')
        plt.tight_layout()
        save(fig, f'{od}/image_level_clinical_metrics.png')

    # ── 11. Confusion Matrix Visualisation ────────────────────────────────
    for cm_src, out_name in [
        ('confusion_matrix.png',            'confusion_matrix.png'),
        ('confusion_matrix_normalized.png', 'confusion_matrix_normalized.png'),
    ]:
        src = os.path.join(od, cm_src)
        if os.path.exists(src):
            img = Image.open(src)
            fig, ax = plt.subplots(figsize=(7, 6))
            ax.imshow(img); ax.axis('off')
            ax.set_title(f'{m.name} — {cm_src.replace(".png","").replace("_", " ").title()}',
                         fontsize=13, fontweight='bold')
            plt.tight_layout()
            save(fig, f'{od}/{out_name}')

    # ── 12. PR Curve + F1 Curve side-by-side ─────────────────────────────
    pr_src = os.path.join(od, 'PR_curve.png')
    f1_src = os.path.join(od, 'F1_curve.png')
    if os.path.exists(pr_src) and os.path.exists(f1_src):
        im_pr = Image.open(pr_src)
        im_f1 = Image.open(f1_src)
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
        ax1.imshow(im_pr); ax1.axis('off'); ax1.set_title('Precision-Recall Curve', fontsize=12, fontweight='bold')
        ax2.imshow(im_f1); ax2.axis('off'); ax2.set_title('F1-Score vs Confidence Threshold', fontsize=12, fontweight='bold')
        fig.suptitle(f'{m.name} — PR Curve & F1-Confidence Curve', fontsize=14, fontweight='bold')
        plt.tight_layout(rect=[0, 0.03, 1, 0.95])
        save(fig, f'{od}/pr_and_f1_curves.png')

    # ── 13. Epoch Performance Table Heatmap ───────────────────────────────
    key_epochs = [1, 5, 10, 15, 20, 25, 30, 35, 40, 45, 48, 50]
    key_epochs = [e for e in key_epochs if e in m.epochs]
    tbl_cols = ['mAP@50', 'mAP@50-95', 'Precision', 'Recall', 'Train Box Loss', 'Val Box Loss']
    tbl_data = []
    for ke in key_epochs:
        idx = m.epochs.index(ke)
        row_data = [
            m.csv['metrics/mAP50(B)'][idx]*100,
            m.csv['metrics/mAP50-95(B)'][idx]*100,
            m.csv['metrics/precision(B)'][idx]*100,
            m.csv['metrics/recall(B)'][idx]*100,
            m.csv['train/box_loss'][idx],
            m.csv['val/box_loss'][idx],
        ]
        tbl_data.append(row_data)
    tbl_arr = np.array(tbl_data)

    fig, ax = plt.subplots(figsize=(13, len(key_epochs)*0.6 + 2))
    norm_arr = (tbl_arr - tbl_arr.min(axis=0)) / (tbl_arr.max(axis=0) - tbl_arr.min(axis=0) + 1e-9)
    im = ax.imshow(norm_arr, aspect='auto', cmap='RdYlGn', vmin=0, vmax=1)
    for i, ep_val in enumerate(key_epochs):
        for j, val in enumerate(tbl_data[i]):
            fmt = '{:.1f}%' if j < 4 else '{:.3f}'
            ax.text(j, i, fmt.format(val), ha='center', va='center', fontsize=9, fontweight='bold')
    ax.set_xticks(range(len(tbl_cols))); ax.set_xticklabels(tbl_cols, fontweight='bold')
    ax.set_yticks(range(len(key_epochs))); ax.set_yticklabels([f'Epoch {e}' for e in key_epochs])
    ax.set_title(f'{m.name} — Key Epoch Performance Heatmap', fontsize=13, fontweight='bold', pad=15)
    plt.colorbar(im, ax=ax, label='Normalised Score (green=better)')
    plt.tight_layout()
    save(fig, f'{od}/epoch_performance_heatmap.png')

    # ── 14. Prediction Gallery (Qualitative, 14 samples) ─────────────────
    _generate_prediction_gallery(m)

    # ── 15. Detection Metrics Summary Bar Chart ───────────────────────────
    det_labels = ['Precision', 'Recall', 'mAP@50', 'mAP@50-95']
    tv = m.val_metrics.get('test', {})
    det_vals = [tv.get('precision',0)*100, tv.get('recall',0)*100, tv.get('mAP50',0)*100, tv.get('mAP50_95',0)*100]
    det_colors = ['#2980b9','#27ae60','#e74c3c','#8e44ad']

    fig, ax = plt.subplots(figsize=(10, 6))
    bars = ax.bar(det_labels, det_vals, color=det_colors, edgecolor='black', linewidth=0.8, width=0.55)
    for bar, val in zip(bars, det_vals):
        ax.annotate(f'{val:.2f}%', xy=(bar.get_x()+bar.get_width()/2, val),
                    xytext=(0, 4), textcoords='offset points', ha='center', fontsize=12, fontweight='bold')
    ax.set_title(f'{m.name} — Held-Out Test Set Detection Metrics\n(2,033 images, 1,792 fracture instances)', fontsize=13, fontweight='bold', pad=15)
    ax.set_ylabel('Score (%)'); ax.set_ylim(70, 100); ax.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    save(fig, f'{od}/detection_metrics_summary.png')

    print(f"  ✓ All individual plots saved to {od}/")


def _generate_prediction_gallery(m: ModelData, n_frac=10, n_norm=4):
    """Generate a qualitative detection gallery with TP/FP/FN annotations."""
    od = m.plots_dir
    model = YOLO(os.path.join(m.results_dir, 'weights', 'best.pt'))
    tau   = m.image_metrics.get('test', {}).get('threshold', 0.20)

    img_dir = 'data/prepared/fracatlas_yolo/images/test'
    lbl_dir = 'data/prepared/fracatlas_yolo/labels/test'
    all_imgs = sorted(glob.glob(f'{img_dir}/*.png'))
    frac_imgs   = [p for p in all_imgs if os.path.getsize(os.path.join(lbl_dir, os.path.splitext(os.path.basename(p))[0]+'.txt')) > 0]
    normal_imgs = [p for p in all_imgs if os.path.getsize(os.path.join(lbl_dir, os.path.splitext(os.path.basename(p))[0]+'.txt')) == 0]

    # Deterministic sample selection
    selected_frac   = frac_imgs[:n_frac]
    selected_normal = normal_imgs[:n_norm]
    selected = selected_frac + selected_normal

    total = len(selected)
    cols  = 2  # each sample = GT | prediction side-by-side
    fig, axes = plt.subplots(total, 2, figsize=(14, total * 3.2))
    if total == 1:
        axes = np.expand_dims(axes, 0)

    for row_idx, img_path in enumerate(selected):
        stem   = os.path.splitext(os.path.basename(img_path))[0]
        lbl_p  = os.path.join(lbl_dir, stem + '.txt')
        is_frac = os.path.exists(lbl_p) and os.path.getsize(lbl_p) > 0

        orig = cv2.imread(img_path)
        orig = cv2.cvtColor(orig, cv2.COLOR_BGR2RGB)
        h, w = orig.shape[:2]

        # Ground Truth
        gt_vis = orig.copy()
        if is_frac:
            with open(lbl_p) as f:
                for line in f:
                    pts = line.strip().split()
                    if len(pts) >= 5:
                        xc, yc, bw, bh = map(float, pts[1:5])
                        x1, y1 = int((xc-bw/2)*w), int((yc-bh/2)*h)
                        x2, y2 = int((xc+bw/2)*w), int((yc+bh/2)*h)
                        cv2.rectangle(gt_vis, (x1,y1), (x2,y2), (0,200,0), 2)
                        cv2.putText(gt_vis, 'GT Fracture', (x1, max(y1-6,12)),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0,200,0), 2)
        label_text = 'GT: Fractured' if is_frac else 'GT: Normal'
        cv2.putText(gt_vis, label_text, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255,255,0), 2)

        # Prediction
        res = model(img_path, conf=float(tau), imgsz=640, verbose=False)[0]
        pred_vis = orig.copy()
        n_boxes = len(res.boxes)
        for box in res.boxes:
            b = box.xyxy[0].cpu().numpy().astype(int)
            conf_v = float(box.conf[0])
            cv2.rectangle(pred_vis, (b[0],b[1]), (b[2],b[3]), (255,80,0), 2)
            cv2.putText(pred_vis, f'{conf_v:.2f}', (b[0], max(b[1]-6,12)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255,80,0), 2)
        # TP / FP / FN classification
        pred_pos = n_boxes > 0
        if is_frac and pred_pos:
            outcome = 'TP'; border_col = (0,200,0)
        elif not is_frac and pred_pos:
            outcome = 'FP'; border_col = (200,0,0)
        elif is_frac and not pred_pos:
            outcome = 'FN'; border_col = (200,100,0)
        else:
            outcome = 'TN'; border_col = (0,150,255)
        cv2.putText(pred_vis, f'Pred: {outcome} ({n_boxes} box{"es" if n_boxes!=1 else ""})',
                    (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255,255,0), 2)

        axes[row_idx, 0].imshow(gt_vis)
        axes[row_idx, 0].axis('off')
        axes[row_idx, 1].imshow(pred_vis)
        axes[row_idx, 1].axis('off')
        # outcome colour border
        for spine in ['top','bottom','left','right']:
            axes[row_idx, 1].spines[spine].set_visible(True)
            axes[row_idx, 1].spines[spine].set_linewidth(3)
            axes[row_idx, 1].spines[spine].set_color([v/255 for v in border_col])

    axes[0, 0].set_title('Ground Truth', fontsize=13, fontweight='bold', pad=8)
    axes[0, 1].set_title(f'{m.name} Prediction (τ*={tau:.3f})', fontsize=13, fontweight='bold', pad=8)
    fig.suptitle(f'{m.name} — Qualitative Detection Gallery (Test Set)', fontsize=15, fontweight='bold')
    plt.tight_layout(rect=[0, 0.01, 1, 0.98])
    save(fig, f'{od}/prediction_gallery.png')


# ─────────────────────────────────────────────
# COMPARISON PLOTS  (only in comparision/)
# ─────────────────────────────────────────────

def comparison_plots(m1: ModelData, m2: ModelData, out_dir='comparision/plots'):
    """Generate all cross-model comparison plots, ONLY in comparision/plots/."""
    os.makedirs(out_dir, exist_ok=True)
    c1, c2 = m1.color, m2.color
    ep = m1.epochs

    print(f"\n  Generating cross-model comparison plots → {out_dir}/")

    # ── C1. Detection Metrics Bar (Test Set) ──────────────────────────────
    metrics = ['Precision', 'Recall', 'mAP@50', 'mAP@50-95']
    def _det(m, split='test'):
        v = m.val_metrics.get(split, {})
        return [v.get('precision',0)*100, v.get('recall',0)*100,
                v.get('mAP50',0)*100, v.get('mAP50_95',0)*100]

    for split_key, split_label, fname in [
        ('test', 'Held-Out Test Set (2,033 images)', 'detection_metrics_bar_chart.png'),
        ('val',  'Validation Set (4,065 images)',     'validation_metrics_comparison.png'),
    ]:
        v1 = _det(m1, split_key); v2 = _det(m2, split_key)
        x = np.arange(len(metrics)); w = 0.35
        fig, ax = plt.subplots(figsize=(11, 6))
        r1 = ax.bar(x-w/2, v1, w, label=m1.name, color=c1, edgecolor='black', linewidth=0.8)
        r2 = ax.bar(x+w/2, v2, w, label=m2.name, color=c2, edgecolor='black', linewidth=0.8)
        label_bars(ax, r1); label_bars(ax, r2)
        ax.set_title(f'FracAtlas Detection Metrics — {split_label}', fontsize=13, fontweight='bold', pad=15)
        ax.set_xticks(x); ax.set_xticklabels(metrics, fontsize=11, fontweight='bold')
        ax.set_ylabel('Score (%)'); ax.set_ylim(0, 105); ax.legend(fontsize=11); ax.grid(axis='y', alpha=0.3)
        plt.tight_layout()
        save(fig, f'{out_dir}/{fname}')

    # ── C2. Test vs Val split comparison ─────────────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    for ax, m in zip(axes, [m1, m2]):
        vm = _det(m, 'val'); tm = _det(m, 'test')
        x = np.arange(len(metrics)); w = 0.35
        r1 = ax.bar(x-w/2, vm, w, label='Validation', color=m.color, edgecolor='black', linewidth=0.8)
        r2 = ax.bar(x+w/2, tm, w, label='Test', color=m.color, edgecolor='black', linewidth=0.8, alpha=0.6, hatch='//')
        label_bars(ax, r1); label_bars(ax, r2)
        ax.set_title(f'{m.name} — Val vs Test', fontsize=12, fontweight='bold')
        ax.set_xticks(x); ax.set_xticklabels(metrics)
        ax.set_ylim(0, 105); ax.legend(); ax.grid(axis='y', alpha=0.3)
    fig.suptitle('Validation vs Held-Out Test Metrics — Both Models', fontsize=14, fontweight='bold')
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    save(fig, f'{out_dir}/test_metrics_comparison.png')

    # ── C3. Training Loss Comparison (3 panels) ──────────────────────────
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    ax_pairs = [
        ('train/box_loss', 'Box Loss'),
        ('train/cls_loss', 'Classification Loss'),
    ]
    for ax, (k, title) in zip(axes[:2], ax_pairs):
        ax.plot(ep, m1.csv[k], color=c1, linewidth=2.5, label=m1.name)
        ax.plot(ep, m2.csv[k], color=c2, linewidth=2.5, linestyle='--', label=m2.name)
        ax.set_title(f'Training {title}', fontsize=11, fontweight='bold')
        ax.set_xlabel('Epoch'); ax.set_ylabel('Loss'); ax.legend(); ax.grid(True, alpha=0.3)
    # Auxiliary Loss panel
    axes[2].plot(ep, m1.csv['train/dfl_loss'], color=c1, linewidth=2.5, label=f'{m1.name} DFL')
    axes[2].plot(ep, m2.csv['train/l1_loss'],  color=c2, linewidth=2.5, linestyle='--', label=f'{m2.name} L1')
    axes[2].set_title('Auxiliary Regression Loss (DFL vs L1)', fontsize=11, fontweight='bold')
    axes[2].set_xlabel('Epoch'); axes[2].set_ylabel('Loss'); axes[2].legend(); axes[2].grid(True, alpha=0.3)
    fig.suptitle('Training Loss Convergence Across 50 Epochs', fontsize=14, fontweight='bold')
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    save(fig, f'{out_dir}/training_loss_comparison.png')

    # ── C4. Validation Loss Comparison ───────────────────────────────────
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    val_pairs = [('val/box_loss','Box Loss'),('val/cls_loss','Cls Loss')]
    for ax, (k, title) in zip(axes[:2], val_pairs):
        ax.plot(ep, m1.csv[k], color=c1, linewidth=2.5, label=m1.name)
        ax.plot(ep, m2.csv[k], color=c2, linewidth=2.5, linestyle='--', label=m2.name)
        ax.set_title(f'Validation {title}', fontsize=11, fontweight='bold')
        ax.set_xlabel('Epoch'); ax.set_ylabel('Loss'); ax.legend(); ax.grid(True, alpha=0.3)
    axes[2].plot(ep, m1.csv['val/dfl_loss'], color=c1, linewidth=2.5, label=f'{m1.name} Val DFL')
    axes[2].plot(ep, m2.csv['val/l1_loss'],  color=c2, linewidth=2.5, linestyle='--', label=f'{m2.name} Val L1')
    axes[2].set_title('Validation Auxiliary Loss', fontsize=11, fontweight='bold')
    axes[2].set_xlabel('Epoch'); axes[2].set_ylabel('Loss'); axes[2].legend(); axes[2].grid(True, alpha=0.3)
    fig.suptitle('Validation Loss Trajectories Across 50 Epochs', fontsize=14, fontweight='bold')
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    save(fig, f'{out_dir}/validation_loss_comparison.png')

    # ── C5. mAP@50 Epoch ─────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(12, 6))
    m1_map = [v*100 for v in m1.csv['metrics/mAP50(B)']]
    m2_map = [v*100 for v in m2.csv['metrics/mAP50(B)']]
    ep1_best = m1.epochs[m1_map.index(max(m1_map))]
    ep2_best = m2.epochs[m2_map.index(max(m2_map))]
    ax.plot(ep, m1_map, color=c1, linewidth=2.5, label=f'{m1.name}  (peak {max(m1_map):.2f}% @ Ep{ep1_best})')
    ax.plot(ep, m2_map, color=c2, linewidth=2.5, linestyle='--', label=f'{m2.name}  (peak {max(m2_map):.2f}% @ Ep{ep2_best})')
    ax.axvline(ep1_best, color=c1, linestyle=':', alpha=0.6)
    ax.axvline(ep2_best, color=c2, linestyle=':', alpha=0.6)
    ax.fill_between(ep, m1_map, m2_map, alpha=0.08, color='gray', label='Δ mAP@50')
    ax.set_title('mAP@50 Convergence Comparison', fontsize=14, fontweight='bold', pad=15)
    ax.set_xlabel('Epoch', fontsize=12); ax.set_ylabel('mAP@50 (%)', fontsize=12)
    ax.set_ylim(40, 100); ax.legend(fontsize=10); ax.grid(True, linestyle='--', alpha=0.4)
    plt.tight_layout()
    save(fig, f'{out_dir}/map50_epoch_comparison.png')

    # ── C6. mAP@50-95 Epoch ──────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(12, 6))
    m1_95 = [v*100 for v in m1.csv['metrics/mAP50-95(B)']]
    m2_95 = [v*100 for v in m2.csv['metrics/mAP50-95(B)']]
    ax.plot(ep, m1_95, color=c1, linewidth=2.5, label=f'{m1.name}  (peak {max(m1_95):.2f}%)')
    ax.plot(ep, m2_95, color=c2, linewidth=2.5, linestyle='--', label=f'{m2.name}  (peak {max(m2_95):.2f}%)')
    ax.fill_between(ep, m1_95, m2_95, alpha=0.08, color='gray')
    ax.set_title('mAP@50-95 (Strict Localisation) Convergence Comparison', fontsize=14, fontweight='bold', pad=15)
    ax.set_xlabel('Epoch', fontsize=12); ax.set_ylabel('mAP@50-95 (%)', fontsize=12)
    ax.set_ylim(20, 65); ax.legend(fontsize=10); ax.grid(True, linestyle='--', alpha=0.4)
    plt.tight_layout()
    save(fig, f'{out_dir}/map50_95_epoch_comparison.png')

    # ── C7. Precision & Recall Trajectories ──────────────────────────────
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    ax1.plot(ep, [v*100 for v in m1.csv['metrics/precision(B)']], color=c1, linewidth=2.5, label=m1.name)
    ax1.plot(ep, [v*100 for v in m2.csv['metrics/precision(B)']], color=c2, linewidth=2.5, linestyle='--', label=m2.name)
    ax1.set_title('Validation Precision', fontsize=12, fontweight='bold'); ax1.set_ylim(55, 100)
    ax1.legend(); ax1.grid(True, alpha=0.4); ax1.set_xlabel('Epoch'); ax1.set_ylabel('%')

    ax2.plot(ep, [v*100 for v in m1.csv['metrics/recall(B)']], color=c1, linewidth=2.5, label=m1.name)
    ax2.plot(ep, [v*100 for v in m2.csv['metrics/recall(B)']], color=c2, linewidth=2.5, linestyle='--', label=m2.name)
    ax2.set_title('Validation Recall', fontsize=12, fontweight='bold'); ax2.set_ylim(35, 95)
    ax2.legend(); ax2.grid(True, alpha=0.4); ax2.set_xlabel('Epoch'); ax2.set_ylabel('%')

    fig.suptitle('Precision & Recall Trajectory Comparison', fontsize=14, fontweight='bold')
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    save(fig, f'{out_dir}/precision_recall_epoch_comparison.png')

    # ── C8. Overfitting Audit ─────────────────────────────────────────────
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    for ax, m in zip([ax1, ax2], [m1, m2]):
        ax.plot(ep, m.csv['train/box_loss'], color=m.color, linewidth=2.5, label='Train Box Loss')
        ax.plot(ep, m.csv['val/box_loss'],   color=m.color, linewidth=2.5, linestyle='--', alpha=0.7, label='Val Box Loss')
        gap = [v-t for t,v in zip(m.csv['train/box_loss'], m.csv['val/box_loss'])]
        ax2_twin = ax.twinx()
        ax2_twin.bar(ep, gap, color='gold', alpha=0.3, label='Val−Train gap')
        ax2_twin.set_ylabel('Gap', fontsize=9, color='goldenrod')
        ax.set_title(f'{m.name} — Overfitting Audit', fontsize=12, fontweight='bold')
        ax.set_xlabel('Epoch'); ax.set_ylabel('Loss'); ax.legend(fontsize=9); ax.grid(True, alpha=0.3)
    fig.suptitle('Train vs Validation Loss — Overfitting Diagnostic', fontsize=14, fontweight='bold')
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    save(fig, f'{out_dir}/overfitting_comparison.png')

    # ── C9. Confusion Matrices ────────────────────────────────────────────
    for (suf, title) in [('confusion_matrix_normalized.png', 'Normalised'), ('confusion_matrix.png', 'Raw')]:
        p1 = f'{m1.plots_dir}/{suf}'
        p2 = f'{m2.plots_dir}/{suf}'
        if os.path.exists(p1) and os.path.exists(p2):
            im1 = Image.open(p1); im2 = Image.open(p2)
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
            ax1.imshow(im1); ax1.axis('off'); ax1.set_title(f'{m1.name} — {title}', fontsize=12, fontweight='bold')
            ax2.imshow(im2); ax2.axis('off'); ax2.set_title(f'{m2.name} — {title}', fontsize=12, fontweight='bold')
            fig.suptitle(f'Confusion Matrix Comparison ({title})', fontsize=14, fontweight='bold')
            plt.tight_layout(rect=[0, 0.03, 1, 0.95])
            fname = 'confusion_matrices_comparison.png' if title == 'Normalised' else 'confusion_matrices_raw_comparison.png'
            save(fig, f'{out_dir}/{fname}')

    # ── C10. PR & F1 Curve Comparison ────────────────────────────────────
    p1_pr = f'{m1.plots_dir}/PR_curve.png'; p2_pr = f'{m2.plots_dir}/PR_curve.png'
    if os.path.exists(p1_pr) and os.path.exists(p2_pr):
        fig, axes = plt.subplots(1, 2, figsize=(16, 6))
        axes[0].imshow(Image.open(p1_pr)); axes[0].axis('off'); axes[0].set_title(f'{m1.name} PR Curve', fontsize=12, fontweight='bold')
        axes[1].imshow(Image.open(p2_pr)); axes[1].axis('off'); axes[1].set_title(f'{m2.name} PR Curve', fontsize=12, fontweight='bold')
        fig.suptitle('Precision-Recall Curves Comparison', fontsize=14, fontweight='bold')
        plt.tight_layout(rect=[0, 0.03, 1, 0.95])
        save(fig, f'{out_dir}/pr_curves_comparison.png')

    p1_f1 = f'{m1.plots_dir}/F1_curve.png'; p2_f1 = f'{m2.plots_dir}/F1_curve.png'
    if os.path.exists(p1_f1) and os.path.exists(p2_f1):
        fig, axes = plt.subplots(1, 2, figsize=(16, 6))
        axes[0].imshow(Image.open(p1_f1)); axes[0].axis('off'); axes[0].set_title(f'{m1.name} F1-Conf Curve', fontsize=12, fontweight='bold')
        axes[1].imshow(Image.open(p2_f1)); axes[1].axis('off'); axes[1].set_title(f'{m2.name} F1-Conf Curve', fontsize=12, fontweight='bold')
        fig.suptitle('F1-Score vs Confidence Threshold Comparison', fontsize=14, fontweight='bold')
        plt.tight_layout(rect=[0, 0.03, 1, 0.95])
        save(fig, f'{out_dir}/f1_confidence_comparison.png')

    # ── C11. Model Size & Parameters ─────────────────────────────────────
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    names = [m1.name, m2.name]
    params = [2.592, 2.504]; sizes = [5.21, 5.41]
    b = ax1.bar(names, params, color=[c1,c2], width=0.45, edgecolor='black', linewidth=0.8)
    for bar, v in zip(b, params):
        ax1.annotate(f'{v:.3f} M', xy=(bar.get_x()+bar.get_width()/2, v),
                     xytext=(0,3), textcoords='offset points', ha='center', fontsize=11, fontweight='bold')
    ax1.set_title('Total Parameters (Millions)', fontweight='bold'); ax1.set_ylim(0, 3.2); ax1.grid(axis='y', alpha=0.3)
    b2 = ax2.bar(names, sizes, color=[c1,c2], width=0.45, edgecolor='black', linewidth=0.8)
    for bar, v in zip(b2, sizes):
        ax2.annotate(f'{v:.2f} MB', xy=(bar.get_x()+bar.get_width()/2, v),
                     xytext=(0,3), textcoords='offset points', ha='center', fontsize=11, fontweight='bold')
    ax2.set_title('Checkpoint File Size (MB)', fontweight='bold'); ax2.set_ylim(0, 7); ax2.grid(axis='y', alpha=0.3)
    fig.suptitle('Model Complexity & Storage Comparison', fontsize=14, fontweight='bold')
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    save(fig, f'{out_dir}/model_size_comparison.png')

    # ── C12. Inference Speed ──────────────────────────────────────────────
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    batch_lat = [3.72, 3.65]; stream_lat = [17.16, 13.77]
    b = ax1.bar(names, batch_lat, color=[c1,c2], width=0.45, edgecolor='black', linewidth=0.8)
    for bar, v in zip(b, batch_lat):
        ax1.annotate(f'{v:.2f} ms', xy=(bar.get_x()+bar.get_width()/2, v),
                     xytext=(0,3), textcoords='offset points', ha='center', fontsize=11, fontweight='bold')
    ax1.set_title('GPU Batched Latency (ms/img, Batch=8)', fontweight='bold'); ax1.set_ylim(0, 5); ax1.grid(axis='y', alpha=0.3)
    b2 = ax2.bar(names, stream_lat, color=[c1,c2], width=0.45, edgecolor='black', linewidth=0.8)
    for bar, v in zip(b2, stream_lat):
        ax2.annotate(f'{v:.2f} ms\n({1000/v:.0f} FPS)', xy=(bar.get_x()+bar.get_width()/2, v),
                     xytext=(0,3), textcoords='offset points', ha='center', fontsize=10, fontweight='bold')
    ax2.set_title('Streaming End-to-End Latency (ms/img, Batch=1)', fontweight='bold'); ax2.set_ylim(0, 22); ax2.grid(axis='y', alpha=0.3)
    fig.suptitle('Inference Speed Comparison — RTX 3050 6GB Laptop GPU', fontsize=14, fontweight='bold')
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    save(fig, f'{out_dir}/inference_speed_comparison.png')

    # ── C13. Training Duration ────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(8, 5))
    durations = [246.3, 247.33]
    b = ax.bar(names, durations, color=[c1,c2], width=0.45, edgecolor='black', linewidth=0.8)
    for bar, v in zip(b, durations):
        ax.annotate(f'{v:.1f} min\n({v/60:.1f} h)', xy=(bar.get_x()+bar.get_width()/2, v),
                    xytext=(0,3), textcoords='offset points', ha='center', fontsize=11, fontweight='bold')
    ax.set_title('Total 50-Epoch Training Duration', fontsize=13, fontweight='bold', pad=15)
    ax.set_ylabel('Minutes'); ax.set_ylim(0, 300); ax.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    save(fig, f'{out_dir}/training_duration_comparison.png')

    # ── C14. Clinical Triage Comparison ──────────────────────────────────
    cl_labels = ['Sensitivity\n(Recall)', 'Specificity', 'Accuracy', 'F1-Score']
    m1_cl = m1.image_metrics.get('test',{}); m2_cl = m2.image_metrics.get('test',{})
    v1 = [m1_cl.get('recall',0)*100, m1_cl.get('specificity',0)*100, m1_cl.get('accuracy',0)*100, m1_cl.get('f1_score',0)*100]
    v2 = [m2_cl.get('recall',0)*100, m2_cl.get('specificity',0)*100, m2_cl.get('accuracy',0)*100, m2_cl.get('f1_score',0)*100]
    x = np.arange(len(cl_labels)); w = 0.35
    fig, ax = plt.subplots(figsize=(12, 6))
    r1 = ax.bar(x-w/2, v1, w, label=f'{m1.name} (τ*={m1_cl.get("threshold",0):.3f})', color=c1, edgecolor='black', linewidth=0.8)
    r2 = ax.bar(x+w/2, v2, w, label=f'{m2.name} (τ*={m2_cl.get("threshold",0):.3f})', color=c2, edgecolor='black', linewidth=0.8)
    label_bars(ax, r1); label_bars(ax, r2)
    tp1, fn1 = int(m1_cl.get('tp',0)), int(m1_cl.get('fn',0))
    tp2, fn2 = int(m2_cl.get('tp',0)), int(m2_cl.get('fn',0))
    ax.text(0.01, 0.03, f'{m1.name}: {tp1} detected, {fn1} missed fractures', transform=ax.transAxes, fontsize=9, color=c1)
    ax.text(0.01, 0.08, f'{m2.name}: {tp2} detected, {fn2} missed fractures', transform=ax.transAxes, fontsize=9, color=c2)
    ax.set_title('Image-Level Clinical Triage Performance (Held-Out Test Set)', fontsize=13, fontweight='bold', pad=15)
    ax.set_xticks(x); ax.set_xticklabels(cl_labels, fontsize=11, fontweight='bold')
    ax.set_ylabel('Score (%)'); ax.set_ylim(75, 102); ax.legend(fontsize=11); ax.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    save(fig, f'{out_dir}/image_level_accuracy_comparison.png')

    # ── C15. Master Benchmark Dashboard (2×3) ─────────────────────────────
    fig = plt.figure(figsize=(20, 13))
    gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.38, wspace=0.32)

    # Panel A: Detection metrics bar
    ax = fig.add_subplot(gs[0, 0])
    v1 = _det(m1, 'test'); v2 = _det(m2, 'test')
    x4 = np.arange(4); w = 0.35
    r1 = ax.bar(x4-w/2, v1, w, label=m1.name, color=c1, edgecolor='black', linewidth=0.7)
    r2 = ax.bar(x4+w/2, v2, w, label=m2.name, color=c2, edgecolor='black', linewidth=0.7)
    label_bars(ax, r1, fontsize=8); label_bars(ax, r2, fontsize=8)
    ax.set_title('A: Detection (Test Set)', fontweight='bold', fontsize=11)
    ax.set_xticks(x4); ax.set_xticklabels(['P','R','mAP50','mAP50-95'], fontsize=9)
    ax.set_ylim(0, 105); ax.legend(fontsize=9); ax.grid(axis='y', alpha=0.3)

    # Panel B: mAP50 curves
    ax = fig.add_subplot(gs[0, 1])
    ax.plot(ep, [v*100 for v in m1.csv['metrics/mAP50(B)']], color=c1, linewidth=2, label=m1.name)
    ax.plot(ep, [v*100 for v in m2.csv['metrics/mAP50(B)']], color=c2, linewidth=2, linestyle='--', label=m2.name)
    ax.set_title('B: mAP@50 Over 50 Epochs', fontweight='bold', fontsize=11)
    ax.set_ylim(40, 100); ax.legend(fontsize=9); ax.grid(True, alpha=0.3); ax.set_xlabel('Epoch'); ax.set_ylabel('%')

    # Panel C: Clinical triage
    ax = fig.add_subplot(gs[0, 2])
    cl2 = ['Sensitivity','Specificity','Accuracy','F1']
    xc = np.arange(4)
    ax.bar(xc-w/2, v1_cl := [m1_cl.get('recall',0)*100, m1_cl.get('specificity',0)*100,
                               m1_cl.get('accuracy',0)*100, m1_cl.get('f1_score',0)*100],
           w, label=m1.name, color=c1, edgecolor='black', linewidth=0.7)
    ax.bar(xc+w/2, v2_cl := [m2_cl.get('recall',0)*100, m2_cl.get('specificity',0)*100,
                               m2_cl.get('accuracy',0)*100, m2_cl.get('f1_score',0)*100],
           w, label=m2.name, color=c2, edgecolor='black', linewidth=0.7)
    ax.set_title('C: Clinical Triage (Test)', fontweight='bold', fontsize=11)
    ax.set_xticks(xc); ax.set_xticklabels(cl2, fontsize=9); ax.set_ylim(70, 102); ax.legend(fontsize=9); ax.grid(axis='y', alpha=0.3)

    # Panel D: Loss comparison
    ax = fig.add_subplot(gs[1, 0])
    ax.plot(ep, m1.csv['train/box_loss'], color=c1, linewidth=2, label=f'{m1.name} Train')
    ax.plot(ep, m1.csv['val/box_loss'],   color=c1, linewidth=2, linestyle=':', label=f'{m1.name} Val')
    ax.plot(ep, m2.csv['train/box_loss'], color=c2, linewidth=2, linestyle='--', label=f'{m2.name} Train')
    ax.plot(ep, m2.csv['val/box_loss'],   color=c2, linewidth=2, linestyle='-.', label=f'{m2.name} Val')
    ax.set_title('D: Box Loss Trajectories', fontweight='bold', fontsize=11)
    ax.legend(fontsize=7); ax.grid(True, alpha=0.3); ax.set_xlabel('Epoch'); ax.set_ylabel('Loss')

    # Panel E: Inference speed
    ax = fig.add_subplot(gs[1, 1])
    ax.bar(names, stream_lat, color=[c1,c2], width=0.4, edgecolor='black', linewidth=0.8)
    for i, (v, fps) in enumerate(zip(stream_lat, [58.3, 72.6])):
        ax.text(i, v+0.2, f'{v:.2f}ms\n({fps} FPS)', ha='center', fontsize=10, fontweight='bold')
    ax.set_title('E: Streaming Latency (ms/img)', fontweight='bold', fontsize=11)
    ax.set_ylim(0, 22); ax.grid(axis='y', alpha=0.3)

    # Panel F: Model size
    ax = fig.add_subplot(gs[1, 2])
    ax.bar(names, params, color=[c1,c2], width=0.4, edgecolor='black', linewidth=0.8)
    for i, v in enumerate(params):
        ax.text(i, v+0.02, f'{v:.3f} M', ha='center', fontsize=10, fontweight='bold')
    ax.set_title('F: Parameters (Millions)', fontweight='bold', fontsize=11)
    ax.set_ylim(0, 3.2); ax.grid(axis='y', alpha=0.3)

    fig.suptitle(f'FracAtlas Bone Fracture Detection\n{m1.name} vs {m2.name} — Master Benchmark Dashboard',
                 fontsize=16, fontweight='bold')
    save(fig, f'{out_dir}/model_comparison_dashboard.png')

    # ── C16. Side-by-side Test Predictions ───────────────────────────────
    _generate_comparison_gallery(m1, m2, out_dir)

    print(f"  ✓ All comparison plots saved to {out_dir}/")


def _generate_comparison_gallery(m1, m2, out_dir, n_cases=6):
    """GT | YOLO11n | YOLO26n side-by-side for same test images."""
    model1 = YOLO(os.path.join(m1.results_dir, 'weights', 'best.pt'))
    model2 = YOLO(os.path.join(m2.results_dir, 'weights', 'best.pt'))
    tau1 = m1.image_metrics.get('test', {}).get('threshold', 0.23)
    tau2 = m2.image_metrics.get('test', {}).get('threshold', 0.16)

    img_dir = 'data/prepared/fracatlas_yolo/images/test'
    lbl_dir = 'data/prepared/fracatlas_yolo/labels/test'
    all_imgs = sorted(glob.glob(f'{img_dir}/*.png'))
    frac   = [p for p in all_imgs if os.path.getsize(os.path.join(lbl_dir, os.path.splitext(os.path.basename(p))[0]+'.txt')) > 0]
    normal = [p for p in all_imgs if os.path.getsize(os.path.join(lbl_dir, os.path.splitext(os.path.basename(p))[0]+'.txt')) == 0]
    selected = frac[:max(n_cases-2, 4)] + normal[:2]

    fig, axes = plt.subplots(len(selected), 3, figsize=(18, len(selected)*3.5))
    if len(selected) == 1:
        axes = np.expand_dims(axes, 0)
    axes[0,0].set_title('Ground Truth', fontsize=13, fontweight='bold', pad=8)
    axes[0,1].set_title(f'{m1.name} Prediction', fontsize=13, fontweight='bold', pad=8)
    axes[0,2].set_title(f'{m2.name} Prediction', fontsize=13, fontweight='bold', pad=8)

    for row_idx, img_path in enumerate(selected):
        stem  = os.path.splitext(os.path.basename(img_path))[0]
        lbl_p = os.path.join(lbl_dir, stem + '.txt')
        is_frac = os.path.exists(lbl_p) and os.path.getsize(lbl_p) > 0

        orig = cv2.cvtColor(cv2.imread(img_path), cv2.COLOR_BGR2RGB)
        h, w = orig.shape[:2]

        gt_vis = orig.copy()
        if is_frac:
            with open(lbl_p) as f:
                for line in f:
                    pts = line.strip().split()
                    if len(pts) >= 5:
                        xc,yc,bw,bh = map(float, pts[1:5])
                        x1,y1 = int((xc-bw/2)*w), int((yc-bh/2)*h)
                        x2,y2 = int((xc+bw/2)*w), int((yc+bh/2)*h)
                        cv2.rectangle(gt_vis,(x1,y1),(x2,y2),(0,200,0),2)
        cv2.putText(gt_vis, 'Fractured' if is_frac else 'Normal', (8,22), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255,255,0), 2)

        def pred_vis(model, tau, color):
            vis = orig.copy()
            res = model(img_path, conf=float(tau), imgsz=640, verbose=False)[0]
            for box in res.boxes:
                b = box.xyxy[0].cpu().numpy().astype(int)
                cv2.rectangle(vis,(b[0],b[1]),(b[2],b[3]),color,2)
                cv2.putText(vis, f'{float(box.conf[0]):.2f}', (b[0],max(b[1]-6,12)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)
            lbl = 'Detected' if len(res.boxes)>0 else 'No Detection'
            cv2.putText(vis, lbl, (8,22), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255,255,0), 2)
            return vis

        axes[row_idx,0].imshow(gt_vis);                        axes[row_idx,0].axis('off')
        axes[row_idx,1].imshow(pred_vis(model1, tau1, (255,120,0))); axes[row_idx,1].axis('off')
        axes[row_idx,2].imshow(pred_vis(model2, tau2, (0,140,255))); axes[row_idx,2].axis('off')

    fig.suptitle(f'{m1.name} vs {m2.name} — Side-by-Side Test Predictions', fontsize=15, fontweight='bold')
    plt.tight_layout(rect=[0, 0.01, 1, 0.98])
    save(fig, f'{out_dir}/test_prediction_comparison.png')


# ─────────────────────────────────────────────
# CLEANUP: remove comparison plots from model result folders
# ─────────────────────────────────────────────

COMPARISON_ONLY_PLOTS = {
    'confusion_matrices_comparison.png',
    'detection_metrics_bar_chart.png',
    'image_level_accuracy_comparison.png',
    'inference_speed_comparison.png',
    'model_comparison_dashboard.png',
    'model_size_comparison.png',
    'precision_recall_comparison.png',
    'test_prediction_comparison.png',
    'training_duration_comparison.png',
}

def clean_comparison_plots_from_model_dirs():
    for m in [Y11, Y26]:
        for fname in COMPARISON_ONLY_PLOTS:
            p = os.path.join(m.plots_dir, fname)
            if os.path.exists(p):
                os.remove(p)
                print(f"  Removed from {m.results_dir}: {fname}")


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────

if __name__ == '__main__':
    print("=" * 65)
    print("STEP 1: Cleaning misplaced comparison plots from model folders")
    print("=" * 65)
    clean_comparison_plots_from_model_dirs()

    print("\n" + "=" * 65)
    print("STEP 2: Generating YOLO11n individual plots")
    print("=" * 65)
    individual_plots(Y11)

    print("\n" + "=" * 65)
    print("STEP 3: Generating YOLO26n individual plots")
    print("=" * 65)
    individual_plots(Y26)

    print("\n" + "=" * 65)
    print("STEP 4: Generating cross-model comparison plots → comparision/plots/")
    print("=" * 65)
    comparison_plots(Y11, Y26, out_dir='comparision/plots')

    print("\n✓ All done.")

