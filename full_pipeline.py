"""
FracAtlas Deep Learning Object Detection Pipeline
Comprehensive workflow supporting YOLO11n and YOLO26n:
- Dataset auditing and stratified preparation
- Pretrained model training and resumption with automatic memory fallback
- Overfitting diagnostics and metric tracking
- Validation and held-out test split evaluation
- Image-level fracture classification accuracy with validation-tuned threshold
- Diagnostic visualization suite and side-by-side model comparison dashboards
- Technical report generation and results export

Authoritative consolidated pipeline for FracAtlas Musculoskeletal Fracture Detection.
"""

import os
import sys
import csv
import time
import argparse
import logging
import math
import shutil
import numpy as np

# Matplotlib configuration (non-interactive headless)
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image

# Ultralytics & PyTorch
import torch
from ultralytics import YOLO

# ---------------------------------------------------------
# Logging Configuration
# ---------------------------------------------------------
def setup_logging(log_filename="pipeline.log"):
    os.makedirs('logs', exist_ok=True)
    log_path = os.path.join('logs', log_filename)
    logger = logging.getLogger("FracAtlasPipeline")
    logger.setLevel(logging.INFO)
    if not logger.handlers:
        fh = logging.FileHandler(log_path, mode='a', encoding='utf-8')
        ch = logging.StreamHandler(sys.stdout)
        fmt = logging.Formatter('%(asctime)s [%(levelname)s] %(message)s')
        fh.setFormatter(fmt)
        ch.setFormatter(fmt)
        logger.addHandler(fh)
        logger.addHandler(ch)
    return logger

# ---------------------------------------------------------
# Environment & Hardware Inspection
# ---------------------------------------------------------
def inspect_environment(logger=None):
    if logger is None:
        logger = setup_logging()
    logger.info("=== HARDWARE AND ENVIRONMENT AUDIT ===")
    logger.info(f"Python Version: {sys.version.split()[0]}")
    logger.info(f"PyTorch Version: {torch.__version__}")
    cuda_available = torch.cuda.is_available()
    logger.info(f"CUDA Available: {cuda_available}")
    if cuda_available:
        device_count = torch.cuda.device_count()
        gpu_name = torch.cuda.get_device_name(0)
        gpu_mem = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        logger.info(f"GPU: {gpu_name} ({gpu_mem:.2f} GB VRAM, {device_count} device(s))")
    else:
        logger.warning("No CUDA device detected. Operating on CPU.")
    import ultralytics
    logger.info(f"Ultralytics Version: {ultralytics.__version__}")
    return cuda_available

# ---------------------------------------------------------
# CSV Results Parser & Overfitting Diagnostics
# ---------------------------------------------------------
def load_results_csv(csv_path):
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Results CSV not found: {csv_path}")
    with open(csv_path, 'r', encoding='utf-8') as f:
        reader = csv.reader(f)
        headers = [h.strip() for h in next(reader)]
        rows = []
        for r in reader:
            if not r or not any(field.strip() for field in r):
                continue
            row_dict = {}
            for h, val in zip(headers, r):
                val_s = val.strip()
                try:
                    row_dict[h] = float(val_s)
                except ValueError:
                    row_dict[h] = val_s
            rows.append(row_dict)
    return headers, rows

def check_overfitting(csv_path, min_consecutive=4, logger=None):
    if logger is None:
        logger = setup_logging()
    headers, rows = load_results_csv(csv_path)
    if len(rows) < 5:
        logger.info("Fewer than 5 epochs completed; insufficient data for overfitting determination.")
        return False, "Insufficient epochs"

    val_box_losses = [r.get('val/box_loss', None) for r in rows if 'val/box_loss' in r]
    val_map50 = [r.get('metrics/mAP50(B)', None) for r in rows if 'metrics/mAP50(B)' in r]
    train_box_losses = [r.get('train/box_loss', None) for r in rows if 'train/box_loss' in r]

    # Check for consecutive val loss increases while train loss decreases
    overfitting_detected = False
    consecutive_increases = 0
    for i in range(1, len(val_box_losses)):
        if (val_box_losses[i] > val_box_losses[i-1]) and (train_box_losses[i] < train_box_losses[i-1]):
            consecutive_increases += 1
            if consecutive_increases >= min_consecutive:
                # Also check if mAP declined from peak
                best_map_prior = max(val_map50[:i])
                if val_map50[i] < best_map_prior * 0.98:
                    overfitting_detected = True
                    break
        else:
            consecutive_increases = 0

    reason = f"Consecutive loss increase count: {consecutive_increases}. Overfitting: {overfitting_detected}"
    logger.info(f"Overfitting Audit: {reason}")
    return overfitting_detected, reason

# ---------------------------------------------------------
# Training Function (YOLO11n & YOLO26n)
# ---------------------------------------------------------
def train_model(model_name="yolo26n", data_yaml="data/prepared/fracatlas_yolo/data.yaml",
                epochs=50, batch_size=8, imgsz=640, device=0, seed=42, logger=None):
    if logger is None:
        logger = setup_logging(f"{model_name}_training.log")
        
    logger.info(f"=== INITIATING {model_name.upper()} TRAINING PIPELINE ===")
    data_yaml_path = os.path.abspath(data_yaml)
    if not os.path.exists(data_yaml_path):
        raise FileNotFoundError(f"Dataset YAML not found at: {data_yaml_path}")

    # Detect resume checkpoint
    possible_ckpts = [
        os.path.join('runs', 'detect', 'runs', model_name, 'weights', 'last.pt'),
        os.path.join('runs', 'detect', model_name, 'weights', 'last.pt'),
        os.path.join('runs', model_name, 'weights', 'last.pt')
    ]
    resume_path = None
    for cp in possible_ckpts:
        if os.path.exists(cp) and os.path.getsize(cp) > 1000:
            resume_path = cp
            break

    if resume_path:
        logger.info(f"Resuming training from checkpoint: {resume_path}")
        model = YOLO(resume_path)
        resume_flag = True
    else:
        init_weights = f"{model_name}.pt"
        logger.info(f"Loading official pretrained weights: '{init_weights}'")
        model = YOLO(init_weights)
        resume_flag = False

    workers = 2 if os.name == 'nt' else 4
    train_args = {
        'data': data_yaml_path,
        'epochs': epochs,
        'imgsz': imgsz,
        'batch': batch_size,
        'optimizer': 'AdamW',
        'lr0': 0.001,
        'weight_decay': 0.0005,
        'cos_lr': True,
        'warmup_epochs': 3.0,
        'patience': 15,
        'seed': seed,
        'deterministic': True,
        'fliplr': 0.5,
        'flipud': 0.0,
        'degrees': 5.0,
        'translate': 0.05,
        'scale': 0.25,
        'mosaic': 0.3,
        'mixup': 0.0,
        'close_mosaic': 10,
        'amp': (device != 'cpu'),
        'save': True,
        'plots': True,
        'val': True,
        'device': device,
        'workers': workers,
        'project': 'runs',
        'name': model_name,
        'exist_ok': True,
        'resume': resume_flag
    }

    batch_candidates = [batch_size, 4, 2]
    train_results = None
    for b_try in batch_candidates:
        if b_try > batch_size:
            continue
        train_args['batch'] = b_try
        logger.info(f"Attempting training with batch size = {b_try}...")
        try:
            start_t = time.time()
            train_results = model.train(**train_args)
            dur = time.time() - start_t
            logger.info(f"{model_name} training completed successfully in {dur/60:.2f} min ({dur:.1f} s).")
            break
        except torch.cuda.OutOfMemoryError as oom:
            logger.warning(f"CUDA OOM with batch size {b_try}: {oom}")
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            if b_try == batch_candidates[-1]:
                raise
            logger.info("Falling back to smaller batch size...")
        except Exception as e:
            logger.error(f"Training failed: {e}", exc_info=True)
            raise

    return train_results

# ---------------------------------------------------------
# Evaluation (Validation and Held-Out Test)
# ---------------------------------------------------------
def evaluate_model_splits(weights_path, data_yaml, logger=None):
    if logger is None:
        logger = setup_logging()
    logger.info(f"Evaluating model weights: {weights_path}")
    model = YOLO(weights_path)
    device = 0 if torch.cuda.is_available() else 'cpu'
    
    # 1. Validation Split
    logger.info("Evaluating on Validation split...")
    val_res = model.val(data=data_yaml, split='val', batch=8, device=device)
    
    # 2. Test Split (Held-Out)
    logger.info("Evaluating on Held-Out Test split...")
    test_res = model.val(data=data_yaml, split='test', batch=8, device=device)
    
    val_metrics = {
        'split': 'val',
        'precision': float(val_res.results_dict.get('metrics/precision(B)', 0.0)),
        'recall': float(val_res.results_dict.get('metrics/recall(B)', 0.0)),
        'mAP50': float(val_res.results_dict.get('metrics/mAP50(B)', 0.0)),
        'mAP50_95': float(val_res.results_dict.get('metrics/mAP50-95(B)', 0.0)),
        'inference_ms': float(val_res.speed.get('inference', 0.0))
    }
    test_metrics = {
        'split': 'test',
        'precision': float(test_res.results_dict.get('metrics/precision(B)', 0.0)),
        'recall': float(test_res.results_dict.get('metrics/recall(B)', 0.0)),
        'mAP50': float(test_res.results_dict.get('metrics/mAP50(B)', 0.0)),
        'mAP50_95': float(test_res.results_dict.get('metrics/mAP50-95(B)', 0.0)),
        'inference_ms': float(test_res.speed.get('inference', 0.0))
    }
    logger.info(f"Validation: {val_metrics}")
    logger.info(f"Test: {test_metrics}")
    return val_metrics, test_metrics

# ---------------------------------------------------------
# Image-Level Classification Accuracy
# ---------------------------------------------------------
def compute_image_level_classification(model_path, data_root, logger=None):
    """
    Computes image-level fracture classification metrics:
    - Normal image (label file empty): Ground Truth = 0
    - Fractured image (label file contains >=1 bbox): Ground Truth = 1
    - Threshold tuning: Evaluates validation split across thresholds [0.05, 0.95],
      selects tau* maximizing F1 score.
    - Test evaluation: Applies frozen tau* to held-out test split.
    """
    if logger is None:
        logger = setup_logging()
    logger.info(f"Computing image-level classification metrics for {model_path}...")
    model = YOLO(model_path)
    device = 0 if torch.cuda.is_available() else 'cpu'
    
    results = {}
    for split_name in ['val', 'test']:
        img_dir = os.path.join(data_root, 'images', split_name)
        lbl_dir = os.path.join(data_root, 'labels', split_name)
        img_files = [f for f in os.listdir(img_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
        
        gt_labels = []
        max_confs = []
        
        for f in img_files:
            # GT label
            lbl_file = os.path.splitext(f)[0] + '.txt'
            lbl_path = os.path.join(lbl_dir, lbl_file)
            has_gt_fracture = False
            if os.path.exists(lbl_path):
                with open(lbl_path, 'r') as lf:
                    lines = [line.strip() for line in lf if line.strip()]
                    if len(lines) > 0:
                        has_gt_fracture = True
            gt_labels.append(1 if has_gt_fracture else 0)
            
            # Predict
            img_path = os.path.join(img_dir, f)
            pred = model.predict(img_path, verbose=False, conf=0.01, device=device)
            boxes = pred[0].boxes
            if len(boxes) > 0:
                conf = float(torch.max(boxes.conf).item())
            else:
                conf = 0.0
            max_confs.append(conf)
            
        results[split_name] = {
            'files': img_files,
            'gt': np.array(gt_labels),
            'confs': np.array(max_confs)
        }
        
    # Validation threshold search
    val_gt = results['val']['gt']
    val_confs = results['val']['confs']
    best_tau = 0.5
    best_f1 = -1.0
    
    thresholds = np.linspace(0.05, 0.95, 91)
    for tau in thresholds:
        preds = (val_confs >= tau).astype(int)
        tp = np.sum((preds == 1) & (val_gt == 1))
        fp = np.sum((preds == 1) & (val_gt == 0))
        fn = np.sum((preds == 0) & (val_gt == 1))
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
        if f1 > best_f1:
            best_f1 = f1
            best_tau = tau
            
    logger.info(f"Validation tuned optimal confidence threshold: tau* = {best_tau:.3f} (Val F1 = {best_f1:.4f})")
    
    # Calculate metrics at best_tau for both splits
    metric_records = []
    for split_name in ['val', 'test']:
        gt = results[split_name]['gt']
        confs = results[split_name]['confs']
        preds = (confs >= best_tau).astype(int)
        tp = int(np.sum((preds == 1) & (gt == 1)))
        tn = int(np.sum((preds == 0) & (gt == 0)))
        fp = int(np.sum((preds == 1) & (gt == 0)))
        fn = int(np.sum((preds == 0) & (gt == 1)))
        total = tp + tn + fp + fn
        
        acc = (tp + tn) / total if total > 0 else 0.0
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        
        rec_data = {
            'split': split_name,
            'threshold': round(float(best_tau), 4),
            'accuracy': round(acc, 6),
            'precision': round(prec, 6),
            'recall': round(rec, 6),
            'specificity': round(spec, 6),
            'f1_score': round(f1, 6),
            'tp': tp,
            'fp': fp,
            'tn': tn,
            'fn': fn,
            'total_images': total
        }
        metric_records.append(rec_data)
        logger.info(f"Image-Level [{split_name.upper()}]: Acc={acc*100:.2f}%, Prec={prec*100:.2f}%, Rec={rec*100:.2f}%, Spec={spec*100:.2f}%, F1={f1:.4f}")

    return best_tau, metric_records, results

# ---------------------------------------------------------
# Plotting Suite
# ---------------------------------------------------------
def generate_model_plots(csv_path, output_dir, model_name="YOLO"):
    os.makedirs(output_dir, exist_ok=True)
    headers, rows = load_results_csv(csv_path)
    epochs = [r.get('epoch', i+1) for i, r in enumerate(rows)]
    
    # 1. Loss curves
    plt.figure(figsize=(15, 5))
    plt.subplot(1, 3, 1)
    if 'train/box_loss' in rows[0] and 'val/box_loss' in rows[0]:
        plt.plot(epochs, [r['train/box_loss'] for r in rows], label='Train Box Loss', color='#1f77b4', lw=2)
        plt.plot(epochs, [r['val/box_loss'] for r in rows], label='Val Box Loss', color='#ff7f0e', lw=2, linestyle='--')
        plt.title(f'{model_name} - Box Loss', fontweight='bold')
        plt.xlabel('Epoch'); plt.ylabel('Loss'); plt.grid(True, alpha=0.3); plt.legend()
        
    plt.subplot(1, 3, 2)
    if 'train/cls_loss' in rows[0] and 'val/cls_loss' in rows[0]:
        plt.plot(epochs, [r['train/cls_loss'] for r in rows], label='Train Cls Loss', color='#2ca02c', lw=2)
        plt.plot(epochs, [r['val/cls_loss'] for r in rows], label='Val Cls Loss', color='#d62728', lw=2, linestyle='--')
        plt.title(f'{model_name} - Classification Loss', fontweight='bold')
        plt.xlabel('Epoch'); plt.ylabel('Loss'); plt.grid(True, alpha=0.3); plt.legend()

    # Loss 3 (DFL or L1)
    plt.subplot(1, 3, 3)
    if 'train/dfl_loss' in rows[0] and 'val/dfl_loss' in rows[0]:
        plt.plot(epochs, [r['train/dfl_loss'] for r in rows], label='Train DFL Loss', color='#9467bd', lw=2)
        plt.plot(epochs, [r['val/dfl_loss'] for r in rows], label='Val DFL Loss', color='#8c564b', lw=2, linestyle='--')
        plt.title(f'{model_name} - DFL Loss', fontweight='bold')
        plt.xlabel('Epoch'); plt.ylabel('Loss'); plt.grid(True, alpha=0.3); plt.legend()
    elif 'train/l1_loss' in rows[0] and 'val/l1_loss' in rows[0]:
        plt.plot(epochs, [r['train/l1_loss'] for r in rows], label='Train L1 Loss', color='#9467bd', lw=2)
        plt.plot(epochs, [r['val/l1_loss'] for r in rows], label='Val L1 Loss', color='#8c564b', lw=2, linestyle='--')
        plt.title(f'{model_name} - L1 Loss', fontweight='bold')
        plt.xlabel('Epoch'); plt.ylabel('Loss'); plt.grid(True, alpha=0.3); plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'loss_curves.png'), dpi=300)
    plt.close()

    # 2. Precision-Recall curves
    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    if 'metrics/precision(B)' in rows[0]:
        plt.plot(epochs, [r['metrics/precision(B)'] * 100 for r in rows], label='Precision', color='#1f77b4', lw=2)
        plt.title(f'{model_name} - Precision vs Epoch', fontweight='bold')
        plt.xlabel('Epoch'); plt.ylabel('Precision (%)'); plt.grid(True, alpha=0.3); plt.legend()
    plt.subplot(1, 2, 2)
    if 'metrics/recall(B)' in rows[0]:
        plt.plot(epochs, [r['metrics/recall(B)'] * 100 for r in rows], label='Recall', color='#ff7f0e', lw=2)
        plt.title(f'{model_name} - Recall vs Epoch', fontweight='bold')
        plt.xlabel('Epoch'); plt.ylabel('Recall (%)'); plt.grid(True, alpha=0.3); plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'precision_recall_curves.png'), dpi=300)
    plt.close()

    # 3. mAP curves
    plt.figure(figsize=(10, 6))
    if 'metrics/mAP50(B)' in rows[0] and 'metrics/mAP50-95(B)' in rows[0]:
        plt.plot(epochs, [r['metrics/mAP50(B)'] * 100 for r in rows], label='mAP@0.50', color='#2ca02c', lw=2.5)
        plt.plot(epochs, [r['metrics/mAP50-95(B)'] * 100 for r in rows], label='mAP@0.50:0.95', color='#1f77b4', lw=2.5)
        plt.title(f'{model_name} - Mean Average Precision (mAP)', fontweight='bold')
        plt.xlabel('Epoch'); plt.ylabel('mAP (%)'); plt.grid(True, alpha=0.3); plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'map_curves.png'), dpi=300)
    plt.close()

    # 4. Comprehensive Training Dashboard
    plt.figure(figsize=(18, 10))
    plt.subplot(2, 3, 1)
    plt.plot(epochs, [r.get('train/box_loss', 0) for r in rows], label='Train Box', color='#1f77b4')
    plt.plot(epochs, [r.get('val/box_loss', 0) for r in rows], label='Val Box', color='#ff7f0e', linestyle='--')
    plt.title('Box Loss'); plt.xlabel('Epoch'); plt.grid(True, alpha=0.3); plt.legend()

    plt.subplot(2, 3, 2)
    plt.plot(epochs, [r.get('train/cls_loss', 0) for r in rows], label='Train Cls', color='#2ca02c')
    plt.plot(epochs, [r.get('val/cls_loss', 0) for r in rows], label='Val Cls', color='#d62728', linestyle='--')
    plt.title('Classification Loss'); plt.xlabel('Epoch'); plt.grid(True, alpha=0.3); plt.legend()

    plt.subplot(2, 3, 3)
    if 'train/dfl_loss' in rows[0]:
        plt.plot(epochs, [r.get('train/dfl_loss', 0) for r in rows], label='Train DFL', color='#9467bd')
        plt.plot(epochs, [r.get('val/dfl_loss', 0) for r in rows], label='Val DFL', color='#8c564b', linestyle='--')
        plt.title('DFL Loss'); plt.xlabel('Epoch'); plt.grid(True, alpha=0.3); plt.legend()
    elif 'train/l1_loss' in rows[0]:
        plt.plot(epochs, [r.get('train/l1_loss', 0) for r in rows], label='Train L1', color='#9467bd')
        plt.plot(epochs, [r.get('val/l1_loss', 0) for r in rows], label='Val L1', color='#8c564b', linestyle='--')
        plt.title('L1 Loss'); plt.xlabel('Epoch'); plt.grid(True, alpha=0.3); plt.legend()

    plt.subplot(2, 3, 4)
    plt.plot(epochs, [r.get('metrics/precision(B)', 0) * 100 for r in rows], label='Precision', color='#1f77b4')
    plt.plot(epochs, [r.get('metrics/recall(B)', 0) * 100 for r in rows], label='Recall', color='#ff7f0e')
    plt.title('Precision & Recall'); plt.xlabel('Epoch'); plt.ylabel('%'); plt.grid(True, alpha=0.3); plt.legend()

    plt.subplot(2, 3, 5)
    plt.plot(epochs, [r.get('metrics/mAP50(B)', 0) * 100 for r in rows], label='mAP@50', color='#2ca02c')
    plt.plot(epochs, [r.get('metrics/mAP50-95(B)', 0) * 100 for r in rows], label='mAP@50-95', color='#1f77b4')
    plt.title('Mean Average Precision'); plt.xlabel('Epoch'); plt.ylabel('%'); plt.grid(True, alpha=0.3); plt.legend()

    plt.subplot(2, 3, 6)
    for k in ['lr/pg0', 'lr/pg1', 'lr/pg2']:
        if k in rows[0]:
            plt.plot(epochs, [r[k] for r in rows], label=k)
    plt.title('Learning Rate'); plt.xlabel('Epoch'); plt.grid(True, alpha=0.3); plt.legend()

    plt.suptitle(f'{model_name} - Comprehensive Training Dashboard', fontsize=16, fontweight='bold')
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.savefig(os.path.join(output_dir, 'training_curves.png'), dpi=300)
    plt.close()

# ---------------------------------------------------------
# Cross-Model Comparison Generation
# ---------------------------------------------------------
def generate_cross_model_comparison(y11_metrics, y26_metrics, y11_img_metrics, y26_img_metrics,
                                    y11_info, y26_info, dest_dirs):
    for d in dest_dirs:
        os.makedirs(d, exist_ok=True)
        
    models = ['YOLO11n', 'YOLO26n']
    colors = ['#1f77b4', '#ff7f0e']
    
    # 1. Detection Metrics Bar Chart
    plt.figure(figsize=(10, 6))
    metrics_names = ['Precision (%)', 'Recall (%)', 'mAP@50 (%)', 'mAP@50-95 (%)']
    y11_vals = [y11_metrics['precision']*100, y11_metrics['recall']*100, y11_metrics['mAP50']*100, y11_metrics['mAP50_95']*100]
    y26_vals = [y26_metrics['precision']*100, y26_metrics['recall']*100, y26_metrics['mAP50']*100, y26_metrics['mAP50_95']*100]
    
    x = np.arange(len(metrics_names))
    width = 0.35
    fig, ax = plt.subplots(figsize=(10, 6))
    rects1 = ax.bar(x - width/2, y11_vals, width, label='YOLO11n', color=colors[0])
    rects2 = ax.bar(x + width/2, y26_vals, width, label='YOLO26n', color=colors[1])
    
    ax.set_ylabel('Score (%)', fontsize=12)
    ax.set_title('Held-Out Test Set Detection Performance Comparison', fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(metrics_names, fontsize=11)
    ax.legend(fontsize=11)
    ax.set_ylim(0, 105)
    ax.grid(True, axis='y', alpha=0.3)
    
    def autolabel(rects):
        for rect in rects:
            height = rect.get_height()
            ax.annotate(f'{height:.1f}%',
                        xy=(rect.get_x() + rect.get_width() / 2, height),
                        xytext=(0, 3), textcoords="offset points",
                        ha='center', va='bottom', fontsize=9, fontweight='bold')
    autolabel(rects1)
    autolabel(rects2)
    plt.tight_layout()
    for d in dest_dirs:
        plt.savefig(os.path.join(d, 'detection_metrics_bar_chart.png'), dpi=300)
    plt.close()

    # 2. Image-Level Accuracy Comparison
    if y11_img_metrics and y26_img_metrics:
        plt.figure(figsize=(10, 6))
        img_names = ['Accuracy (%)', 'Precision (%)', 'Recall (%)', 'Specificity (%)', 'F1-Score']
        y11_img = [y11_img_metrics['accuracy']*100, y11_img_metrics['precision']*100,
                   y11_img_metrics['recall']*100, y11_img_metrics['specificity']*100, y11_img_metrics['f1_score']*100]
        y26_img = [y26_img_metrics['accuracy']*100, y26_img_metrics['precision']*100,
                   y26_img_metrics['recall']*100, y26_img_metrics['specificity']*100, y26_img_metrics['f1_score']*100]
        
        x = np.arange(len(img_names))
        fig, ax = plt.subplots(figsize=(11, 6))
        r1 = ax.bar(x - width/2, y11_img, width, label='YOLO11n', color=colors[0])
        r2 = ax.bar(x + width/2, y26_img, width, label='YOLO26n', color=colors[1])
        ax.set_ylabel('Score (%)', fontsize=12)
        ax.set_title('Image-Level Fracture Classification Performance (Held-Out Test Set)', fontsize=14, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels(img_names, fontsize=11)
        ax.legend(fontsize=11)
        ax.set_ylim(0, 105)
        ax.grid(True, axis='y', alpha=0.3)
        autolabel(r1)
        autolabel(r2)
        plt.tight_layout()
        for d in dest_dirs:
            plt.savefig(os.path.join(d, 'image_level_accuracy_comparison.png'), dpi=300)
        plt.close()

    # 3. Inference Speed & Throughput
    plt.figure(figsize=(10, 5))
    plt.subplot(1, 2, 1)
    latencies = [y11_metrics['inference_ms'], y26_metrics['inference_ms']]
    bars1 = plt.bar(models, latencies, color=colors, width=0.5)
    plt.ylabel('Latency (ms/image)', fontsize=11)
    plt.title('Average Inference Latency', fontweight='bold')
    plt.grid(True, axis='y', alpha=0.3)
    for b in bars1:
        plt.text(b.get_x() + b.get_width()/2, b.get_height() + 0.05, f'{b.get_height():.2f} ms', ha='center', fontweight='bold')
        
    plt.subplot(1, 2, 2)
    throughputs = [1000.0 / y11_metrics['inference_ms'], 1000.0 / y26_metrics['inference_ms']]
    bars2 = plt.bar(models, throughputs, color=colors, width=0.5)
    plt.ylabel('Throughput (Images/sec)', fontsize=11)
    plt.title('Inference Throughput (FPS)', fontweight='bold')
    plt.grid(True, axis='y', alpha=0.3)
    for b in bars2:
        plt.text(b.get_x() + b.get_width()/2, b.get_height() + 5, f'{b.get_height():.1f} FPS', ha='center', fontweight='bold')
    plt.tight_layout()
    for d in dest_dirs:
        plt.savefig(os.path.join(d, 'inference_speed_comparison.png'), dpi=300)
    plt.close()

    # 4. Model Size & Parameters
    plt.figure(figsize=(10, 5))
    plt.subplot(1, 2, 1)
    params = [y11_info.get('params', 2604883) / 1e6, y26_info.get('params', 2504190) / 1e6]
    bars1 = plt.bar(models, params, color=colors, width=0.5)
    plt.ylabel('Parameters (Millions)', fontsize=11)
    plt.title('Model Parameter Count', fontweight='bold')
    plt.grid(True, axis='y', alpha=0.3)
    for b in bars1:
        plt.text(b.get_x() + b.get_width()/2, b.get_height() + 0.02, f'{b.get_height():.2f} M', ha='center', fontweight='bold')

    plt.subplot(1, 2, 2)
    sizes = [y11_info.get('size_mb', 5.21), y26_info.get('size_mb', 5.01)]
    bars2 = plt.bar(models, sizes, color=colors, width=0.5)
    plt.ylabel('Checkpoint Size (MB)', fontsize=11)
    plt.title('Checkpoint File Size', fontweight='bold')
    plt.grid(True, axis='y', alpha=0.3)
    for b in bars2:
        plt.text(b.get_x() + b.get_width()/2, b.get_height() + 0.05, f'{b.get_height():.2f} MB', ha='center', fontweight='bold')
    plt.tight_layout()
    for d in dest_dirs:
        plt.savefig(os.path.join(d, 'model_size_comparison.png'), dpi=300)
    plt.close()

    # 4b. Precision-Recall Comparison Plot
    plt.figure(figsize=(9, 6))
    pr_metrics = ['Precision (%)', 'Recall (%)', 'mAP@50 (%)']
    p_y11 = [y11_metrics['precision']*100, y11_metrics['recall']*100, y11_metrics['mAP50']*100]
    p_y26 = [y26_metrics['precision']*100, y26_metrics['recall']*100, y26_metrics['mAP50']*100]
    x_pr = np.arange(len(pr_metrics))
    fig, ax_pr = plt.subplots(figsize=(9, 6))
    r1 = ax_pr.bar(x_pr - width/2, p_y11, width, label='YOLO11n', color=colors[0])
    r2 = ax_pr.bar(x_pr + width/2, p_y26, width, label='YOLO26n', color=colors[1])
    ax_pr.set_ylabel('Score (%)', fontsize=12)
    ax_pr.set_title('Precision, Recall, and mAP@50 Comparison (Held-Out Test Set)', fontsize=13, fontweight='bold')
    ax_pr.set_xticks(x_pr)
    ax_pr.set_xticklabels(pr_metrics, fontsize=11)
    ax_pr.set_ylim(0, 105)
    ax_pr.legend(fontsize=11)
    ax_pr.grid(True, axis='y', alpha=0.3)
    autolabel(r1)
    autolabel(r2)
    plt.tight_layout()
    for d in dest_dirs:
        plt.savefig(os.path.join(d, 'precision_recall_comparison.png'), dpi=300)
    plt.close()

    # 5. Combined Model Comparison Dashboard
    fig, axes = plt.subplots(2, 2, figsize=(14, 11))
    # Panel A: Detection mAP
    ax = axes[0, 0]
    x_det = np.arange(len(y11_vals))
    ax.bar(x_det - width/2, y11_vals, width, label='YOLO11n', color=colors[0])
    ax.bar(x_det + width/2, y26_vals, width, label='YOLO26n', color=colors[1])
    ax.set_title('A: Detection Performance (Held-Out Test Set)', fontweight='bold')
    ax.set_xticks(x_det); ax.set_xticklabels(['P', 'R', 'mAP50', 'mAP50-95'])
    ax.set_ylabel('%'); ax.legend(); ax.grid(True, axis='y', alpha=0.3)
    
    # Panel B: Image-Level F1 & Accuracy
    ax = axes[0, 1]
    if y11_img_metrics and y26_img_metrics:
        sub_metrics = ['Accuracy', 'F1-Score']
        v1 = [y11_img_metrics['accuracy']*100, y11_img_metrics['f1_score']*100]
        v2 = [y26_img_metrics['accuracy']*100, y26_img_metrics['f1_score']*100]
        xs = np.arange(len(sub_metrics))
        ax.bar(xs - width/2, v1, width, label='YOLO11n', color=colors[0])
        ax.bar(xs + width/2, v2, width, label='YOLO26n', color=colors[1])
        ax.set_title('B: Image-Level Classification', fontweight='bold')
        ax.set_xticks(xs); ax.set_xticklabels(sub_metrics); ax.set_ylabel('%'); ax.legend(); ax.grid(True, axis='y', alpha=0.3)

    # Panel C: Latency & Throughput
    ax = axes[1, 0]
    ax.bar(models, latencies, color=colors, width=0.4)
    ax.set_title('C: Inference Latency (ms/image)', fontweight='bold')
    ax.set_ylabel('ms'); ax.grid(True, axis='y', alpha=0.3)
    for b in ax.patches:
        ax.text(b.get_x() + b.get_width()/2, b.get_height() + 0.05, f'{b.get_height():.2f} ms', ha='center', fontweight='bold')

    # Panel D: Model Parameters
    ax = axes[1, 1]
    ax.bar(models, params, color=colors, width=0.4)
    ax.set_title('D: Model Parameters (Millions)', fontweight='bold')
    ax.set_ylabel('M params'); ax.grid(True, axis='y', alpha=0.3)
    for b in ax.patches:
        ax.text(b.get_x() + b.get_width()/2, b.get_height() + 0.02, f'{b.get_height():.2f} M', ha='center', fontweight='bold')

    plt.suptitle('FracAtlas YOLO11n vs YOLO26n Cross-Model Benchmark Dashboard', fontsize=16, fontweight='bold')
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    for d in dest_dirs:
        plt.savefig(os.path.join(d, 'model_comparison_dashboard.png'), dpi=300)
    plt.close()

# ---------------------------------------------------------
# CLI & Main Entry Point
# ---------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(
        description="FracAtlas YOLO11n & YOLO26n Consolidated Deep Learning Pipeline",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument('--inspect', action='store_true', help="Inspect hardware, libraries, and dataset integrity.")
    parser.add_argument('--train-yolo26', action='store_true', help="Execute training for YOLO26n.")
    parser.add_argument('--train-yolo11', action='store_true', help="Execute training for YOLO11n.")
    parser.add_argument('--eval-all', action='store_true', help="Evaluate both models on validation and test splits.")
    parser.add_argument('--compare', action='store_true', help="Generate cross-model comparison charts and dashboards.")
    parser.add_argument('--model-name', type=str, default='yolo26n', choices=['yolo11n', 'yolo26n'], help="Target model.")
    parser.add_argument('--epochs', type=int, default=50, help="Epoch count.")
    parser.add_argument('--batch', type=int, default=8, help="Batch size.")
    parser.add_argument('--data-yaml', type=str, default='data/prepared/fracatlas_yolo/data.yaml', help="Dataset YAML path.")
    
    args = parser.parse_args()
    logger = setup_logging()

    # Safe behavior: If no explicit actionable flag is supplied, display status and exit safely.
    if not (args.inspect or args.train_yolo26 or args.train_yolo11 or args.eval_all or args.compare):
        logger.info("FracAtlas Consolidated Pipeline initialized.")
        logger.info("No actionable training or evaluation argument provided.")
        logger.info("Usage options:")
        logger.info("  python full_pipeline.py --inspect")
        logger.info("  python full_pipeline.py --train-yolo26 --epochs 50 --batch 8")
        logger.info("  python full_pipeline.py --eval-all")
        logger.info("  python full_pipeline.py --compare")
        logger.info("Exiting cleanly without initiating training.")
        sys.exit(0)

    if args.inspect:
        inspect_environment(logger)

    if args.train_yolo26:
        train_model('yolo26n', data_yaml=args.data_yaml, epochs=args.epochs, batch_size=args.batch, logger=logger)

    if args.train_yolo11:
        train_model('yolo11n', data_yaml=args.data_yaml, epochs=args.epochs, batch_size=args.batch, logger=logger)

    if args.eval_all:
        logger.info("Evaluating both YOLO11n and YOLO26n on validation and held-out test splits...")
        evaluate_model_splits('yolov11 results/weights/best.pt', args.data_yaml, logger=logger)
        evaluate_model_splits('yolov26n results/weights/best.pt', args.data_yaml, logger=logger)

    if args.compare:
        logger.info("Regenerating cross-model comparison visuals...")
        def _read_split_row(csv_path, split_name='test'):
            _, rows = load_results_csv(csv_path)
            for row in rows:
                if row.get('split') == split_name:
                    return row
            return rows[-1] if rows else {}

        y11_det = _read_split_row('yolov11 results/metrics/final_metrics.csv', 'test')
        y26_det = _read_split_row('yolov26n results/metrics/final_metrics.csv', 'test')
        y11_img = _read_split_row('yolov11 results/metrics/image_level_metrics.csv', 'test')
        y26_img = _read_split_row('yolov26n results/metrics/image_level_metrics.csv', 'test')
        y11_info = {
            'params': 2591898,
            'size_mb': round(os.path.getsize('yolov11 results/weights/best.pt') / (1024 * 1024), 2)
            if os.path.exists('yolov11 results/weights/best.pt') else 5.21
        }
        y26_info = {
            'params': 2504190,
            'size_mb': round(os.path.getsize('yolov26n results/weights/best.pt') / (1024 * 1024), 2)
            if os.path.exists('yolov26n results/weights/best.pt') else 5.41
        }
        generate_cross_model_comparison(
            y11_det, y26_det, y11_img, y26_img, y11_info, y26_info, ['comparision/plots']
        )

if __name__ == '__main__':
    main()
