#!/usr/bin/env python3
"""
YOLO26n Training Module for FracAtlas Fracture Detection
Handles model training with AdamW, AMP, end-to-end NMS-free dual head,
L1 auxiliary regression loss tracking, automatic batch fallback, and checkpoint resumption.
"""

import os
import sys
import time
import logging
import argparse
import torch
from ultralytics import YOLO

def setup_logger():
    os.makedirs('logs', exist_ok=True)
    log_file = os.path.join('logs', 'yolo26n_training.log')
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s [%(levelname)s] %(message)s',
        handlers=[
            logging.FileHandler(log_file, mode='a', encoding='utf-8'),
            logging.StreamHandler(sys.stdout)
        ]
    )
    return logging.getLogger("TrainYOLO26n")

def check_hardware(logger):
    cuda_avail = torch.cuda.is_available()
    device = 'cpu'
    if cuda_avail:
        gpu_name = torch.cuda.get_device_name(0)
        vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        logger.info(f"CUDA Available: True | Device: {gpu_name} ({vram_gb:.2f} GB VRAM)")
        device = 0
    else:
        logger.warning("CUDA Not Available! Operating in CPU mode.")
    return device

def find_checkpoint():
    candidates = [
        os.path.join('yolov26n results', 'weights', 'last.pt'),
        os.path.join('runs', 'detect', 'runs', 'yolo26n', 'weights', 'last.pt'),
        os.path.join('runs', 'yolo26n', 'weights', 'last.pt'),
        os.path.join('runs', 'detect', 'yolo26n', 'weights', 'last.pt')
    ]
    for c in candidates:
        if os.path.exists(c) and os.path.getsize(c) > 1000:
            return c
    return None

def train(data_yaml='data/prepared/fracatlas_yolo/data.yaml',
          epochs=50, batch_size=8, resume=True, logger=None):
    if logger is None:
        logger = setup_logger()
    logger.info("=== Starting YOLO26n Training Pipeline ===")

    device = check_hardware(logger)
    if not os.path.exists(data_yaml):
        raise FileNotFoundError(f"Dataset YAML missing at: {data_yaml}")

    chk = find_checkpoint() if resume else None
    if chk:
        logger.info(f"Resuming YOLO26n from checkpoint: {chk}")
        model = YOLO(chk)
        resume_flag = True
    else:
        logger.info("Initializing candidate YOLO26n from 'yolo26n.pt'...")
        model = YOLO('yolo26n.pt')
        resume_flag = False

    workers = 2 if os.name == 'nt' else 4
    train_args = {
        'data': os.path.abspath(data_yaml),
        'epochs': epochs,
        'imgsz': 640,
        'optimizer': 'AdamW',
        'lr0': 0.001,
        'lrf': 0.01,
        'weight_decay': 0.0005,
        'cos_lr': True,
        'warmup_epochs': 3.0,
        'patience': 15,
        'seed': 42,
        'deterministic': True,
        'amp': True,
        'device': device,
        'workers': workers,
        'project': 'runs',
        'name': 'yolo26n',
        'exist_ok': True,
        'resume': resume_flag
    }

    # Requested size first, then only smaller ones, so the last entry is always tried
    batch_candidates = [batch_size] + [size for size in (4, 2) if size < batch_size]
    train_results = None

    for b in batch_candidates:
        train_args['batch'] = b
        logger.info(f"Attempting training with batch size = {b}...")
        try:
            start_t = time.time()
            train_results = model.train(**train_args)
            dur = time.time() - start_t
            logger.info(f"YOLO26n training completed successfully in {dur/60:.2f} min ({dur:.1f} s).")
            break
        except torch.cuda.OutOfMemoryError as oom:
            logger.warning(f"CUDA OOM with batch size {b}: {oom}")
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            if b == batch_candidates[-1]:
                raise
            logger.info("Falling back to smaller batch size...")
        except Exception as e:
            logger.error(f"Training failed: {e}", exc_info=True)
            raise

    return train_results

def main():
    parser = argparse.ArgumentParser(description="Train YOLO26n on FracAtlas")
    parser.add_argument('--data-yaml', type=str, default='data/prepared/fracatlas_yolo/data.yaml')
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--batch', type=int, default=8)
    parser.add_argument('--no-resume', action='store_true')
    args = parser.parse_args()

    train(data_yaml=args.data_yaml, epochs=args.epochs, batch_size=args.batch, resume=not args.no_resume)

if __name__ == '__main__':
    main()
