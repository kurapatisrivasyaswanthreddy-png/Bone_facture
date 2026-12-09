# FracAtlas Bone Fracture Detection: YOLO11n vs. YOLO26n

A deep learning object detection and clinical triage benchmarking pipeline for musculoskeletal bone fracture detection on the **FracAtlas** X-ray dataset, comparing **YOLO11n** (Decoupled Head + DFL + NMS) against **YOLO26n** (End-to-End NMS-Free Dual Head).

---

## Key Features

- **End-to-End Pipeline (`full_pipeline.py`)**: Unified CLI for hardware/environment inspection, model training with automatic CUDA OOM batch-size fallback, checkpoint resumption, validation/test evaluation, image-level fracture triage threshold calibration, and cross-model comparison plots.
- **Modular Training & Evaluation (`scripts/`)**: Dedicated training, evaluation, and diagnostic plotting modules for both `YOLO11n` and `YOLO26n`.
- **Clinical Image-Level Triage**: Calibrates the optimal confidence threshold ($\tau^*$) on the validation split to maximize F1-score, then evaluates frozen sensitivity, specificity, precision, and accuracy on the held-out test split.
- **Comprehensive Visual & Metric Deliverables**: Pre-generated diagnostic plots, confusion matrices, prediction galleries, and machine-readable CSV benchmarks in `yolov11 results/`, `yolov26n results/`, and `comparision/`.

---

## Benchmark Results Summary (Held-Out Test Set: 2,033 Images)

| Metric | YOLO11n (Baseline) | YOLO26n (Candidate) |
| :--- | :---: | :---: |
| **Parameters** | 2,591,898 (2.59M) | **2,504,190 (2.50M)** |
| **Test Precision** | 90.91% | **92.58%** |
| **Test Recall** | 85.55% | **85.60%** |
| **Test mAP@50** | 93.03% | **93.25%** |
| **Test mAP@50-95** | **54.04%** | 53.99% |
| **Batched GPU Latency (b=8)** | 3.72 ms/img (268.8 FPS) | **3.65 ms/img (274.0 FPS)** |
| **Image-Level Accuracy** | **95.38%** | 94.34% |
| **Clinical Sensitivity (Recall)** | 96.61% (46 missed) | **97.27% (37 missed)** |
| **Clinical Specificity** | **92.92%** (48 false alarms) | 88.50% (78 false alarms) |
| **Image-Level F1-Score** | **0.9653** | 0.9582 |

See [comparision/reports/final_comparison_report.md](comparision/reports/final_comparison_report.md) for the full technical analysis.

---

## Technology Stack

- **Language**: Python 3.10+
- **Deep Learning & Detection**: PyTorch, Ultralytics (`YOLO11n`, `YOLO26n`)
- **Data & Image Processing**: NumPy, OpenCV (`cv2`), Pillow (`PIL`), PyYAML
- **Visualization**: Matplotlib

---

## Installation

1. **Clone the repository:**
   ```bash
   git clone https://github.com/kurapatisrivasyaswanthreddy-png/Bone_facture.git
   cd Bone_facture
   ```

2. **Create and activate a virtual environment (recommended):**
   ```bash
   python -m venv .venv
   # Windows:
   .venv\Scripts\activate
   # Linux/macOS:
   source .venv/bin/activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

---

## Dataset Setup

The full FracAtlas image dataset (~31 GB) is excluded from Git due to repository size limits. To run training or evaluation:

1. Place the prepared YOLO-format dataset under `data/prepared/fracatlas_yolo/` with `images/{train,val,test}` and `labels/{train,val,test}`.
2. Verify `data/prepared/fracatlas_yolo/data.yaml` points to your local dataset directory:
   ```yaml
   path: C:/bone/data/prepared/fracatlas_yolo
   train: images/train
   val: images/val
   test: images/test
   nc: 1
   names:
     0: fracture
   ```

---

## Execution Instructions

### Consolidated Pipeline (`full_pipeline.py`)
```bash
# Inspect hardware and environment
python full_pipeline.py --inspect

# Train YOLO26n or YOLO11n
python full_pipeline.py --train-yolo26 --epochs 50 --batch 8
python full_pipeline.py --train-yolo11 --epochs 50 --batch 8

# Evaluate both models on validation and held-out test splits
python full_pipeline.py --eval-all

# Regenerate cross-model comparison plots
python full_pipeline.py --compare
```

### Single X-Ray Inference (`predict.py`)
```bash
# Run fracture detection with calibrated threshold (tau*=0.16 for YOLO26n, 0.23 for YOLO11n)
python predict.py --image path/to/xray.png --model yolo26n

# Save annotated output and print JSON
python predict.py --image path/to/xray.png --model yolo11n --save-dir outputs --json
```
> **Research Disclaimer:** This software is an experimental research system and is **not** a clinically validated medical diagnostic device.

### Modular Scripts (`scripts/`)
```bash
# Train models individually
python scripts/train_yolo11.py --epochs 50 --batch 8
python scripts/train_yolo26.py --epochs 50 --batch 8

# Evaluate with image-level clinical threshold calibration
python scripts/yolo11/evaluate.py --image-level
python scripts/yolo26/evaluate.py --image-level

# Generate full diagnostic plot suite
python scripts/generate_plots.py
```

---

## Project Folder Structure

```text
├── full_pipeline.py                 # Consolidated CLI pipeline
├── requirements.txt                 # Python dependencies
├── dataset.csv                      # Dataset metadata index
├── data/
│   └── prepared/fracatlas_yolo/
│       └── data.yaml                # YOLO dataset configuration
├── models/                          # Saved model weights (.pt)
├── scripts/
│   ├── train_yolo11.py              # YOLO11n training entry point
│   ├── train_yolo26.py              # YOLO26n training entry point
│   ├── generate_plots.py            # Diagnostic & comparison plotting suite
│   ├── yolo11/                      # YOLO11n train, evaluate, visualize modules
│   └── yolo26/                      # YOLO26n train, evaluate, visualize modules
├── yolov11 results/                 # YOLO11n metrics, plots, predictions, weights
├── yolov26n results/                # YOLO26n metrics, plots, predictions, weights
└── comparision/                     # Cross-model benchmarks, plots, and reports
```

---

## Visual Benchmarks

- **Benchmark Dashboard**: `comparision/plots/model_comparison_dashboard.png`
- **Detection Metrics**: `comparision/plots/detection_metrics_bar_chart.png`
- **Image-Level Clinical Accuracy**: `comparision/plots/image_level_accuracy_comparison.png`
- **Inference Speed & Throughput**: `comparision/plots/inference_speed_comparison.png`
