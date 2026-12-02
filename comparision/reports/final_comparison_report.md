# FracAtlas Comprehensive Model Comparison: YOLO11n vs. YOLO26n

## 1. Executive Summary

This study presents a rigorous head-to-head empirical comparison between **YOLO11n** (baseline nano detection model) and **YOLO26n** (next-generation dual-head nano detection model) on the **FracAtlas bone fracture dataset**. Both models completed 50 full training epochs using identical dataset splits, hardware configurations (NVIDIA GeForce RTX 3050 6GB Laptop GPU), hyperparameters, and evaluation protocols.

The findings establish clear trade-offs across object-level detection, clinical image-level classification, and computational throughput:

- **Detection Precision:** **YOLO26n** outperforms YOLO11n on the frozen held-out test split, achieving **92.58%** vs **90.91%** (+1.67% absolute improvement).
- **Detection mAP@50:** **YOLO26n** achieved **93.25%** vs **93.03%** (+0.22% absolute improvement).
- **Clinical Sensitivity:** In image-level emergency triage classification, **YOLO26n catches 9 more fractures** than YOLO11n (reducing false negatives from 46 to 37 cases, a **19.6% reduction in missed fractures**), achieving a clinical sensitivity of **97.27%**.
- **Model Efficiency & Speed:** **YOLO26n is 3.38% lighter** (2,504,190 vs 2,591,898 parameters) and faster in GPU inference (3.65 ms vs 3.72 ms in batch mode; 13.77 ms vs 17.16 ms end-to-end streaming per image).
- **Clinical Specificity & Image Accuracy:** **YOLO11n** exhibits higher image-level specificity (**92.92%** vs **88.50%**) and fewer false alarms (48 vs 78), giving it a slightly higher overall image-level accuracy (**95.38%** vs **94.34%**).

---

## 2. Dataset and Experimental Setup

### Dataset Partitioning (FracAtlas)
The dataset was partitioned using a stratified patient-level protocol preserving class balance and limb diversity across train, validation, and test sets:
- **Total Images:** 20,327 images
- **Train Set (70%):** 14,229 images (9,485 fractured, 4,744 normal)
- **Validation Set (20%):** 4,065 images (2,710 fractured, 1,355 normal)
- **Held-Out Test Set (10%):** 2,033 images (1,355 fractured, 678 normal; 1,792 fracture instances)

### Hardware & Environment
- **GPU:** NVIDIA GeForce RTX 3050 6GB Laptop GPU
- **Compute Platform:** CUDA 12.4, PyTorch 2.6.0+cu124
- **Framework:** Ultralytics 8.4.177
- **Training Parameters:** 50 epochs, batch size 8, image resolution 640x640, mixed precision (AMP fp16), AdamW optimizer (lr0=0.002, lrf=0.01).

---

## 3. Side-by-Side Model Comparison Table

| Metric / Dimension | YOLO11n (Baseline) | YOLO26n (Candidate) | Winner / Advantage |
| :--- | :--- | :--- | :--- |
| **Model Checkpoint Path** | `yolov11 results/weights/best.pt` | `yolov26n results/weights/best.pt` | Verified on disk |
| **Architectural Head** | Decoupled Head + DFL + NMS | End-to-End Dual Head (NMS-free) | **YOLO26n** (no test NMS) |
| **Total Layers** | 238 | 260 | YOLO11n (shallower) |
| **Model Parameters** | 2,591,898 (2.59M) | 2,504,190 (2.50M) | **YOLO26n** (-3.38% lighter) |
| **Weights File Size** | 5.21 MB (5,214,037 bytes) | 5.41 MB (5,412,222 bytes) | **YOLO11n** (slightly smaller file) |
| **Best Checkpoint Epoch** | Epoch 48 / 50 | Epoch 42 / 50 | YOLO26n reached optimum earlier |
| **Total Training Duration** | 246.3 min (14,778 s) | 247.33 min (14,840 s) | Virtually identical (~1 min diff) |
| **Validation Precision** | 91.69% | 92.09% | **YOLO26n** (+0.40%) |
| **Validation Recall** | 86.27% | 85.29% | **YOLO11n** (+0.98%) |
| **Validation mAP@50** | 93.46% | 93.20% | **YOLO11n** (+0.26%) |
| **Validation mAP@50-95** | 53.70% | 54.46% | **YOLO26n** (+0.76%) |
| **Test Precision (Held-Out)** | 90.91% | **92.58%** | **YOLO26n** (+1.67%) |
| **Test Recall (Held-Out)** | 85.55% | **85.60%** | **YOLO26n** (+0.05%) |
| **Test mAP@50 (Held-Out)** | 93.03% | **93.25%** | **YOLO26n** (+0.22%) |
| **Test mAP@50-95 (Held-Out)** | **54.04%** | 53.99% | **YOLO11n** (+0.05%) |
| **Batched GPU Latency (b=8)** | 3.72 ms / img (268.8 FPS) | **3.65 ms / img (274.0 FPS)** | **YOLO26n** (1.88% faster) |
| **Single-Image Latency (b=1)** | 17.16 ms / img (58.3 FPS) | **13.77 ms / img (72.6 FPS)** | **YOLO26n** (24.5% higher FPS) |
| **Calibrated Image Cutoff (τ*)**| 0.230 | 0.160 | Calibrated on Val Split |
| **Clinical Sensitivity (Recall)**| 96.61% (1,309 / 1,355) | **97.27% (1,318 / 1,355)** | **YOLO26n** (+0.66%, 9 fewer misses)|
| **False Negatives (Missed)** | 46 cases | **37 cases** | **YOLO26n** (19.6% fewer misses) |
| **Clinical Specificity** | **92.92% (630 / 678)** | 88.50% (600 / 678) | **YOLO11n** (+4.42%, fewer alarms)|
| **False Positives (Alarms)** | **48 cases** | 78 cases | **YOLO11n** (30 fewer false alarms) |
| **Image-Level Accuracy** | **95.38% (1,939 / 2,033)** | 94.34% (1,918 / 2,033) | **YOLO11n** (+1.04%) |
| **Image-Level F1-Score** | **0.9653** | 0.9582 | **YOLO11n** (+0.0071) |
| **Overfitting Audit** | Passed (Optimal generalization)| Passed (Optimal generalization)| Both safe |

---

## 4. In-Depth Metric Analysis

### 4.1 Bounding-Box Detection Performance
- **Precision:** YOLO26n demonstrates superior localization precision (+1.67% on test). The end-to-end one-to-one bipartite matching head reduces false duplicate bounding boxes near complex joint structures.
- **Recall & mAP@50:** Both models exhibit exceptional localization ability with over 93% mAP@50. YOLO26n edges out YOLO11n by +0.22% on the held-out test split (93.25% vs 93.03%).

### 4.2 Clinical Triage & Image-Level Classification
In medical imaging, missed diagnoses (False Negatives) carry severe clinical liability (delayed surgery, chronic deformity). 
- **YOLO26n achieves a remarkable 97.27% sensitivity**, detecting 1,318 out of 1,355 fractured test cases and missing only 37 cases.
- **YOLO11n achieves 96.61% sensitivity** (missing 46 cases), but exhibits higher specificity (92.92% vs 88.50%) with 48 false alarms compared to YOLO26n's 78.
- For high-volume automated emergency room triage where radiologist screening is mandatory, **YOLO26n provides superior safety** by minimizing missed fractures.

### 4.3 Inference Latency and Hardware Profiling
Latency was profiled on the dedicated NVIDIA GeForce RTX 3050 6GB Laptop GPU:
1. **Batched Inference (Val/Test splits, batch=8):**
   - YOLO11n: 3.72 ms inference latency (268.8 FPS).
   - YOLO26n: 3.65 ms inference latency (274.0 FPS).
2. **Streaming Single-Image End-to-End Pipeline (batch=1):**
   - YOLO11n: Preprocess 1.19 ms, Inference 15.01 ms, Postprocess 0.96 ms -> Total: 17.16 ms (58.3 FPS).
   - YOLO26n: Preprocess 1.14 ms, Inference 11.73 ms, Postprocess 0.90 ms -> Total: 13.77 ms (72.6 FPS).
- YOLO26n achieves **24.5% higher throughput** in single-image streaming due to its streamlined architecture and NMS-free inference pipeline.

---

## 5. Overfitting & Convergence Audit

Neither model experienced sustained overfitting:
- **Loss Progression:** Both training box loss and classification loss steadily declined across 50 epochs.
- **Validation Loss Stability:** Validation box and classification losses leveled off into an optimal plateau between epochs 35 and 50 without divergent spikes.
- **Optimal Checkpoint Selection:**
  - YOLO11n peaked at Epoch 48.
  - YOLO26n peaked at Epoch 42.

---

## 6. Deliverable Artifacts & File Links

All comparison deliverables are organized in `comparision/`:

- **Metrics CSVs:**
  - Model Comparison: `comparision/metrics/model_comparison.csv`
  - Validation Split: `comparision/metrics/validation_comparison.csv`
  - Held-Out Test Split: `comparision/metrics/test_comparison.csv`
- **Plots:**
  - `comparision/plots/`
- **Predictions:**
  - `comparision/predictions/`
