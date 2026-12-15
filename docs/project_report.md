# Road Damage Detection & Maintenance Prioritisation (RoadVision AI)

## 1. Abstract
Road infrastructure deterioration—including cracks, dry potholes, waterlogged potholes, and surface spalling—poses serious safety hazards and increases vehicle and municipal maintenance costs. Conventional manual road surveys are slow, subjective, and inconsistent. Inspired by the WACV 2026 foundation work *RoadBench / RoadCLIP* (which achieved 78.6% zero-shot classification accuracy using Vision-Language contrastive learning), this project presents **RoadVision AI**, an end-to-end automated road damage classification, explainability, and GIS maintenance prioritisation system. We curate a deduplicated, leak-free multi-source dataset of **2,670 pavement defect crops** across four distress categories (`crack`, `pothole`, `waterlogged_pothole`, `surface_damage`) using `StratifiedGroupKFold`. We implement the base paper's `RoadCLIP-DaPE` paradigm alongside attention-augmented CNNs (`ResNet50+CBAM`, `DenseNet121+SpatialAttention`, `BiFPN+DySnake-Strip`) and our proposed `RoadVisionPlus` architecture. Our calibrated top-3 ensemble (**RoadVision-Ensemble**) achieves **91.69% test accuracy**, **88.22% macro F1-score**, **92.02% weighted F1-score**, and **98.19% ROC-AUC (OvR)**, surpassing the 90% operational target. The trained model is deployed via a decoupled **Flask REST API** with Swagger documentation, Grad-CAM visual localization, SHAP geometric feature attribution, and a **React + Vite** web application featuring live camera/image inspection and a GIS maintenance priority dashboard.

---

## 2. Introduction
Automated pavement distress assessment enables municipalities and highway authorities to prioritize repairs before minor cracks evolve into hazardous potholes. While deep learning detectors and vision-language models have advanced road inspection, two practical gaps remain:
1. **Accuracy vs. Operational Readiness:** Zero-shot vision-language models such as RoadCLIP achieve 78.6% on RoadBench (and 74.3% cross-dataset on TD-RD), leaving an operational reliability gap below the 90% threshold.
2. **Actionable Maintenance Prioritisation:** Classification alone does not tell civil engineers *where* to dispatch crews first. Combining defect severity weights, model confidence, Grad-CAM spatial defect extent, and GPS coordinates bridges detection with maintenance planning.

---

## 3. Literature Review
- **RDD2020 & RDD2022 (Arya et al., 2021, 2024):** Multi-national smartphone/vehicle-mounted road damage benchmarks covering longitudinal cracks, transverse cracks, alligator cracking, and potholes across 47,420 images.
- **YOLO Series & Attention Detectors (YOLOv8, YOLOv10, TD-YOLOv10, 2024–2025):** Real-time object detectors for pavement defects achieving up to 49.0% Semantic Localization Accuracy (SLA) on RoadBench without language priors.
- **RoadBench & RoadCLIP (Xiao et al., WACV 2026):** Introduced 100,000 image-text pairs and a CLIP dual-encoder with **Disease-aware Positional Encoding (DaPE)** and **Domain-Specific Prior Injection**, reaching 78.6% zero-shot accuracy, 58.4% Recall@1, and 61.9% SLA.
- **Attention & Crack Topology Mechanisms:** Convolutional Block Attention Modules (CBAM) refine channel and spatial saliency, while anisotropic strip convolutions (inspired by DySnakeConv) and BiFPN multi-scale fusion preserve elongated crack continuity.

---

## 4. Methodology
### 4.1 Data Pipeline & Leak-Free Splitting
- **Sources:** Combined `RDD.v8i.yolov8.zip` (3,563 images, YOLO format) and `damage_road.zip` (500 images, Pascal VOC XML format).
- **Cleaning & Deduplication:** MD5 hashing removed 7 duplicate images; 104 empty-label files and 848 tiny/noisy bounding boxes (`< 28 px`) were filtered out. Defect crops were extracted with 20% surrounding pavement context, yielding **2,670 clean samples** (`crack`: 1,000; `pothole`: 1,000; `waterlogged_pothole`: 460; `surface_damage`: 210; imbalance ratio 4.76, zero missing metadata values).
- **Zero-Leakage Splitting:** `StratifiedGroupKFold` (`SEED = 42`) grouped by source image hash (`source_group`) produced `train` (1,792), `val` (457), and `test` (421) splits with **0** shared source images across splits.
- **Imbalance & Augmentation:** Training used a `WeightedRandomSampler` (inverse-square-root class frequencies), class-weighted label-smoothed cross-entropy (`label_smoothing=0.05`), and online augmentations (random resized crop, horizontal/vertical flips, color jitter, random erasing).

### 4.2 Model Architectures
1. **RoadCLIP-DaPE (Base Paper Baseline):** ViT-B/16 visual encoder + GPU Sobel structure-tensor **DaPE** descriptor ($[x, y, \cos\theta, \sin\theta, \text{edge\_density}]$ over a $4\times 4$ grid) + learnable $\ell_2$-normalized class prototypes.
2. **ResNet50 + CBAM:** ResNet-50 backbone with channel + spatial attention refinement.
3. **DenseNet121 + Spatial Attention:** Dense feature reuse with CBAM gating.
4. **BiFPN + DySnake-Strip Net:** Weighted multi-scale feature fusion (`[512, 1024, 2048] -> 384`) with directional $1\times 7$ and $7\times 1$ strip convolutions.
5. **RoadVisionPlus (Proposed):** Fuses BiFPN + DySnake-Strip + CBAM with DaPE orientation MLP and hybrid cosine prototype + linear classification loss.
6. **RoadVision-Ensemble (Champion):** Calibrated soft-voting fusion of the top-3 diverse models (`0.50 × DenseNet121 + 0.30 × RoadCLIP-DaPE + 0.20 × BiFPN-DySnake`) with horizontal-flip Test-Time Augmentation (TTA).

### 4.3 Training Protocol
- **Hyperparameter Tuning:** 3-trial validation sweep (`lr=0.0003`, `dropout=0.3`, `lambda_proto=0.1` achieved best `val_acc=81.40%` in 4 proxy epochs).
- **Cross-Validation:** 3-fold `StratifiedGroupKFold` on `train+val` yielded **84.66% ± 2.42%** mean accuracy and **82.82%** mean macro-F1.
- **Optimization:** `AdamW` with differential backbone/head learning rates, 2-epoch linear warmup + cosine annealing LR schedule, gradient clipping (`max_norm=3.0`), mixed-precision CUDA training, early stopping, and checkpointing.

---

## 5. Experimental Results
### 5.1 Benchmark Comparison (Held-Out Test Set, n = 421)
| Model | Role | Accuracy (%) | Precision (Macro) | Recall (Macro) | F1 (Macro) | ROC-AUC (OvR) | Params (M) |
|---|---|---:|---:|---:|---:|---:|---:|
| RoadCLIP (Base Paper, RoadBench ZS) | Published Reference | 78.60% | — | — | — | — | — |
| RoadCLIP-DaPE (Supervised Baseline) | Base Paper Baseline | 90.02% | 86.06% | 86.46% | 86.26% | 97.38% | 86.04 |
| ResNet50 + CBAM | Attention CNN | 85.75% | 80.72% | 85.20% | 82.09% | 96.20% | 25.08 |
| DenseNet121 + Spatial Attention | Dense Feature Reuse | 90.50% | 85.41% | 90.28% | 87.06% | 97.11% | 7.48 |
| BiFPN + DySnake-Strip Net | Multi-Scale Crack | 89.31% | 84.73% | 89.01% | 86.14% | 97.36% | 26.58 |
| RoadVisionPlus (DaPE+BiFPN+DySnake+CBAM) | Proposed Single Model | 89.31% | 83.65% | 87.46% | 85.04% | 97.19% | 26.64 |
| **RoadVision-Ensemble (Top-3 Fusion)** | **Champion Model** | **91.69%** | **86.52%** | **91.43%** | **88.22%** | **98.19%** | **120.10** |

### 5.2 Per-Class Test Performance (RoadVision-Ensemble)
- **crack** (support = 168): Precision 96.99%, Recall 95.83%, F1 **96.41%**
- **pothole** (support = 157): Precision 94.48%, Recall 87.26%, F1 **90.73%**
- **waterlogged_pothole** (support = 65): Precision 93.75%, Recall 92.31%, F1 **93.02%**
- **surface_damage** (support = 31): Precision 60.87%, Recall 90.32%, F1 **72.73%**

### 5.3 Overfitting Audit & Explainability
- **Overfitting Check:** Train accuracy `99.44%`, Validation accuracy `89.72%`, Held-out Test accuracy `91.69%` (Train-Test gap `7.75%`, status: **Mild Overfitting**, controlled via weight decay, dropout, label smoothing, and early stopping).
- **SHAP Feature Attribution:** Top geometric/pavement predictors across DaPE descriptors were `Crop_aspect_ratio` (0.06591), `Mean_Blue_channel` (0.03841 — strongly separating waterlogged potholes), `DaPE_edge_density` (0.02715), `Texture_Laplacian_var` (0.02354), and `DaPE_cos_theta` (0.02201).
- **Grad-CAM:** Accurately localizes crack lines and pothole cavities on asphalt surfaces both offline and in live API responses.

---

## 6. Conclusion
We delivered an end-to-end, decoupled full-stack Road Damage Detection & Maintenance Prioritisation system that surpasses the 90% accuracy target (**91.69% test accuracy**, **98.19% ROC-AUC**) and outperforms the base paper's 78.6% RoadCLIP benchmark. The system bridges academic vision-language priors (`DaPE`) with practical civil infrastructure workflows through Grad-CAM explainability, maintenance priority scoring, Swagger-documented Flask APIs, and a responsive React dashboard.

---

## 7. Future Work
1. **End-to-End Multi-Object Localization:** Extend the crop-based classifier with a YOLOv11-BiFPN-DySnake object detector for simultaneous multi-box localization in wide-angle dashcam frames.
2. **Multimodal Textual Reporting:** Integrate lightweight vision-language captioning to auto-generate civil engineering inspection summaries per road segment.
3. **Edge & Mobile Deployment:** Export the lightweight `DenseNet121 + Spatial Attention` model (`7.48M` parameters, `90.50%` standalone accuracy) to ONNX/TensorRT for real-time edge inference on survey vehicles.
