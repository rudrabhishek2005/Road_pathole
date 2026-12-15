# Likely Viva Questions & Answers — RoadVision AI

### Q1. What is the core limitation of the base paper (*RoadBench / RoadCLIP*, WACV 2026) that your project addresses?
**Answer:** RoadCLIP introduces a dual-encoder Vision-Language model with Disease-aware Positional Encoding (`DaPE`) and Domain-Specific Prior Injection, achieving **78.6% zero-shot classification accuracy** on RoadBench (and **74.3%** on TD-RD). While strong for zero-shot retrieval, 78.6% accuracy is below the **>90% reliability threshold** needed for automated municipal maintenance decisions. Additionally, standard ViT patch tokenization ($16\times 16$) blurs thin hairline cracks and lacks multi-scale local texture attention and an operational GIS maintenance prioritization pipeline. Our project bridges this gap by combining supervised multi-scale hierarchical feature fusion (`BiFPN`), anisotropic crack strip convolutions (`DySnakeStrip`), `CBAM` attention, `DaPE` orientation priors, and learnable concept prototypes (`RoadVisionPlus`), coupled with a full-stack GIS prioritization dashboard.

---

### Q2. Explain Disease-aware Positional Encoding (DaPE) and how you implemented it.
**Answer:** Generic Vision Transformers use fixed sinusoidal or learned absolute $(x, y)$ positional embeddings that ignore road geometry. DaPE encodes $\Psi_{ij} = [x, y, \cos\theta_{ij}, \sin\theta_{ij}]$ where $(x, y)$ are normalized spatial coordinates and $\theta_{ij}$ is the dominant defect orientation computed from the image gradient structure tensor ($J_{xx}, J_{yy}, J_{xy}$ via Sobel filters): $\theta = \frac{1}{2}\arctan2(2 J_{xy}, J_{xx} - J_{yy})$. In our implementation (`compute_dape_batch` in `backend/ml/models.py`), we compute a $4\times 4$ spatial grid of $[x, y, \cos\theta, \sin\theta, \text{edge\_density}]$ directly on GPU and project it through a learnable MLP (`dape_mlp`), fusing structural orientation cues with visual features.

---

### Q3. Why did you include DySnake-inspired strip convolutions and CBAM attention?
**Answer:** Road defects have strongly anisotropic shapes: longitudinal and transverse cracks are long, thin, 1D-like structures, whereas potholes and alligator cracking span 2D textured regions. Standard square $3\times 3$ convolutions struggle to maintain long-range continuity along thin cracks. Our `DySnakeStripBlock` applies parallel directional strip kernels ($1\times 7$ horizontal, $7\times 1$ vertical, and dilated $3\times 3$) to capture elongated crack topology, while `CBAM` sequentially applies channel attention (identifying *what* texture filters matter) and spatial attention (identifying *where* on the asphalt the defect lies).

---

### Q4. How did you prevent data leakage when creating train, validation, and test splits?
**Answer:** When multiple bounding-box crops are extracted from the same road photograph, a naive random split could put two overlapping crops from the same road image into both training and test sets, inflating accuracy artificially. We hashed every source image (`MD5`) to deduplicate exact duplicates and used `StratifiedGroupKFold` grouped by `source_group` (source image hash) with a fixed seed (`SEED = 42`). We explicitly assert that the intersection of `source_group` across `train`, `val`, and `test` is empty (`0` overlap).

---

### Q5. How did you handle class imbalance in the road damage dataset?
**Answer:** Road damage datasets naturally have far more common cracks/potholes than rarer distresses. We handled imbalance in two ways without leaking validation/test data:
1. **WeightedRandomSampler** on the training `DataLoader` using inverse-square-root class frequencies so minority classes are sampled equitably per epoch.
2. **Class-weighted Label-Smoothed Cross-Entropy** (`label_smoothing=0.05`) combined with road-weather data augmentations (random flips, rotations, brightness/contrast jitter, Gaussian blur, and random erasing) applied strictly on the training split.

---

### Q6. Why do you report Precision, Recall, Macro-F1, and ROC-AUC in addition to Accuracy?
**Answer:** Accuracy alone can be misleading on imbalanced multi-class datasets because a model could score high accuracy by favoring majority classes. **Macro-F1** weights every damage class equally regardless of frequency; **Recall** measures how few real road hazards (like critical potholes) are missed; **Precision** measures false alarm rates for dispatch crews; and **One-vs-Rest ROC-AUC** measures probability ranking quality across all classification thresholds.

---

### Q7. How do you verify your model is not overfitting?
**Answer:** We monitor training vs. validation loss and accuracy curves per epoch, apply `AdamW` weight decay (`1e-4`), dropout (`0.25–0.35`), label smoothing, and **early stopping** (`patience=6` on validation score). Furthermore, `evaluate.py` runs an automated overfitting audit comparing `train_accuracy`, `val_accuracy`, and held-out `test_accuracy`, reporting the exact `train - test` generalization gap alongside 3-fold `StratifiedGroupKFold` cross-validation mean and standard deviation.

---

### Q8. How does explainability work in your system?
**Answer:** We provide two complementary levels of explainability:
1. **Visual Localization (Grad-CAM):** During both evaluation and live API inference (`/predict`), gradients of the predicted class logit are backpropagated to the final `CBAM` spatial feature map to produce a Jet heatmap overlay highlighting the exact asphalt pixels driving the decision.
2. **Feature-Level Attribution (SHAP):** We extract interpretable geometric & pavement descriptors (DaPE $\cos\theta$, $\sin\theta$, Sobel edge density, spatial spread, aspect ratio, brightness, contrast, Laplacian texture variance) and compute mean $|\text{SHAP}|$ feature importances via `shap.TreeExplainer`.

---

### Q9. How is the Maintenance Priority Score computed for GIS prioritization?
**Answer:** In `backend/app/utils/priority.py`, each predicted defect class carries a domain severity weight (e.g., `pothole = 0.95`, `alligator_crack = 0.88`, `transverse_crack = 0.60`, `longitudinal_crack = 0.52`). Combined with the model's prediction confidence and the Grad-CAM spatial defect extent ratio, we compute a `0–100` priority score mapped to actionable municipal SLAs (`Critical: 24–48h`, `High: <=7 days`, `Medium: <=30 days`, `Low: quarterly`).

---

### Q10. Why is the backend decoupled from the frontend, and how is model loading optimized?
**Answer:** The Flask REST API (`backend/`) and React + Vite SPA (`frontend/`) communicate strictly via JSON/multipart HTTP endpoints (`/health`, `/predict`, `/metrics`, `/api/auth/*`, `/api/inspections`), allowing independent scaling, mobile/dashcam client integration, and interactive Swagger testing (`/docs/`). `ModelService` loads the PyTorch checkpoint(s) and `model_metadata.json` **once at Flask startup** into GPU/CPU memory rather than per request, keeping inference latency low.
