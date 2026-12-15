# RoadVision AI — Road Damage Detection & Maintenance Prioritisation

An end-to-end Machine Learning and Full-Stack Web Application extending **RoadBench / RoadCLIP (WACV 2026)** with **DaPE (Disease-aware Positional Encoding)**, **BiFPN multi-scale fusion**, **DySnake anisotropic crack convolutions**, **CBAM attention**, **Grad-CAM + SHAP explainability**, and **GIS Maintenance Prioritisation**.

---

## Project Structure
```text
├── backend/
│   ├── app/
│   │   ├── main.py              # Flask entrypoint, CORS, Swagger (/docs/), startup model load
│   │   ├── config.py            # .env configuration loader
│   │   ├── routes/              # /health, /predict, /metrics, /api/auth/*, /api/inspections
│   │   ├── services/            # ModelService (inference + Grad-CAM + DaPE), AuthService
│   │   ├── schemas/             # Input validation schemas
│   │   └── utils/               # Image validation & Maintenance Priority Scoring
│   ├── ml/
│   │   ├── data/                # Raw, extracted, and processed splits.csv + dataset_summary.json
│   │   ├── notebooks/           # road_damage_eda_and_pipeline.ipynb
│   │   ├── evaluation_outputs/  # EDA, confusion matrix, ROC, training curves, Grad-CAM, SHAP
│   │   ├── saved_models/        # Trained PyTorch checkpoints + model_metadata.json
│   │   ├── download_data.py
│   │   ├── prepare_data.py
│   │   ├── models.py
│   │   ├── train.py
│   │   └── evaluate.py
│   ├── tests/test_api.py
│   ├── requirements.txt
│   ├── .env.example
│   └── README.md
├── frontend/
│   ├── src/
│   │   ├── components/          # Navbar, ConfidenceChart, ConfusionMatrix, GisMapPanel
│   │   ├── pages/               # HomePage, PredictPage, EvaluationPage, AuthPage, AboutPage
│   │   ├── services/api.js      # Decoupled REST API client
│   │   └── App.jsx
│   ├── public/
│   ├── package.json
│   └── README.md
├── docs/
│   ├── paper_analysis.md        # Base paper summary, research gaps, and improvements
│   ├── project_report.md        # Full academic report (Abstract -> Future Work)
│   └── viva_questions.md        # Likely viva questions & answers
└── README.md
```

---

## Results Summary (Base Paper vs. Our Models)
Evaluated on the held-out stratified group test split (`n = 421`, zero source-image leakage, `seed = 42`):

| Model | Test Accuracy | Macro Precision | Macro Recall | Macro F1 | ROC-AUC (OvR) |
|---|---:|---:|---:|---:|---:|
| RoadCLIP (Base Paper, RoadBench ZS) | 78.60% | — | — | — | — |
| RoadCLIP-DaPE (Supervised Baseline) | 90.02% | 86.06% | 86.46% | 86.26% | 97.38% |
| ResNet50 + CBAM | 85.75% | 80.72% | 85.20% | 82.09% | 96.20% |
| DenseNet121 + Spatial Attention | 90.50% | 85.41% | 90.28% | 87.06% | 97.11% |
| BiFPN + DySnake-Strip Net | 89.31% | 84.73% | 89.01% | 86.14% | 97.36% |
| RoadVisionPlus (DaPE+BiFPN+DySnake+CBAM) | 89.31% | 83.65% | 87.46% | 85.04% | 97.19% |
| **RoadVision-Ensemble (Top-3 Fusion)** | **91.69%** | **86.52%** | **91.43%** | **88.22%** | **98.19%** |

---

## How to Run

### 1. Backend (Flask API — Port `5000`)
```bash
cd backend
copy .env.example .env
pip install -r requirements.txt
python app/main.py
```
- API Base URL: `http://127.0.0.1:5000`
- Swagger UI Docs: `http://127.0.0.1:5000/docs/`
- Key Endpoints: `GET /health`, `GET /metrics`, `POST /predict`, `POST /api/auth/login`, `POST /api/auth/register`, `GET /api/inspections`

### 2. Frontend (React + Vite — Port `5173`)
```bash
cd frontend
npm install
npm run dev
```
- Web App URL: `http://localhost:5173`
- Demo Inspector Login: `inspector@roadvision.ai` / `RoadVision@2026`

### 3. Re-run ML Pipeline & Tests (Optional)
```bash
python backend/ml/prepare_data.py
python backend/ml/train.py
python backend/ml/evaluate.py
pytest -v backend/tests/test_api.py
```
