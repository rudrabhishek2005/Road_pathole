# RoadVision AI — Backend (Flask + PyTorch)

## Structure
- `app/main.py`: Flask application factory, CORS, Swagger UI (`/docs/`), startup model loading.
- `app/routes/`: `health.py`, `predict.py`, `metrics.py`, `auth.py`.
- `app/services/`: `model_service.py` (inference + Grad-CAM + DaPE + priority), `auth_service.py`.
- `ml/`: `download_data.py`, `prepare_data.py`, `models.py`, `train.py`, `evaluate.py`, `saved_models/`.

## Setup & Run
```bash
cd backend
copy .env.example .env
pip install -r requirements.txt
python app/main.py
```
Server listens on `http://127.0.0.1:5000`. Swagger UI is available at `http://127.0.0.1:5000/docs/`.
