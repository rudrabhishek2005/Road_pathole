"""Application configuration loaded from environment variables."""
import os
from dotenv import load_dotenv

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
load_dotenv(os.path.join(BASE_DIR, ".env"))


class Config:
    HOST = os.getenv("HOST", "0.0.0.0")
    PORT = int(os.getenv("PORT", "5000"))
    CORS_ORIGINS = [
        o.strip()
        for o in os.getenv("CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173").split(",")
        if o.strip()
    ]
    MODEL_DIR = os.path.abspath(
        os.path.join(BASE_DIR, os.getenv("MODEL_DIR", os.path.join("ml", "saved_models")))
    )
    EVAL_DIR = os.path.abspath(os.path.join(BASE_DIR, "ml", "evaluation_outputs"))
    DATA_DIR = os.path.abspath(os.path.join(BASE_DIR, "ml", "data"))
    SECRET_KEY = os.getenv("SECRET_KEY", "roadvision-dev-secret-key")
    MAX_CONTENT_LENGTH = int(os.getenv("MAX_CONTENT_LENGTH_MB", "16")) * 1024 * 1024
    USERS_DB_PATH = os.path.join(BASE_DIR, "app", "users.json")
    HISTORY_DB_PATH = os.path.join(BASE_DIR, "app", "inspection_history.json")
