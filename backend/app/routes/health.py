"""Health check endpoints."""
from flask import Blueprint, current_app, jsonify

health_bp = Blueprint("health", __name__)


@health_bp.route("/health", methods=["GET"])
@health_bp.route("/api/health", methods=["GET"])
def health_check():
    """Service Health Check
    ---
    tags:
      - System
    responses:
      200:
        description: Service and model status
    """
    svc = current_app.config["MODEL_SERVICE"]
    return jsonify({
        "status": "ok" if svc.loaded else "degraded",
        "model_loaded": svc.loaded,
        "model_name": svc.primary_model_name or None,
        "device": str(svc.device),
        "num_classes": len(svc.class_names),
        "classes": svc.class_names,
        "error": svc.load_error,
    }), 200
