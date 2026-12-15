"""Model evaluation metrics and artifact plot routes."""
import os
from flask import Blueprint, current_app, jsonify, send_from_directory

metrics_bp = Blueprint("metrics", __name__)


@metrics_bp.route("/metrics", methods=["GET"])
@metrics_bp.route("/api/metrics", methods=["GET"])
def get_model_metrics():
    """Get Model Evaluation Metrics, Comparison Table & Confusion Matrix
    ---
    tags:
      - Evaluation
    responses:
      200:
        description: Full evaluation metrics payload
    """
    svc = current_app.config["MODEL_SERVICE"]
    return jsonify(svc.get_metrics()), 200


@metrics_bp.route("/api/metrics/artifacts/<path:filename>", methods=["GET"])
def get_eval_artifact(filename: str):
    """Serve Evaluation & EDA Plot Images
    ---
    tags:
      - Evaluation
    parameters:
      - name: filename
        in: path
        type: string
        required: true
    responses:
      200:
        description: PNG plot artifact
      404:
        description: Artifact not found
    """
    eval_dir = current_app.config["EVAL_DIR"]
    safe_name = os.path.basename(filename)
    full_path = os.path.join(eval_dir, safe_name)
    if not os.path.exists(full_path):
        return jsonify({"error": "Artifact not found"}), 404
    return send_from_directory(eval_dir, safe_name)
