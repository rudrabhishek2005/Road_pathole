"""Prediction and GIS inspection logging endpoints."""
import time
import uuid
from flask import Blueprint, current_app, jsonify, request

from app.schemas.prediction import validate_gps_coords
from app.utils.image_utils import allowed_filename, decode_base64_image, validate_image_bytes

predict_bp = Blueprint("predict", __name__)


@predict_bp.route("/predict", methods=["POST"])
@predict_bp.route("/api/predict", methods=["POST"])
def predict_road_damage():
    """Predict Road Damage Class, Confidence, Grad-CAM & Maintenance Priority
    ---
    tags:
      - Inference
    consumes:
      - multipart/form-data
      - application/json
    parameters:
      - in: formData
        name: file
        type: file
        required: false
        description: Road surface image file (PNG/JPG/WEBP)
      - in: formData
        name: latitude
        type: number
        required: false
      - in: formData
        name: longitude
        type: number
        required: false
    responses:
      200:
        description: Prediction result with confidence, probabilities, priority, and Grad-CAM overlay
      400:
        description: Invalid input payload
      503:
        description: Model not loaded
    """
    svc = current_app.config["MODEL_SERVICE"]
    if not svc.loaded:
        return jsonify({"error": svc.load_error or "Model is not loaded."}), 503

    try:
        lat_raw = None
        lng_raw = None
        location_name = "Survey Corridor"

        if request.files and ("file" in request.files or "image" in request.files):
            file_obj = request.files.get("file") or request.files.get("image")
            if not allowed_filename(file_obj.filename or ""):
                return jsonify({"error": "Unsupported file extension. Upload JPG, PNG, BMP, or WEBP."}), 400
            img = validate_image_bytes(file_obj.read())
            lat_raw = request.form.get("latitude")
            lng_raw = request.form.get("longitude")
            location_name = request.form.get("location_name", location_name)
        elif request.is_json:
            payload = request.get_json(silent=True) or {}
            img_b64 = payload.get("image_base64") or payload.get("image")
            img = decode_base64_image(img_b64)
            lat_raw = payload.get("latitude")
            lng_raw = payload.get("longitude")
            location_name = payload.get("location_name", location_name)
        else:
            return jsonify({"error": "Provide multipart 'file' or JSON 'image_base64'."}), 400

        lat, lng = validate_gps_coords(lat_raw, lng_raw)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400

    try:
        result = svc.predict(img)
        record = {
            "id": str(uuid.uuid4())[:8],
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "location_name": location_name,
            "latitude": lat if lat is not None else 13.6288,
            "longitude": lng if lng is not None else 79.4192,
            "predicted_class": result["predicted_class"],
            "confidence": result["confidence"],
            "priority_score": result["priority"]["priority_score"],
            "severity_tier": result["priority"]["severity_tier"],
            "recommended_sla": result["priority"]["recommended_sla"],
        }
        current_app.config["AUTH_SERVICE"].add_history(record)
        result["gps"] = {"latitude": record["latitude"], "longitude": record["longitude"], "location_name": location_name}
        result["inspection_id"] = record["id"]
        return jsonify(result), 200
    except Exception as exc:
        return jsonify({"error": f"Inference failed: {exc}"}), 500


@predict_bp.route("/api/inspections", methods=["GET"])
def list_inspections():
    """List Recent GIS Road Inspection Records
    ---
    tags:
      - Inference
    responses:
      200:
        description: Recent logged inspections with GPS & priority scores
    """
    auth_svc = current_app.config["AUTH_SERVICE"]
    return jsonify({"inspections": auth_svc.get_history(limit=40)}), 200
