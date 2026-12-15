"""Authentication endpoints for frontend inspector workflow."""
from flask import Blueprint, current_app, jsonify, request
from app.schemas.prediction import validate_auth_payload

auth_bp = Blueprint("auth", __name__, url_prefix="/api/auth")


@auth_bp.route("/register", methods=["POST"])
def register():
    """Register a New Road Inspector Account
    ---
    tags:
      - Auth
    responses:
      201:
        description: Created user + bearer token
      400:
        description: Validation error
    """
    try:
        data = validate_auth_payload(request.get_json(silent=True), require_name=True)
        res = current_app.config["AUTH_SERVICE"].register(data["name"], data["email"], data["password"])
        return jsonify(res), 201
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400


@auth_bp.route("/login", methods=["POST"])
def login():
    """Login with Email & Password
    ---
    tags:
      - Auth
    responses:
      200:
        description: Authenticated user + bearer token
      401:
        description: Invalid credentials
    """
    try:
        data = validate_auth_payload(request.get_json(silent=True), require_name=False)
        res = current_app.config["AUTH_SERVICE"].login(data["email"], data["password"])
        return jsonify(res), 200
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    except PermissionError as exc:
        return jsonify({"error": str(exc)}), 401


@auth_bp.route("/me", methods=["GET"])
def me():
    """Verify Bearer Token
    ---
    tags:
      - Auth
    responses:
      200:
        description: Token payload
      401:
        description: Unauthorized
    """
    auth_header = request.headers.get("Authorization", "")
    token = auth_header.replace("Bearer ", "").strip()
    claims = current_app.config["AUTH_SERVICE"].verify_token(token)
    if not claims:
        return jsonify({"error": "Invalid or missing authorization token."}), 401
    return jsonify({"user": claims}), 200
