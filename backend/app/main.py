"""Flask application entrypoint with startup model loading, CORS, and Swagger docs."""
import os
import sys
from flask import Flask, jsonify
from flask_cors import CORS
from flasgger import Swagger

BACKEND_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

from app.config import Config  # noqa: E402
from app.routes.auth import auth_bp  # noqa: E402
from app.routes.health import health_bp  # noqa: E402
from app.routes.metrics import metrics_bp  # noqa: E402
from app.routes.predict import predict_bp  # noqa: E402
from app.services.auth_service import AuthService  # noqa: E402
from app.services.model_service import ModelService  # noqa: E402


def create_app(config_cls=Config) -> Flask:
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = config_cls.MAX_CONTENT_LENGTH
    app.config["SECRET_KEY"] = config_cls.SECRET_KEY
    app.config["EVAL_DIR"] = config_cls.EVAL_DIR
    app.config["SWAGGER"] = {
        "title": "RoadVision AI — Road Damage Detection & Prioritization API",
        "uiversion": 3,
        "specs_route": "/docs/",
    }

    CORS(app, resources={r"/*": {"origins": config_cls.CORS_ORIGINS}})
    Swagger(app)

    # Load ML model(s) once at startup
    app.config["MODEL_SERVICE"] = ModelService(config_cls.MODEL_DIR, config_cls.EVAL_DIR)
    app.config["AUTH_SERVICE"] = AuthService(
        config_cls.USERS_DB_PATH, config_cls.HISTORY_DB_PATH, config_cls.SECRET_KEY
    )

    app.register_blueprint(health_bp)
    app.register_blueprint(predict_bp)
    app.register_blueprint(metrics_bp)
    app.register_blueprint(auth_bp)

    @app.errorhandler(413)
    def too_large(_e):
        return jsonify({"error": "Uploaded image exceeds maximum allowed size."}), 413

    @app.errorhandler(404)
    def not_found(_e):
        return jsonify({"error": "Endpoint not found."}), 404

    return app


app = create_app()

if __name__ == "__main__":
    app.run(host=Config.HOST, port=Config.PORT, debug=False)
