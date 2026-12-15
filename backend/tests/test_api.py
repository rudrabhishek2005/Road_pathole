"""API integration and validation tests for the RoadVision AI Flask backend."""
import io
import os
import sys
import pytest
from PIL import Image

BACKEND_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

from app.main import create_app  # noqa: E402


@pytest.fixture()
def client():
    app = create_app()
    app.config["TESTING"] = True
    with app.test_client() as c:
        yield c


def test_health_endpoint(client):
    res = client.get("/health")
    assert res.status_code == 200
    data = res.get_json()
    assert data["status"] == "ok"
    assert data["model_loaded"] is True
    assert data["num_classes"] >= 2


def test_metrics_endpoint(client):
    res = client.get("/metrics")
    assert res.status_code == 200
    data = res.get_json()
    assert data["loaded"] is True
    assert "test_metrics" in data
    assert "confusion_matrix" in data
    assert len(data["model_comparison"]) >= 5


def test_predict_validation_error(client):
    res = client.post("/predict", json={})
    assert res.status_code == 400
    assert "error" in res.get_json()


def test_predict_image_upload(client):
    img = Image.new("RGB", (224, 224), color=(90, 90, 95))
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    buf.seek(0)
    res = client.post(
        "/predict",
        data={"file": (buf, "test_road.jpg"), "latitude": "13.6288", "longitude": "79.4192"},
        content_type="multipart/form-data",
    )
    assert res.status_code == 200
    data = res.get_json()
    assert "predicted_class" in data
    assert 0.0 <= data["confidence"] <= 1.0
    assert "priority" in data
    assert "gradcam_overlay" in data["explainability"]


def test_swagger_docs_served(client):
    res = client.get("/docs/")
    assert res.status_code == 200
