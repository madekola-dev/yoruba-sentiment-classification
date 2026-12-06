
import sys
from pathlib import Path

from fastapi.testclient import TestClient

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_PATH = PROJECT_ROOT / "src"

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

if str(SRC_PATH) not in sys.path:
    sys.path.insert(0, str(SRC_PATH))

from app.main import app, model

client = TestClient(app)


def test_root_endpoint():
    response = client.get("/")
    assert response.status_code == 200
    assert response.json()["status"] == "running"


def test_health_endpoint():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["model_loaded"] is True


def test_prediction_endpoint():
    response = client.post(
        "/predict",
        json={"text": "Mo nifẹ pupọ si orin yii!"}
    )

    assert response.status_code == 200
    assert response.json()["sentiment"] in [
        "positive", "negative", "neutral"
    ]


def test_empty_text_rejected():
    response = client.post(
        "/predict",
        json={"text": ""}
    )

    assert response.status_code == 422


def test_whitespace_text_rejected():
    response = client.post(
        "/predict",
        json={"text": "   "}
    )

    assert response.status_code == 422


def test_missing_text_rejected():
    response = client.post(
        "/predict",
        json={}
    )

    assert response.status_code == 422
