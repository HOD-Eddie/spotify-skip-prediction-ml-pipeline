from fastapi.testclient import TestClient

from api import app

client = TestClient(app)


def test_home_endpoint():
    response = client.get("/")

    assert response.status_code == 200
    assert response.json()["docs"] == "/docs"


def test_health_endpoint():
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "healthy"
    assert response.json()["model_loaded"] is True


def test_valid_prediction():
    payload = {
        "platform": "Android",
        "reason_start": "trackdone",
        "shuffle": True,
    }

    response = client.post("/predict", json=payload)

    assert response.status_code == 200

    result = response.json()

    assert isinstance(result["prediction"], bool)
    assert result["result"] in ["Skipped", "Not skipped"]
    assert 0 <= result["skip_probability"] <= 1


def test_unknown_platform():
    payload = {
        "platform": "UnknownDevice",
        "reason_start": "trackdone",
        "shuffle": True,
    }

    response = client.post("/predict", json=payload)

    assert response.status_code == 200


def test_missing_required_field():
    payload = {
        "platform": "Android",
        "reason_start": "trackdone",
    }

    response = client.post("/predict", json=payload)

    assert response.status_code == 422
