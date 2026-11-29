
from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_ai_router_is_registered():
    response = client.get("/openapi.json")

    assert response.status_code == 200

    paths = response.json()["paths"]

    assert "/api/v1/ai/flood-segmentation" in paths
    assert "/api/v1/ai/assess-flood-risk" in paths


def test_assessment_rejects_invalid_latitude():
    response = client.post(
        "/api/v1/ai/assess-flood-risk",
        json={
            "input_raster": "test.tif",
            "latitude": 120,
            "longitude": 80.2707,
            "threshold": 0.8,
        },
    )

    assert response.status_code == 422


def test_assessment_rejects_invalid_longitude():
    response = client.post(
        "/api/v1/ai/assess-flood-risk",
        json={
            "input_raster": "test.tif",
            "latitude": 13.0827,
            "longitude": 250,
            "threshold": 0.8,
        },
    )

    assert response.status_code == 422


def test_assessment_rejects_invalid_threshold():
    response = client.post(
        "/api/v1/ai/assess-flood-risk",
        json={
            "input_raster": "test.tif",
            "latitude": 13.0827,
            "longitude": 80.2707,
            "threshold": 1.5,
        },
    )

    assert response.status_code == 422
