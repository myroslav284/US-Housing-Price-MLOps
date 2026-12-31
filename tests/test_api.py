"""
Integration tests for FastAPI endpoints (/health, /predict, /explain).
Uses FastAPI TestClient and monkeypatch to test without live Groq API calls.
"""

from fastapi.testclient import TestClient
from src.api.main import app


VALID_PAYLOAD = {
    "date": "2022-06-30",
    "city_full": "Orlando-Kissimmee-Sanford",
    "zipcode": 32771,
    "median_list_price": 349999.0,
    "median_ppsf": 189.87,
    "median_list_ppsf": 195.53,
    "homes_sold": 282.0,
    "school": 18.0,
    "park": 56.0,
    "Total_Population": 57074.0,
    "Median_Home_Value": 261800.0,
}


def test_health_endpoint():
    """Confirm /health returns 200 OK and reports model loaded."""
    with TestClient(app) as client:
        response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert data["model_loaded"] is True


def test_predict_endpoint_valid_payload():
    """Confirm /predict returns a positive predicted price for valid input."""
    with TestClient(app) as client:
        response = client.post("/predict", json=VALID_PAYLOAD)
    assert response.status_code == 200
    data = response.json()
    assert data["predicted_price"] > 0
    assert data["city_full"] == "Orlando-Kissimmee-Sanford"
    assert data["zipcode"] == 32771


def test_predict_endpoint_invalid_zipcode_returns_422():
    """Confirm Pydantic rejects out-of-range zip codes."""
    bad_payload = VALID_PAYLOAD.copy()
    bad_payload["zipcode"] = 10  # Below minimum 501
    with TestClient(app) as client:
        response = client.post("/predict", json=bad_payload)
    assert response.status_code == 422


def test_explain_endpoint_with_mocked_llm(monkeypatch):
    """Confirm /explain returns SHAP drivers and AI advice (mocking Groq call)."""
    monkeypatch.setattr(
        "src.api.main.generate_real_estate_advice",
        lambda city, zipcode, explanation, language="en": "Mocked AI investment summary.",
    )

    with TestClient(app) as client:
        response = client.post("/explain?language=en", json=VALID_PAYLOAD)

    assert response.status_code == 200
    data = response.json()
    assert data["predicted_price"] > 0
    assert data["base_value"] > 0
    assert len(data["top_positive_drivers"]) > 0
    assert len(data["top_negative_drivers"]) > 0
    assert data["ai_advice"] == "Mocked AI investment summary."