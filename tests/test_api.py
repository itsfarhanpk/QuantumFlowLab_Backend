from fastapi.testclient import TestClient
import pytest
from app.main import app


client = TestClient(app)


def test_health():
    response = client.get("/api/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_cors_allows_any_origin_without_credentials():
    response = client.options("/api/health", headers={
        "Origin": "https://untrusted-origin.example",
        "Access-Control-Request-Method": "POST",
    })
    assert response.status_code == 200
    assert response.headers["access-control-allow-origin"] == "*"
    assert "access-control-allow-credentials" not in response.headers


def test_corbino_api():
    response = client.post("/api/corbino", json={
        "inner_radius_um": 80,
        "outer_radius_um": 240,
        "bath_temperature_mk": 35,
        "electron_temperature_mk": 80,
        "heating_power_nw": 0.258,
        "sheet_conductivity_w_k": 1e-9,
        "heat_capacity_j_k": 1e-10,
    })
    assert response.status_code == 200
    body = response.json()
    assert len(body["radii_um"]) == 201
    assert abs(body["max_boundary_error_k"]) < 1e-9


def test_research_reproduction_is_explicitly_synthetic():
    response = client.post("/api/research-reproduction/synthetic-cf", json={
        "effective_mass_ratio": 3.0,
        "electron_density_m2": 2.3e15,
        "temperatures_mk": [20, 40, 80],
        "scattering_parameter": 0.0,
    })
    assert response.status_code == 200
    body = response.json()
    assert body["data_class"] == "SYNTHETIC DATA"
    assert body["experimental_reproduction"] is False
    assert body["gamma_j_k2_per_electron"] > 0
    assert len(body["ct_j_k2_per_electron"]) == 3
    assert body["gamma_area_j_m2_k2"] == body["gamma_j_k2_per_electron"] * 2.3e15


def test_entropy_api_labels_lower_temperature_reference():
    response = client.post("/api/research-reproduction/entropy", json={
        "ct_j_k2_per_electron": [100.0, 100.0],
        "temperature_mk": [20.0, 40.0],
    })
    assert response.status_code == 200
    body = response.json()
    assert body["reference_temperature_mk"] == 20.0
    assert body["entropy_change_over_interval_j_k_per_electron"] == 2.0
    assert "0 K" in body["integration_method"]


def test_gamma_to_mass_api_uses_per_electron_coefficient():
    response = client.post("/api/research-reproduction/gamma-to-mass", json={
        "gamma_j_k2_per_electron": 1.06633896849e-23,
        "electron_density_m2": 2.3e15,
        "scattering_parameter": 0.0,
    })
    assert response.status_code == 200
    assert response.json()["effective_mass_ratio"] == pytest.approx(3.0, rel=1e-10)
