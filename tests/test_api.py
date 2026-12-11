"""Integration tests for the BaryonX FastAPI scientific backend."""
from __future__ import annotations

import math

import pytest
from fastapi.testclient import TestClient

from backend.main import app

client = TestClient(app)


def test_health_endpoint():
    r = client.get("/api/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert "float64" in body["dtype"]
    assert body["available_experiments"] >= 4


def test_list_experiments_and_mock_flag():
    r = client.get("/api/experiments")
    assert r.status_code == 200
    exps = r.json()
    ids = {e["id"] for e in exps}
    assert {"polytrope-k5", "piecewise-sly-k5", "t6-direct-ablation", "nicer-mock-k5"}.issubset(ids)

    nicer = next(e for e in exps if e["id"] == "nicer-mock-k5")
    assert nicer["is_mock_data"] is True
    assert nicer["mock_notice"] is not None
    assert "mock" in nicer["mock_notice"].lower()

    poly = next(e for e in exps if e["id"] == "polytrope-k5")
    assert poly["is_mock_data"] is False
    assert poly["has_truth"] is True
    assert poly["n_members"] == 5


def test_experiment_detail_and_404():
    r = client.get("/api/experiments/polytrope-k5", params={"checkpoint": "best.pt"})
    assert r.status_code == 200
    body = r.json()
    assert body["is_ensemble"] is True
    assert body["domain"]["eps_min_mev"] >= 50.0
    assert body["domain"]["eps_max_mev"] <= 2500.0
    assert body["metrics"] is not None

    r404 = client.get("/api/experiments/nonexistent-exp")
    assert r404.status_code == 404


def test_eos_causal_constraints_and_truth():
    r = client.get("/api/eos", params={"experiment": "polytrope-k5", "checkpoint": "best.pt", "eps_c_mev": 600.0})
    assert r.status_code == 200
    body = r.json()
    assert len(body["eps_mev"]) == 240
    assert body["truth_pressure_mev"] is not None
    # Causal head guarantees 0 < c_s^2 < 1 everywhere
    cs2_med = [v for v in body["cs2"]["med"] if v is not None]
    assert all(0.0 < v < 1.0 for v in cs2_med)
    assert math.isclose(body["selected_eps_c_mev"], 600.0, rel_tol=1e-6)
    assert body["selected_pressure_mev"] > 0.0


def test_star_profile_pinn_vs_rk45():
    r = client.get(
        "/api/star/profile",
        params={"experiment": "polytrope-k5", "checkpoint": "best.pt", "member": "ensemble_median", "eps_c_mev": 700.0},
    )
    assert r.status_code == 200
    body = r.json()
    assert 0.5 < body["pinn"]["total_mass_msun"] < 2.5
    assert 0.5 < body["rk45"]["total_mass_msun"] < 2.5
    assert 8.0 < body["pinn"]["radius_km"] < 16.0
    assert 8.0 < body["rk45"]["radius_km"] < 16.0
    assert len(body["pinn"]["r_km"]) == 240
    assert len(body["relative_diff"]["rel_diff_p"]) == 240
    # Hard boundary condition: m(0) = 0
    assert body["pinn"]["mass_msun"][0] == pytest.approx(0.0, abs=1e-12)


def test_mass_radius_synthetic_and_nicer():
    r_poly = client.get("/api/mass-radius", params={"experiment": "polytrope-k5", "checkpoint": "best.pt"})
    assert r_poly.status_code == 200
    poly = r_poly.json()
    assert poly["truth_curve"] is not None
    assert poly["synthetic_observations"] is not None
    assert len(poly["synthetic_observations"]) == 25
    assert poly["summaries"]["rk45"]["m_max_msun"] is not None
    assert 1.8 < poly["summaries"]["rk45"]["m_max_msun"] < 2.2

    r_nicer = client.get("/api/mass-radius", params={"experiment": "nicer-mock-k5", "checkpoint": "final.pt"})
    assert r_nicer.status_code == 200
    nicer = r_nicer.json()
    assert nicer["is_mock_data"] is True
    assert nicer["truth_curve"] is None
    assert nicer["nicer_contours"] is not None
    assert len(nicer["nicer_contours"]) == 3


def test_metrics_endpoint():
    r = client.get("/api/metrics", params={"experiment": "piecewise-sly-k5", "checkpoint": "best.pt"})
    assert r.status_code == 200
    body = r.json()
    assert body["metrics"]["n_members"] == 5
    assert "forward_validated" in body["metrics"]
