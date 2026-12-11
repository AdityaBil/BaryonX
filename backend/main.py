"""BaryonX FastAPI server exposing the ``ns_pinn`` scientific engine."""
from __future__ import annotations

import os
from typing import Literal

import torch
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware

from . import schemas, service

torch.set_default_dtype(torch.float64)

app = FastAPI(
    title="BaryonX Scientific API",
    description=(
        "Physics-Informed Neural Network (PINN) backend for inverse inference of the "
        "neutron-star equation of state P(epsilon) via the Tolman-Oppenheimer-Volkoff equations."
    ),
    version="1.0.0",
)

_raw_origins = os.getenv(
    "BARYONX_CORS_ORIGINS",
    "http://localhost:3000,http://127.0.0.1:3000",
)
_allowed_origins = [o.strip() for o in _raw_origins.split(",") if o.strip()]

app.add_middleware(
    CORSMiddleware,
    allow_origins=_allowed_origins,
    allow_origin_regex=r"https://.*\.vercel\.app",
    allow_credentials=True,
    allow_methods=["GET", "OPTIONS"],
    allow_headers=["*"],
)


@app.get("/api/health", response_model=schemas.HealthResponse, tags=["system"])
def health() -> schemas.HealthResponse:
    return schemas.HealthResponse(
        status="ok",
        dtype=str(torch.get_default_dtype()),
        torch_version=torch.__version__,
        available_experiments=len(service.list_experiments()),
        cached_runs=service.get_cached_run_count(),
    )


@app.get("/api/experiments", response_model=list[schemas.ExperimentSummary], tags=["experiments"])
def list_experiments() -> list[schemas.ExperimentSummary]:
    return [schemas.ExperimentSummary(**item) for item in service.list_experiments()]


@app.get("/api/experiments/{experiment_id}", response_model=schemas.ExperimentDetail, tags=["experiments"])
def get_experiment(
    experiment_id: str,
    checkpoint: Literal["best.pt", "final.pt"] = Query(default="best.pt"),
) -> schemas.ExperimentDetail:
    try:
        return schemas.ExperimentDetail(**service.get_experiment_detail(experiment_id, checkpoint))
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.get("/api/eos", response_model=schemas.EosResponse, tags=["physics"])
def get_eos(
    experiment: str = Query(default="polytrope-k5", description="Experiment preset ID"),
    checkpoint: Literal["best.pt", "final.pt"] = Query(default="best.pt"),
    member: str | None = Query(default=None, description="Ensemble member name or 'ensemble_median'"),
    eps_c_mev: float | None = Query(default=None, ge=50.0, le=2500.0, description="Selected central energy density [MeV/fm^3]"),
) -> schemas.EosResponse:
    try:
        return schemas.EosResponse(**service.get_eos_data(experiment, checkpoint, member, eps_c_mev))
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/star/profile", response_model=schemas.StarProfileResponse, tags=["physics"])
def get_star_profile(
    experiment: str = Query(default="polytrope-k5"),
    checkpoint: Literal["best.pt", "final.pt"] = Query(default="best.pt"),
    member: str | None = Query(default=None),
    eps_c_mev: float | None = Query(default=None, ge=50.0, le=2500.0),
) -> schemas.StarProfileResponse:
    try:
        return schemas.StarProfileResponse(**service.get_star_profile(experiment, checkpoint, member, eps_c_mev))
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=422, detail=f"TOV integration failed: {exc}") from exc


@app.get("/api/mass-radius", response_model=schemas.MassRadiusResponse, tags=["physics"])
def get_mass_radius(
    experiment: str = Query(default="polytrope-k5"),
    checkpoint: Literal["best.pt", "final.pt"] = Query(default="best.pt"),
    member: str | None = Query(default=None),
) -> schemas.MassRadiusResponse:
    try:
        return schemas.MassRadiusResponse(**service.get_mass_radius_data(experiment, checkpoint, member))
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/metrics", response_model=schemas.MetricsResponse, tags=["evaluation"])
def get_metrics(
    experiment: str = Query(default="polytrope-k5"),
    checkpoint: Literal["best.pt", "final.pt"] = Query(default="best.pt"),
) -> schemas.MetricsResponse:
    try:
        return schemas.MetricsResponse(**service.get_metrics_data(experiment, checkpoint))
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
