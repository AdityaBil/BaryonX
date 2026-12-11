"""Pydantic v2 response schemas for the BaryonX scientific API."""
from __future__ import annotations

from typing import Any, Literal
from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: Literal["ok"] = "ok"
    dtype: str
    torch_version: str
    available_experiments: int
    cached_runs: int


class ExperimentSummary(BaseModel):
    id: str
    name: str
    short_label: str
    category: Literal["synthetic", "ablation", "nicer_mock"]
    description: str
    run_dir: str
    config_path: str
    default_checkpoint: Literal["best.pt", "final.pt"]
    available_checkpoints: list[str]
    n_members: int
    members: list[str]
    eos_mode: str
    has_truth: bool
    is_mock_data: bool
    mock_notice: str | None = None
    has_eval_metrics: bool


class ExperimentDetail(ExperimentSummary):
    config: dict[str, Any]
    domain: dict[str, float] = Field(
        description="Central energy density domain bounds in MeV/fm^3 (eps_min_mev, eps_max_mev, default_eps_c_mev)"
    )
    anchor: dict[str, float] = Field(
        description="Crust-core anchor parameters (eps_a_mev, p_a_mev, cs2_a, eps_sat_mev)"
    )
    representative_member: str
    is_ensemble: bool
    metrics: dict[str, Any] | None = None


class BandSeries(BaseModel):
    med: list[float | None]
    lo68: list[float | None]
    hi68: list[float | None]
    lo95: list[float | None]
    hi95: list[float | None]


class EosResponse(BaseModel):
    experiment_id: str
    checkpoint: str
    is_ensemble: bool
    is_mock_data: bool
    mock_notice: str | None = None
    units: dict[str, str]
    eps_mev: list[float]
    eps_over_sat: list[float]
    pressure_mev: BandSeries
    cs2: BandSeries
    member_pressure_mev: list[float] | None = None
    member_cs2: list[float] | None = None
    truth_pressure_mev: list[float] | None = None
    truth_cs2: list[float] | None = None
    selected_eps_c_mev: float
    selected_eps_c_over_sat: float
    selected_pressure_mev: float
    selected_cs2: float
    constants: dict[str, float]


class ProfileSeries(BaseModel):
    r_km: list[float]
    r_tilde: list[float]
    mass_msun: list[float]
    pressure_mev: list[float]
    eps_mev: list[float]
    radius_km: float
    total_mass_msun: float
    compactness: float


class RelativeDiffSeries(BaseModel):
    r_tilde: list[float]
    rel_diff_m: list[float]
    rel_diff_p: list[float]
    rel_diff_eps: list[float]


class StarProfileResponse(BaseModel):
    experiment_id: str
    checkpoint: str
    member: str
    member_label: str
    eps_c_mev: float
    eps_c_over_sat: float
    units: dict[str, str]
    pinn: ProfileSeries
    rk45: ProfileSeries
    relative_diff: RelativeDiffSeries
    deltas: dict[str, float]


class CurvePointSeries(BaseModel):
    radius_km: list[float]
    mass_msun: list[float]
    eps_c_mev: list[float]


class SyntheticObservation(BaseModel):
    mass_msun: float
    radius_km: float
    ellipse_1sigma_r: list[float]
    ellipse_1sigma_m: list[float]
    ellipse_2sigma_r: list[float]
    ellipse_2sigma_m: list[float]


class NicerContour(BaseModel):
    pulsar: str
    r_grid: list[float]
    m_grid: list[float]
    z_grid: list[list[float]]
    level_68: float
    level_95: float
    sample_r: list[float]
    sample_m: list[float]


class MassRadiusSummary(BaseModel):
    r_14_km: float | None = None
    m_max_msun: float | None = None
    r_at_m_max_km: float | None = None
    eps_c_at_m_max_mev: float | None = None


class MassRadiusResponse(BaseModel):
    experiment_id: str
    checkpoint: str
    member: str
    is_ensemble: bool
    is_mock_data: bool
    mock_notice: str | None = None
    units: dict[str, str]
    m_grid_msun: list[float]
    pinn_radius_band_km: BandSeries
    pinn_member_curve: CurvePointSeries
    rk45_curve: CurvePointSeries
    truth_curve: CurvePointSeries | None = None
    synthetic_observations: list[SyntheticObservation] | None = None
    nicer_contours: list[NicerContour] | None = None
    summaries: dict[str, MassRadiusSummary]
    rk45_vs_truth_deltas: dict[str, float] | None = None


class MetricsResponse(BaseModel):
    experiment_id: str
    checkpoint: str
    is_mock_data: bool
    mock_notice: str | None = None
    eval_path: str | None = None
    metrics: dict[str, Any] | None = None
