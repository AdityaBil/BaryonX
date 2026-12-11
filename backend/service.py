"""Scientific service layer wrapping ``ns_pinn`` checkpoints, RK45 validation, and uncertainty bands.

Preserves exact float64 precision, hard boundary conditions, causal sound-speed quadrature, and
forward RK45 validation methodology from ``app/dashboard.py`` and ``src/ns_pinn``.
"""
from __future__ import annotations

import json
import math
import sys
import threading
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from scipy.stats import gaussian_kde

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from ns_pinn import units as U  # noqa: E402
from ns_pinn.data.generator import SyntheticDataset  # noqa: E402
from ns_pinn.data.nicer_loader import load_nicer_likelihood  # noqa: E402
from ns_pinn.evaluation.metrics import (  # noqa: E402
    curve_summary,
    radius_vs_mass,
    tabulated_from_system,
)
from ns_pinn.models.pinn_system import PINNSystem  # noqa: E402
from ns_pinn.physics.eos_analytical import TabulatedEoS, build_truth  # noqa: E402
from ns_pinn.physics.tov_solver import mass_radius_curve, solve_tov  # noqa: E402
from ns_pinn.training.ensemble import band  # noqa: E402
from ns_pinn.training.trainer import set_precision  # noqa: E402

# Always enforce float64 globally as required by the physics engine
torch.set_default_dtype(torch.float64)

MOCK_NOTICE = (
    "Pipeline demo (mock NICER posteriors) — reconstructed from approximate published 68% "
    "credible intervals, not real Zenodo posterior samples."
)
EPS_MIN_MEV = 150.0
EPS_MAX_MEV = 2200.0

_LOAD_LOCK = threading.Lock()


class ExperimentPreset:
    def __init__(
        self,
        id: str,
        name: str,
        short_label: str,
        category: str,
        description: str,
        run_dir: str,
        config_path: str,
        default_checkpoint: str = "best.pt",
        eval_best_dir: str | None = None,
        eval_final_dir: str | None = None,
        eos_mode_override: str | None = None,
    ):
        self.id = id
        self.name = name
        self.short_label = short_label
        self.category = category
        self.description = description
        self.run_dir = run_dir
        self.config_path = config_path
        self.default_checkpoint = default_checkpoint
        self.eval_best_dir = eval_best_dir
        self.eval_final_dir = eval_final_dir
        self.eos_mode_override = eos_mode_override


EXPERIMENT_REGISTRY: list[ExperimentPreset] = [
    ExperimentPreset(
        id="polytrope-k5",
        name="Polytrope K=5 (Causal)",
        short_label="Polytrope K=5",
        category="synthetic",
        description=(
            "Stage 1 synthetic benchmark recovering a hidden relativistic polytrope (Gamma = 2.75) "
            "above the Read et al. SLy crust from 25 noisy (M, R) stars with correlated covariances. "
            "Trained as a 5-member deep ensemble with hard causal sound-speed quadrature."
        ),
        run_dir="results/synthetic_polytrope/ensemble",
        config_path="configs/synthetic_polytrope.yaml",
        default_checkpoint="best.pt",
        eval_best_dir="results/synthetic_polytrope/eval_ensemble_best",
        eval_final_dir="results/synthetic_polytrope/eval_ensemble_final",
    ),
    ExperimentPreset(
        id="piecewise-sly-k5",
        name="Piecewise SLy K=5",
        short_label="Piecewise SLy",
        category="synthetic",
        description=(
            "Stage 4 benchmark recovering the Read et al. (2009) 4-parameter SLy piecewise-polytrope "
            "EoS (M_max = 2.048 M_sun, R_1.4 = 11.705 km) from 30 noisy synthetic neutron-star observations "
            "using a 5-member causal PINN ensemble."
        ),
        run_dir="results/synthetic_piecewise/ensemble",
        config_path="configs/synthetic_piecewise.yaml",
        default_checkpoint="best.pt",
        eval_best_dir="results/synthetic_piecewise/eval_best",
        eval_final_dir="results/synthetic_piecewise/eval_final",
    ),
    ExperimentPreset(
        id="t6-direct-ablation",
        name="T6 Direct Ablation (n=3)",
        short_label="T6 Direct",
        category="ablation",
        description=(
            "Ablation baseline (3 seeds) replacing the hard causal Gauss-Legendre head with a direct "
            "ln P(ln eps) MLP and soft causality penalty. Demonstrates why unconstrained heads can "
            "violate causality (c_s^2 > 1) at supranuclear densities."
        ),
        run_dir="results/synthetic_polytrope_direct",
        config_path="configs/synthetic_polytrope.yaml",
        default_checkpoint="best.pt",
        eval_best_dir="results/synthetic_polytrope_direct/eval_best",
        eval_final_dir="results/synthetic_polytrope_direct/eval_final",
        eos_mode_override="direct",
    ),
    ExperimentPreset(
        id="t6-causal-ablation",
        name="T6 Causal Arm (n=3)",
        short_label="T6 Causal",
        category="ablation",
        description=(
            "Matched 3-seed causal control arm for the T6 ablation study on the Gamma = 2.75 polytrope, "
            "enforcing 0 < c_s^2 < 1 and strict pressure monotonicity by construction."
        ),
        run_dir="results/synthetic_polytrope_causal3",
        config_path="configs/synthetic_polytrope.yaml",
        default_checkpoint="best.pt",
        eval_best_dir="results/synthetic_polytrope_causal3/eval_best",
        eval_final_dir="results/synthetic_polytrope_causal3/eval_final",
        eos_mode_override="causal",
    ),
    ExperimentPreset(
        id="nicer-mock-k5",
        name="Mock NICER Demo K=5",
        short_label="Mock NICER",
        category="nicer_mock",
        description=(
            "Stage 2 pipeline demonstration performing marginal-likelihood inference over synthetic "
            "two-piece-normal mock (M, R) posteriors for PSR J0030+0451, PSR J0740+6620, and PSR J0437-4715 "
            "with a heavy-pulsar M_max >= 2.0 M_sun bound. Not real Zenodo NICER samples."
        ),
        run_dir="results/nicer/ensemble",
        config_path="configs/nicer_inference.yaml",
        default_checkpoint="best.pt",
        eval_best_dir="results/nicer/eval_best",
        eval_final_dir="results/nicer/eval_final",
    ),
]

PRESET_BY_ID: dict[str, ExperimentPreset] = {p.id: p for p in EXPERIMENT_REGISTRY}


def _resolve_path(path_str: str) -> Path:
    p = Path(path_str)
    if p.exists() or p.is_absolute():
        return p
    alt = ROOT / p
    return alt if alt.exists() else p


def _discover_checkpoints(run_dir: str | Path, ckpt_name: str) -> list[Path]:
    run = _resolve_path(str(run_dir))
    if run.is_file() and run.suffix == ".pt":
        return [run]
    found = sorted(p for p in run.rglob(ckpt_name) if p.is_file()) if run.is_dir() else []
    if not found:
        other = "best.pt" if ckpt_name != "best.pt" else "final.pt"
        found = sorted(p for p in run.rglob(other) if p.is_file()) if run.is_dir() else []
    return found


def _available_checkpoints(run_dir: str | Path) -> list[str]:
    run = _resolve_path(str(run_dir))
    if not run.exists():
        return []
    out = []
    for name in ("best.pt", "final.pt"):
        if any(run.rglob(name)):
            out.append(name)
    return out


def _clean_float(val: Any) -> float | None:
    if val is None:
        return None
    f = float(val)
    return f if math.isfinite(f) else None


def _clean_list(arr: np.ndarray) -> list[float | None]:
    return [float(x) if math.isfinite(float(x)) else None for x in np.asarray(arr, dtype=float).ravel()]


def _clean_finite_list(arr: np.ndarray) -> list[float]:
    return [float(x) for x in np.asarray(arr, dtype=float).ravel()]


def _sanitize_json(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize_json(v) for v in obj]
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    return obj


def _load_eval_metrics(preset: ExperimentPreset, ckpt_name: str) -> tuple[str | None, dict[str, Any] | None]:
    eval_dir = preset.eval_best_dir if ckpt_name == "best.pt" else preset.eval_final_dir
    if not eval_dir:
        return None, None
    p = _resolve_path(eval_dir) / "metrics.json"
    if not p.exists():
        return None, None
    data = json.loads(p.read_text(encoding="utf-8"))
    return str(p.resolve().relative_to(ROOT.resolve())), _sanitize_json(data)


def list_experiments() -> list[dict[str, Any]]:
    items = []
    for p in EXPERIMENT_REGISTRY:
        run_path = _resolve_path(p.run_dir)
        cfg_path = _resolve_path(p.config_path)
        if not run_path.exists() or not cfg_path.exists():
            continue
        cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
        avail_ckpts = _available_checkpoints(run_path)
        ckpts = _discover_checkpoints(run_path, p.default_checkpoint)
        eos_mode = p.eos_mode_override or cfg.get("model", {}).get("eos", {}).get("mode", "causal")
        is_mock = cfg.get("data", {}).get("kind") == "nicer" and cfg.get("nicer", {}).get("samples") is None
        _, metrics = _load_eval_metrics(p, p.default_checkpoint)
        items.append({
            "id": p.id,
            "name": p.name,
            "short_label": p.short_label,
            "category": p.category,
            "description": p.description,
            "run_dir": p.run_dir,
            "config_path": p.config_path,
            "default_checkpoint": p.default_checkpoint,
            "available_checkpoints": avail_ckpts,
            "n_members": len(ckpts),
            "members": [c.parent.name for c in ckpts],
            "eos_mode": eos_mode,
            "has_truth": "truth" in cfg,
            "is_mock_data": is_mock,
            "mock_notice": MOCK_NOTICE if is_mock else None,
            "has_eval_metrics": metrics is not None,
        })
    return items


@lru_cache(maxsize=16)
def load_run_state(experiment_id: str, ckpt_name: str = "best.pt") -> dict[str, Any]:
    if experiment_id not in PRESET_BY_ID:
        raise KeyError(f"Unknown experiment: {experiment_id}")
    preset = PRESET_BY_ID[experiment_id]
    with _LOAD_LOCK:
        torch.set_default_dtype(torch.float64)
        cfg_path = _resolve_path(preset.config_path)
        cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
        set_precision(cfg)
        ckpts = _discover_checkpoints(preset.run_dir, ckpt_name)
        if not ckpts:
            raise FileNotFoundError(f"No checkpoints found for {experiment_id} ({ckpt_name})")

        systems = [PINNSystem.load(c) for c in ckpts]
        tables = [tabulated_from_system(s) for s in systems]

        a = systems[0].anchor
        eps_hi = float(np.exp(float(systems[0].eos.x_max)))
        eps = np.exp(np.linspace(np.log(a.eps_a), np.log(eps_hi), 240))
        grids = [s.eos_on_grid(eps) for s in systems]
        p_all = np.stack([g["p"] for g in grids])
        cs2_all = np.stack([g["cs2"] for g in grids])

        s1 = float(systems[0].s_range[1])
        eps_c = np.exp(np.linspace(np.log(a.eps_a * 1.2), s1, 220))
        curves = [s.mass_radius(eps_c) for s in systems]
        summaries = [curve_summary(c["mass"], c["radius_km"], c["eps_c"]) for c in curves]
        m_max_med = float(np.nanmedian([s["m_max"] for s in summaries]))
        m_grid = (
            np.linspace(0.9, m_max_med * 0.995, 120)
            if np.isfinite(m_max_med)
            else np.linspace(0.9, 2.0, 120)
        )
        r_all = np.stack([radius_vs_mass(c["mass"], c["radius_km"], m_grid) for c in curves])
        rep = int(np.argmin([abs(s["m_max"] - m_max_med) for s in summaries])) if np.isfinite(m_max_med) else 0

        med_p = np.median(p_all, axis=0)
        cx = systems[0].eos.crust_x.detach().cpu().numpy().astype(float)
        cl = systems[0].eos.crust_ln_p.detach().cpu().numpy().astype(float)
        med_tab = TabulatedEoS(np.concatenate([cx, np.log(eps)]), np.concatenate([cl, np.log(med_p)]))

        truth = build_truth(**cfg["truth"]) if "truth" in cfg else None
        data = None
        used_mock = False
        if cfg["data"]["kind"] == "synthetic":
            path = _resolve_path(cfg["data"]["path"])
            if path.exists():
                ds = SyntheticDataset.load(path)
                data = {
                    "kind": "synthetic",
                    "mass": ds.mass_obs,
                    "radius": ds.radius_obs_km,
                    "cov": ds.covariances(),
                }
        else:
            ncfg = cfg.get("nicer", {})
            raw_samples = ncfg.get("samples")
            if isinstance(raw_samples, str):
                raw_samples = str(_resolve_path(raw_samples))
            elif isinstance(raw_samples, dict):
                raw_samples = {k: str(_resolve_path(v)) for k, v in raw_samples.items()}
            mock_p = _resolve_path(ncfg.get("mock_path", "data/nicer_mock_posteriors.npz"))
            _, samples, used_mock = load_nicer_likelihood(
                ncfg.get("pulsars"), raw_samples, ncfg.get("density", "kde"), str(mock_p)
            )
            data = {"kind": "nicer", "samples": {k: v[:: max(1, len(v) // 700)] for k, v in samples.items()}}

        lo_mev = max(EPS_MIN_MEV, float(U.eps_to_mevfm3(a.eps_a)))
        hi_mev = min(EPS_MAX_MEV, float(U.eps_to_mevfm3(eps_hi)))
        default_mev = float(round(10.0 ** (0.5 * (math.log10(lo_mev) + math.log10(hi_mev))), 1))

        return {
            "preset": preset,
            "ckpt_name": ckpt_name,
            "cfg": cfg,
            "ckpts": ckpts,
            "names": [c.parent.name for c in ckpts],
            "systems": systems,
            "tables": tables,
            "anchor": a,
            "eps": eps,
            "p_all": p_all,
            "cs2_all": cs2_all,
            "p_band": band(p_all),
            "cs2_band": band(cs2_all),
            "eps_c": eps_c,
            "curves": curves,
            "summaries": summaries,
            "m_grid": m_grid,
            "mr_band": band(r_all),
            "rep": rep,
            "med_tab": med_tab,
            "med_p": med_p,
            "eps_hi": eps_hi,
            "lo_mev": lo_mev,
            "hi_mev": hi_mev,
            "default_mev": default_mev,
            "truth": truth,
            "data": data,
            "used_mock": used_mock,
            "is_ensemble": len(systems) > 1,
        }


def get_cached_run_count() -> int:
    return load_run_state.cache_info().currsize


def _resolve_member(state: dict[str, Any], member: str | None) -> tuple[int, str, str, TabulatedEoS]:
    names = state["names"]
    if not member or member == "ensemble_median" or member == "ensemble median":
        if state["is_ensemble"]:
            idx = state["rep"]
            return idx, "ensemble_median", f"Ensemble Median (PINN rep: {names[idx]})", state["med_tab"]
        return 0, names[0], names[0], state["tables"][0]
    if member in names:
        idx = names.index(member)
        return idx, member, member, state["tables"][idx]
    raise ValueError(f"Unknown member {member!r}. Available: {names + (['ensemble_median'] if state['is_ensemble'] else [])}")


@lru_cache(maxsize=128)
def _cached_profiles(experiment_id: str, ckpt_name: str, member_key: str, eps_c_mev_rounded: float) -> dict[str, Any]:
    state = load_run_state(experiment_id, ckpt_name)
    idx, norm_member, label, tab_eos = _resolve_member(state, member_key)
    eps_c_dim = U.mevfm3_to_eps(eps_c_mev_rounded)
    system = state["systems"][idx]

    pin = system.profiles(eps_c_dim, n=240)
    sol = solve_tov(tab_eos, eps_c_dim, rtol=1e-10, n_out=240)
    rk_r_tilde = sol.r / sol.radius

    rt = pin["r_tilde"]
    rk_series = {"m": sol.m, "p": sol.p, "eps": sol.eps}
    rel_diffs: dict[str, list[float]] = {}
    for key in ("m", "p", "eps"):
        ref = np.interp(rt, rk_r_tilde, rk_series[key])
        scale = float(np.nanmax(np.abs(ref))) or 1.0
        diff = np.maximum(np.abs(pin[key] - ref) / scale, 1e-16)
        rel_diffs[key] = _clean_finite_list(diff)

    m_pinn = float(pin["m"][-1])
    r_pinn = float(pin["R_km"])
    m_rk = float(sol.mass)
    r_rk = float(sol.radius_km)

    return {
        "experiment_id": experiment_id,
        "checkpoint": ckpt_name,
        "member": norm_member,
        "member_label": label,
        "eps_c_mev": eps_c_mev_rounded,
        "eps_c_over_sat": float(U.eps_over_sat(eps_c_dim)),
        "units": {
            "r_km": "km",
            "r_tilde": "dimensionless (r / R_star)",
            "mass_msun": "M_sun",
            "pressure_mev": "MeV fm^-3",
            "eps_mev": "MeV fm^-3",
        },
        "pinn": {
            "r_km": _clean_finite_list(pin["r_km"]),
            "r_tilde": _clean_finite_list(rt),
            "mass_msun": _clean_finite_list(pin["m"]),
            "pressure_mev": _clean_finite_list(U.eps_to_mevfm3(pin["p"])),
            "eps_mev": _clean_finite_list(U.eps_to_mevfm3(pin["eps"])),
            "radius_km": r_pinn,
            "total_mass_msun": m_pinn,
            "compactness": float(U.compactness(m_pinn, r_pinn)),
        },
        "rk45": {
            "r_km": _clean_finite_list(sol.r * U.R0_KM),
            "r_tilde": _clean_finite_list(rk_r_tilde),
            "mass_msun": _clean_finite_list(sol.m),
            "pressure_mev": _clean_finite_list(U.eps_to_mevfm3(sol.p)),
            "eps_mev": _clean_finite_list(U.eps_to_mevfm3(sol.eps)),
            "radius_km": r_rk,
            "total_mass_msun": m_rk,
            "compactness": float(U.compactness(m_rk, r_rk)),
        },
        "relative_diff": {
            "r_tilde": _clean_finite_list(rt),
            "rel_diff_m": rel_diffs["m"],
            "rel_diff_p": rel_diffs["p"],
            "rel_diff_eps": rel_diffs["eps"],
        },
        "deltas": {
            "delta_m_msun": m_pinn - m_rk,
            "delta_r_km": r_pinn - r_rk,
            "rel_err_m": abs(m_pinn - m_rk) / max(m_rk, 1e-12),
            "rel_err_r": abs(r_pinn - r_rk) / max(r_rk, 1e-12),
        },
    }


@lru_cache(maxsize=24)
def _cached_rk45_mr(experiment_id: str, ckpt_name: str, is_truth: bool) -> dict[str, np.ndarray] | None:
    state = load_run_state(experiment_id, ckpt_name)
    eos = state["truth"] if is_truth else state["med_tab"]
    if eos is None:
        return None
    eps_lo = float(state["eps_c"][0])
    eps_hi = float(state["eps_c"][-1])
    eps = np.exp(np.linspace(np.log(eps_lo), np.log(eps_hi), 80))
    c = mass_radius_curve(eos, eps, method="RK45", rtol=1e-8)
    return {"mass": c["mass"], "radius_km": c["radius_km"], "eps_c": c["eps_c"]}


@lru_cache(maxsize=16)
def _cached_nicer_contours(experiment_id: str, ckpt_name: str) -> list[dict[str, Any]] | None:
    state = load_run_state(experiment_id, ckpt_name)
    data = state["data"]
    if data is None or data["kind"] != "nicer":
        return None
    contours = []
    for name, smp in data["samples"].items():
        kde = gaussian_kde(smp[:, ::-1].T)
        xs = np.linspace(float(smp[:, 1].min()) - 1.0, float(smp[:, 1].max()) + 1.0, 55)
        ys = np.linspace(float(smp[:, 0].min()) - 0.15, float(smp[:, 0].max()) + 0.15, 55)
        gx, gy = np.meshgrid(xs, ys)
        z = kde(np.vstack([gx.ravel(), gy.ravel()])).reshape(gx.shape)
        zs = np.sort(z.ravel())[::-1]
        cum = np.cumsum(zs) / zs.sum()
        lv95 = float(zs[min(int(np.searchsorted(cum, 0.95)), len(zs) - 1)])
        lv68 = float(zs[min(int(np.searchsorted(cum, 0.68)), len(zs) - 1)])
        sub = smp[:: max(1, len(smp) // 180)]
        contours.append({
            "pulsar": name,
            "r_grid": _clean_finite_list(xs),
            "m_grid": _clean_finite_list(ys),
            "z_grid": [[float(v) for v in row] for row in z],
            "level_68": lv68,
            "level_95": lv95,
            "sample_r": _clean_finite_list(sub[:, 1]),
            "sample_m": _clean_finite_list(sub[:, 0]),
        })
    return contours


def _ellipse_points(r0: float, m0: float, cov_mr: np.ndarray, n_sigma: float, n_pts: int = 48) -> tuple[list[float], list[float]]:
    cov = cov_mr[::-1, ::-1]  # (R, M) covariance
    vals, vecs = np.linalg.eigh(cov)
    vals = np.maximum(vals, 0.0)
    theta = np.linspace(0.0, 2.0 * math.pi, n_pts)
    unit = np.vstack([np.cos(theta), np.sin(theta)])
    pts = (vecs * (n_sigma * np.sqrt(vals))) @ unit
    return _clean_finite_list(r0 + pts[0]), _clean_finite_list(m0 + pts[1])


def get_experiment_detail(experiment_id: str, ckpt_name: str = "best.pt") -> dict[str, Any]:
    state = load_run_state(experiment_id, ckpt_name)
    preset: ExperimentPreset = state["preset"]
    cfg = state["cfg"]
    eos_mode = preset.eos_mode_override or cfg.get("model", {}).get("eos", {}).get("mode", "causal")
    _, metrics = _load_eval_metrics(preset, ckpt_name)
    a = state["anchor"]
    return {
        "id": preset.id,
        "name": preset.name,
        "short_label": preset.short_label,
        "category": preset.category,
        "description": preset.description,
        "run_dir": preset.run_dir,
        "config_path": preset.config_path,
        "default_checkpoint": preset.default_checkpoint,
        "available_checkpoints": _available_checkpoints(preset.run_dir),
        "n_members": len(state["systems"]),
        "members": state["names"],
        "eos_mode": eos_mode,
        "has_truth": state["truth"] is not None,
        "is_mock_data": state["used_mock"],
        "mock_notice": MOCK_NOTICE if state["used_mock"] else None,
        "has_eval_metrics": metrics is not None,
        "config": cfg,
        "domain": {
            "eps_min_mev": state["lo_mev"],
            "eps_max_mev": state["hi_mev"],
            "default_eps_c_mev": state["default_mev"],
        },
        "anchor": {
            "eps_a_mev": float(U.eps_to_mevfm3(a.eps_a)),
            "p_a_mev": float(U.eps_to_mevfm3(a.p_a)),
            "cs2_a": float(a.cs2_a),
            "eps_sat_mev": float(U.EPS_SAT_MEVFM3),
        },
        "representative_member": state["names"][state["rep"]],
        "is_ensemble": state["is_ensemble"],
        "metrics": metrics,
    }


def get_eos_data(
    experiment_id: str,
    ckpt_name: str = "best.pt",
    member: str | None = None,
    eps_c_mev: float | None = None,
) -> dict[str, Any]:
    state = load_run_state(experiment_id, ckpt_name)
    idx, norm_member, _, _ = _resolve_member(state, member)
    eps = state["eps"]
    selected_mev = float(
        np.clip(
            eps_c_mev if eps_c_mev is not None else state["default_mev"],
            state["lo_mev"],
            state["hi_mev"],
        )
    )
    selected_dim = U.mevfm3_to_eps(selected_mev)
    p_here = float(np.interp(math.log(selected_dim), np.log(eps), state["med_p"]))
    cs2_here = float(np.interp(math.log(selected_dim), np.log(eps), state["cs2_band"]["med"]))

    p_band = {k: _clean_list(U.eps_to_mevfm3(v)) for k, v in state["p_band"].items()}
    cs2_band = {k: _clean_list(v) for k, v in state["cs2_band"].items()}

    member_p = None
    member_cs2 = None
    if norm_member != "ensemble_median":
        member_p = _clean_finite_list(U.eps_to_mevfm3(state["p_all"][idx]))
        member_cs2 = _clean_finite_list(state["cs2_all"][idx])

    truth_p = _clean_finite_list(U.eps_to_mevfm3(state["truth"].pressure(eps))) if state["truth"] is not None else None
    truth_cs2 = _clean_finite_list(state["truth"].cs2(eps)) if state["truth"] is not None else None

    return {
        "experiment_id": experiment_id,
        "checkpoint": ckpt_name,
        "is_ensemble": state["is_ensemble"],
        "is_mock_data": state["used_mock"],
        "mock_notice": MOCK_NOTICE if state["used_mock"] else None,
        "units": {
            "eps_mev": "MeV fm^-3",
            "pressure_mev": "MeV fm^-3",
            "eps_over_sat": "epsilon / epsilon_sat",
            "cs2": "c^2 (dimensionless)",
        },
        "eps_mev": _clean_finite_list(U.eps_to_mevfm3(eps)),
        "eps_over_sat": _clean_finite_list(U.eps_over_sat(eps)),
        "pressure_mev": p_band,
        "cs2": cs2_band,
        "member_pressure_mev": member_p,
        "member_cs2": member_cs2,
        "truth_pressure_mev": truth_p,
        "truth_cs2": truth_cs2,
        "selected_eps_c_mev": selected_mev,
        "selected_eps_c_over_sat": float(U.eps_over_sat(selected_dim)),
        "selected_pressure_mev": float(U.eps_to_mevfm3(p_here)),
        "selected_cs2": cs2_here,
        "constants": {
            "conformal_cs2": 1.0 / 3.0,
            "causal_cs2": 1.0,
            "eps_sat_mev": float(U.EPS_SAT_MEVFM3),
        },
    }


def get_star_profile(
    experiment_id: str,
    ckpt_name: str = "best.pt",
    member: str | None = None,
    eps_c_mev: float | None = None,
) -> dict[str, Any]:
    state = load_run_state(experiment_id, ckpt_name)
    selected_mev = float(
        round(
            np.clip(
                eps_c_mev if eps_c_mev is not None else state["default_mev"],
                state["lo_mev"],
                state["hi_mev"],
            ),
            1,
        )
    )
    member_key = member or ("ensemble_median" if state["is_ensemble"] else state["names"][0])
    return _cached_profiles(experiment_id, ckpt_name, member_key, selected_mev)


def _format_summary(s: dict[str, float]) -> dict[str, float | None]:
    ec = s.get("eps_c_at_m_max")
    return {
        "r_14_km": _clean_float(s.get("r_1.4")),
        "m_max_msun": _clean_float(s.get("m_max")),
        "r_at_m_max_km": _clean_float(s.get("r_at_m_max")),
        "eps_c_at_m_max_mev": _clean_float(U.eps_to_mevfm3(ec)) if ec is not None and math.isfinite(ec) else None,
    }


def get_mass_radius_data(
    experiment_id: str,
    ckpt_name: str = "best.pt",
    member: str | None = None,
) -> dict[str, Any]:
    state = load_run_state(experiment_id, ckpt_name)
    idx, norm_member, _, _ = _resolve_member(state, member)
    m_grid = state["m_grid"]
    m_floor = max(0.5, float(np.nanmin(m_grid)) - 0.35)

    rk_curve = _cached_rk45_mr(experiment_id, ckpt_name, False)
    truth_curve = _cached_rk45_mr(experiment_id, ckpt_name, True)

    def _pack_curve(c: dict[str, np.ndarray] | None) -> dict[str, list[float]] | None:
        if c is None:
            return None
        ok = np.isfinite(c["mass"]) & np.isfinite(c["radius_km"]) & (c["mass"] >= m_floor)
        return {
            "radius_km": _clean_finite_list(c["radius_km"][ok]),
            "mass_msun": _clean_finite_list(c["mass"][ok]),
            "eps_c_mev": _clean_finite_list(U.eps_to_mevfm3(c["eps_c"][ok])),
        }

    pin_curve = state["curves"][idx]
    pin_s = curve_summary(pin_curve["mass"], pin_curve["radius_km"], pin_curve["eps_c"])
    rk_s = curve_summary(rk_curve["mass"], rk_curve["radius_km"], rk_curve["eps_c"])

    summaries: dict[str, Any] = {
        "pinn": _format_summary(pin_s),
        "rk45": _format_summary(rk_s),
    }
    rk45_vs_truth_deltas = None
    if truth_curve is not None:
        ts = curve_summary(truth_curve["mass"], truth_curve["radius_km"], truth_curve["eps_c"])
        summaries["truth"] = _format_summary(ts)
        if math.isfinite(rk_s["r_1.4"]) and math.isfinite(ts["r_1.4"]) and math.isfinite(rk_s["m_max"]) and math.isfinite(ts["m_max"]):
            rk45_vs_truth_deltas = {
                "delta_r_14_km": float(rk_s["r_1.4"] - ts["r_1.4"]),
                "delta_m_max_msun": float(rk_s["m_max"] - ts["m_max"]),
            }

    synth_obs = None
    nicer_contours = None
    data = state["data"]
    if data is not None and data["kind"] == "synthetic":
        synth_obs = []
        for i in range(len(data["mass"])):
            r0 = float(data["radius"][i])
            m0 = float(data["mass"][i])
            r1, m1 = _ellipse_points(r0, m0, data["cov"][i], 1.0)
            r2, m2 = _ellipse_points(r0, m0, data["cov"][i], 2.0)
            synth_obs.append({
                "mass_msun": m0,
                "radius_km": r0,
                "ellipse_1sigma_r": r1,
                "ellipse_1sigma_m": m1,
                "ellipse_2sigma_r": r2,
                "ellipse_2sigma_m": m2,
            })
    elif data is not None and data["kind"] == "nicer":
        nicer_contours = _cached_nicer_contours(experiment_id, ckpt_name)

    return {
        "experiment_id": experiment_id,
        "checkpoint": ckpt_name,
        "member": norm_member,
        "is_ensemble": state["is_ensemble"],
        "is_mock_data": state["used_mock"],
        "mock_notice": MOCK_NOTICE if state["used_mock"] else None,
        "units": {
            "radius_km": "km",
            "mass_msun": "M_sun",
            "eps_c_mev": "MeV fm^-3",
        },
        "m_grid_msun": _clean_finite_list(m_grid),
        "pinn_radius_band_km": {k: _clean_list(v) for k, v in state["mr_band"].items()},
        "pinn_member_curve": _pack_curve(pin_curve),
        "rk45_curve": _pack_curve(rk_curve),
        "truth_curve": _pack_curve(truth_curve),
        "synthetic_observations": synth_obs,
        "nicer_contours": nicer_contours,
        "summaries": summaries,
        "rk45_vs_truth_deltas": rk45_vs_truth_deltas,
    }


def get_metrics_data(experiment_id: str, ckpt_name: str = "best.pt") -> dict[str, Any]:
    if experiment_id not in PRESET_BY_ID:
        raise KeyError(f"Unknown experiment: {experiment_id}")
    preset = PRESET_BY_ID[experiment_id]
    cfg = yaml.safe_load(_resolve_path(preset.config_path).read_text(encoding="utf-8"))
    is_mock = cfg.get("data", {}).get("kind") == "nicer" and cfg.get("nicer", {}).get("samples") is None
    rel_path, metrics = _load_eval_metrics(preset, ckpt_name)
    return {
        "experiment_id": experiment_id,
        "checkpoint": ckpt_name,
        "is_mock_data": is_mock,
        "mock_notice": MOCK_NOTICE if is_mock else None,
        "eval_path": rel_path,
        "metrics": metrics,
    }
