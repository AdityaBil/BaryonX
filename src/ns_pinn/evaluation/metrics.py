"""Metrics: relative L2 errors, ``R_1.4`` / ``M_max``, forward validation, consistency gap, and speed benchmark."""
from __future__ import annotations

import math
import time

import numpy as np

from .. import units as U
from ..models.pinn_system import PINNSystem
from ..physics.eos_analytical import EoS, TabulatedEoS
from ..physics.tov_solver import m_max, mass_radius_curve, radius_at_mass, solve_tov, stable_branch


def rel_l2(pred, ref) -> float:
    """``||pred - ref||_2 / ||ref||_2`` (NaN-safe over finite pairs)."""
    pred, ref = np.asarray(pred, float), np.asarray(ref, float)
    ok = np.isfinite(pred) & np.isfinite(ref)
    if not ok.any():
        return float("nan")
    denom = float(np.linalg.norm(ref[ok]))
    if denom == 0.0:
        return float("nan")
    return float(np.linalg.norm(pred[ok] - ref[ok]) / denom)


def tabulated_from_system(system: PINNSystem, n: int = 800) -> TabulatedEoS:
    """The inferred EoS as a ``TabulatedEoS`` (PCHIP) for the classical solver."""
    x, lnp = system.eos.numpy_table(n)
    return TabulatedEoS(x, lnp)


def mr_curve_pinn(system: PINNSystem, eps_c: np.ndarray) -> dict[str, np.ndarray]:
    return system.mass_radius(eps_c)


def radius_vs_mass(mass, radius_km, m_grid) -> np.ndarray:
    """``R(M)`` on the stable branch interpolated on ``m_grid`` (NaN outside the branch)."""
    mask = stable_branch(mass)
    mm, rr = np.asarray(mass)[mask], np.asarray(radius_km)[mask]
    if len(mm) < 2:
        return np.full_like(np.asarray(m_grid, float), np.nan)
    order = np.argsort(mm)
    out = np.interp(m_grid, mm[order], rr[order], left=np.nan, right=np.nan)
    return out


def curve_summary(mass, radius_km, eps_c=None) -> dict[str, float]:
    mask = stable_branch(mass)
    if not np.any(mask):
        out = {"m_max": float("nan"), "r_at_m_max": float("nan")}
        if eps_c is not None:
            out["eps_c_at_m_max"] = float("nan")
        out["r_1.4"] = float("nan")
        return out
    out = m_max(np.where(mask, mass, np.nan), radius_km, eps_c)
    out["r_1.4"] = radius_at_mass(mass, radius_km, 1.4)
    return out


def profile_errors(system: PINNSystem, eos: EoS, eps_c: float, n: int = 300) -> dict[str, float]:
    """PINN vs RK45 (same EoS) profile errors at one central density.

    Compared as functions of ``r~ = r/R`` so that the (small) radius mismatch is reported separately.
    """
    sol = solve_tov(eos, eps_c, rtol=1e-10, n_out=n)
    pin = system.profiles(eps_c, n=n)
    rt_ref = sol.r / sol.radius
    m_ref = np.interp(pin["r_tilde"], rt_ref, sol.m)
    p_ref = np.interp(pin["r_tilde"], rt_ref, sol.p)
    eps_ref = np.interp(pin["r_tilde"], rt_ref, sol.eps)
    core = pin["r_tilde"] <= 0.97  # outermost crust excluded from the relative-L2 of eps/P (they -> 0)
    return {
        "eps_c": float(eps_c),
        "rel_l2_m": rel_l2(pin["m"], m_ref),
        "rel_l2_p": rel_l2(pin["p"][core], p_ref[core]),
        "rel_l2_eps": rel_l2(pin["eps"][core], eps_ref[core]),
        "rel_err_R": float(abs(pin["R_km"] - sol.radius_km) / sol.radius_km),
        "rel_err_M": float(abs(pin["m"][-1] - sol.mass) / sol.mass),
    }


def benchmark_speedup(system: PINNSystem, eos: EoS, eps_c: np.ndarray, repeats: int = 3) -> dict[str, float]:
    """Wall clock to produce the M-R curve for ``eps_c``: scipy RK45-family loop vs one batched PINN pass.

    The PINN time excludes training (amortised cost) and the scipy time uses ``rtol=1e-8``.
    """
    t_sci = []
    for _ in range(max(1, repeats - 1)):
        t = time.perf_counter()
        mass_radius_curve(eos, eps_c, rtol=1e-8)
        t_sci.append(time.perf_counter() - t)
    t_nn = []
    for _ in range(repeats):
        t = time.perf_counter()
        system.mass_radius(eps_c)
        t_nn.append(time.perf_counter() - t)
    sci, nn_ = float(np.min(t_sci)), float(np.min(t_nn))
    return {"n_stars": int(len(eps_c)), "scipy_s": sci, "pinn_s": nn_, "speedup": sci / nn_}


def eos_errors(system_p: np.ndarray, system_cs2: np.ndarray, truth: EoS, eps: np.ndarray) -> dict[str, float]:
    return {"rel_l2_P": rel_l2(system_p, truth.pressure(eps)), "rel_l2_cs2": rel_l2(system_cs2, truth.cs2(eps))}


def forward_validate_eos(
    eos: EoS,
    truth: EoS,
    m_grid: np.ndarray | None = None,
    eps_c_grid: np.ndarray | None = None,
    data_range: tuple[float, float] | None = None,
    method: str = "RK45",
    rtol: float = 1e-8,
) -> dict:
    """Run the classical solver on an inferred ``EoS`` and compare with ``truth``."""
    if eps_c_grid is None:
        eps_c_grid = np.exp(np.linspace(math.log(0.8), math.log(22.0), 150))
    inf = mass_radius_curve(eos, eps_c_grid, method=method, rtol=rtol)
    ref = mass_radius_curve(truth, eps_c_grid, method=method, rtol=rtol)
    inf_sum = curve_summary(inf["mass"], inf["radius_km"], inf["eps_c"])
    ref_sum = curve_summary(ref["mass"], ref["radius_km"], ref["eps_c"])
    if m_grid is None:
        m_hi = ref_sum["m_max"] * 0.995 if np.isfinite(ref_sum["m_max"]) else 2.0
        m_grid = np.linspace(0.9, max(1.0, m_hi), 120)
    r_inf = radius_vs_mass(inf["mass"], inf["radius_km"], m_grid)
    r_ref = radius_vs_mass(ref["mass"], ref["radius_km"], m_grid)
    ref_ok = np.isfinite(r_ref)
    cov = float((np.isfinite(r_inf) & ref_ok).sum() / max(int(ref_ok.sum()), 1))
    if data_range is None:
        data_range = eos.eps_range if hasattr(eos, "eps_range") else (2.0, 12.0)
    eps_eval = np.exp(np.linspace(math.log(data_range[0]), math.log(data_range[1]), 200))
    return {
        "r_of_m_rel_l2": rel_l2(r_inf, r_ref),
        "m_grid_coverage": cov,
        "m_max": {"inferred": inf_sum["m_max"], "true": ref_sum["m_max"]},
        "r_1.4_km": {"inferred": inf_sum["r_1.4"], "true": ref_sum["r_1.4"]},
        "delta_m_max": float(abs(inf_sum["m_max"] - ref_sum["m_max"])),
        "delta_r_1.4_km": float(abs(inf_sum["r_1.4"] - ref_sum["r_1.4"])),
        "p_rel_l2_data_range": rel_l2(eos.pressure(eps_eval), truth.pressure(eps_eval)),
        "cs2_rel_l2_data_range": rel_l2(eos.cs2(eps_eval), truth.cs2(eps_eval)),
    }


def forward_validate(
    system: PINNSystem,
    truth: EoS,
    m_grid: np.ndarray | None = None,
    eps_c_grid: np.ndarray | None = None,
    data_range: tuple[float, float] | None = None,
    n_table: int = 800,
    method: str = "RK45",
    rtol: float = 1e-8,
) -> dict:
    """Build a PCHIP ``TabulatedEoS`` from ``system``, run RK45, and compare against ``truth``."""
    tab = tabulated_from_system(system, n_table)
    if eps_c_grid is None:
        eps_c_grid = np.exp(np.linspace(math.log(system.anchor.eps_a * 1.2), float(system.s_range[1]), 150))
    if data_range is None:
        data_range = (float(system.anchor.eps_a), float(math.exp(float(system.eos.x_max))))
    return forward_validate_eos(
        tab, truth, m_grid=m_grid, eps_c_grid=eps_c_grid, data_range=data_range, method=method, rtol=rtol
    )


def consistency_gap(
    system: PINNSystem,
    eps_c_range: tuple[float, float] | None = None,
    n: int = 8,
    n_table: int = 800,
    method: str = "RK45",
    rtol: float = 1e-8,
) -> dict[str, float]:
    """Label-free self-consistency gap: PINN surrogate vs classical RK45 on the PINN's own EoS."""
    if eps_c_range is None:
        lo = max(float(system.anchor.eps_a) * 3.0, float(math.exp(system.s_range[0])) * 3.0, 2.0)
        hi = float(math.exp(system.s_range[1])) * 0.9
        eps_c_range = (lo, hi)
    eps_grid = np.exp(np.linspace(math.log(eps_c_range[0]), math.log(eps_c_range[1]), int(n)))
    tab = tabulated_from_system(system, n_table)
    dm, dr, dp = [], [], []
    for ec in eps_grid:
        try:
            sol = solve_tov(tab, float(ec), method=method, rtol=rtol, n_out=200)
        except (RuntimeError, ValueError):
            continue
        pin = system.profiles(float(ec), n=200)
        rt_ref = sol.r / sol.radius
        p_ref = np.interp(pin["r_tilde"], rt_ref, sol.p)
        core = pin["r_tilde"] <= 0.97
        dm.append(abs(float(pin["m"][-1]) - sol.mass) / max(sol.mass, 1e-12))
        dr.append(abs(float(pin["R_km"]) - sol.radius_km) / max(sol.radius_km, 1e-12))
        dp.append(rel_l2(pin["p"][core], p_ref[core]))
    if not dm:
        return {
            "mean_rel_M": float("inf"),
            "max_rel_M": float("inf"),
            "mean_rel_R": float("inf"),
            "max_rel_R": float("inf"),
            "mean_rel_l2_P": float("inf"),
            "max_rel_l2_P": float("inf"),
            "n_valid": 0,
            "n_total": int(n),
            "score": float("inf"),
        }
    mean_m, max_m = float(np.mean(dm)), float(np.max(dm))
    mean_r, max_r = float(np.mean(dr)), float(np.max(dr))
    mean_p, max_p = float(np.nanmean(dp)), float(np.nanmax(dp))
    fail_pen = 10.0 * (int(n) - len(dm)) / max(int(n), 1)
    score = mean_m + mean_r + (0.0 if not np.isfinite(mean_p) else mean_p) + fail_pen
    return {
        "mean_rel_M": mean_m,
        "max_rel_M": max_m,
        "mean_rel_R": mean_r,
        "max_rel_R": max_r,
        "mean_rel_l2_P": mean_p,
        "max_rel_l2_P": max_p,
        "n_valid": int(len(dm)),
        "n_total": int(n),
        "score": float(score),
    }
