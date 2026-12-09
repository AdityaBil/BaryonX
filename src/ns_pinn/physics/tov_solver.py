"""Classical forward TOV solver (``scipy.integrate.solve_ivp``).

Integrates, in the dimensionless units of :mod:`ns_pinn.units` (``k = K_GEO``)::

    dm/dr = 4 pi k r^2 eps(P)
    dP/dr = -(eps + P) (m + 4 pi k r^3 P) / (r (r - 2 m))

from a small radius ``r0`` (using the exact Taylor expansion about the centre) outwards using DOP853
(default) or RK45, terminating on the event ``P(r) = P_surface``.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.integrate import solve_ivp

from .. import units as U
from .eos_analytical import EoS, PiecewisePolytropeEoS, LITERATURE_MR

FPK = U.FOUR_PI_K


@dataclass
class TOVSolution:
    """Result of one forward solve (all quantities dimensionless unless suffixed)."""

    eps_c: float
    p_c: float
    radius: float  # R0 units
    mass: float  # M_sun
    r: np.ndarray  # R0 units
    m: np.ndarray  # M_sun
    p: np.ndarray
    eps: np.ndarray
    n_rhs: int = 0

    @property
    def radius_km(self) -> float:
        return float(self.radius * U.R0_KM)

    @property
    def compactness(self) -> float:
        return float(self.mass / self.radius)


def central_series(eps_c: float, p_c: float, r0: float) -> tuple[float, float]:
    """Taylor expansion about the centre: ``m ~ (4pi k/3) eps_c r^3``, ``P ~ P_c - (2pi k/3)(e+P)(e+3P) r^2``."""
    m0 = FPK / 3.0 * eps_c * r0**3
    p0 = p_c - (FPK / 6.0) * (eps_c + p_c) * (eps_c + 3.0 * p_c) * r0**2
    return m0, p0


def solve_tov(
    eos: EoS,
    eps_c: float,
    *,
    p_surface: float | None = None,
    method: str = "DOP853",
    rtol: float = 1e-10,
    r0: float = 1e-5,
    n_out: int = 400,
    max_radius: float = 60.0,
) -> TOVSolution:
    """Integrate one star with central energy density ``eps_c`` (dimensionless)."""
    p_c = float(eos.pressure(eps_c))
    p_surf = float(eos.p_surface() if p_surface is None else p_surface)
    if not p_surf < p_c:
        raise ValueError("central pressure must exceed the surface pressure")
    m0, p0 = central_series(eps_c, p_c, r0)
    counter = [0]

    def rhs(r, y):
        counter[0] += 1
        m, p = y
        p = max(p, 1e-300)
        eps = float(eos.energy_density(p))
        denom = r * (r - 2.0 * m)
        dm = FPK * r * r * eps
        dp = -(eps + p) * (m + FPK * r**3 * p) / denom
        return [dm, dp]

    def surface(r, y):
        return y[1] - p_surf

    surface.terminal = True
    surface.direction = -1

    sol = solve_ivp(
        rhs,
        (r0, max_radius),
        [m0, p0],
        method=method,
        events=surface,
        rtol=rtol,
        atol=[1e-14, p_surf * 1e-4],
        dense_output=True,
    )
    if sol.t_events[0].size == 0:
        raise RuntimeError("TOV integration did not reach the stellar surface")
    radius = float(sol.t_events[0][0])
    mass = float(sol.y_events[0][0][0])
    r = np.linspace(r0, radius, n_out)
    y = sol.sol(r)
    m, p = y[0], np.maximum(y[1], 1e-300)
    return TOVSolution(
        eps_c=float(eps_c), p_c=p_c, radius=radius, mass=mass, r=r, m=m, p=p,
        eps=np.asarray(eos.energy_density(p)), n_rhs=counter[0],
    )


def mass_radius_curve(eos: EoS, eps_c_grid, **kwargs) -> dict[str, np.ndarray]:
    """Solve a sequence of stars. Returns arrays ``eps_c, M [M_sun], R [km]`` (failed solves are NaN)."""
    eps_c_grid = np.asarray(eps_c_grid, dtype=float)
    mass = np.full_like(eps_c_grid, np.nan)
    rad = np.full_like(eps_c_grid, np.nan)
    for i, e in enumerate(eps_c_grid):
        try:
            s = solve_tov(eos, float(e), **kwargs)
            mass[i], rad[i] = s.mass, s.radius_km
        except (RuntimeError, ValueError):
            pass
    return {"eps_c": eps_c_grid, "mass": mass, "radius_km": rad}


# ----------------------------------------------------------------------------------------
# Derived quantities of an (M, R) curve
# ----------------------------------------------------------------------------------------
def stable_branch(mass: np.ndarray) -> np.ndarray:
    """Boolean mask of the stable branch (up to and including the maximum mass; NaN-safe)."""
    mass = np.asarray(mass, dtype=float)
    if np.all(np.isnan(mass)):
        return np.zeros_like(mass, dtype=bool)
    i_max = int(np.nanargmax(mass))
    mask = np.zeros_like(mass, dtype=bool)
    mask[: i_max + 1] = True
    return mask & np.isfinite(mass)


def m_max(mass: np.ndarray, radius_km: np.ndarray | None = None, eps_c: np.ndarray | None = None):
    """Maximum mass (and its radius / central density if the arrays are supplied)."""
    i = int(np.nanargmax(mass))
    out = {"m_max": float(mass[i])}
    if radius_km is not None:
        out["r_at_m_max"] = float(radius_km[i])
    if eps_c is not None:
        out["eps_c_at_m_max"] = float(eps_c[i])
    return out


def radius_at_mass(mass: np.ndarray, radius_km: np.ndarray, target: float = 1.4) -> float:
    """Interpolate R(M = target) on the stable branch (NaN if the branch does not reach ``target``)."""
    mask = stable_branch(mass)
    mm, rr = np.asarray(mass)[mask], np.asarray(radius_km)[mask]
    if len(mm) < 2 or mm.max() < target or mm.min() > target:
        return float("nan")
    order = np.argsort(mm)
    return float(np.interp(target, mm[order], rr[order]))


def validate_against_literature(name: str, n: int = 60) -> dict[str, float]:
    """Compute ``M_max`` and ``R_1.4`` for a Read et al. EoS and compare with published values."""
    eos = PiecewisePolytropeEoS.from_name(name)
    grid = np.exp(np.linspace(np.log(0.8), np.log(30.0), n))
    c = mass_radius_curve(eos, grid, rtol=1e-8)
    mm = m_max(c["mass"], c["radius_km"], c["eps_c"])
    r14 = radius_at_mass(c["mass"], c["radius_km"], 1.4)
    ref_m, ref_r = LITERATURE_MR[name]
    return {"m_max": mm["m_max"], "r_1.4": r14, "ref_m_max": ref_m, "ref_r_1.4": ref_r,
            "eps_c_at_m_max": mm["eps_c_at_m_max"]}
