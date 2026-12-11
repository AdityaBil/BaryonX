"""Synthetic mass-radius datasets from a hidden ground-truth EoS (classical solver) + Gaussian noise.

Each star ``i`` is observed as ``(M_i, R_i) = (M_true, R_true) + N(0, Sigma_i)`` with its own covariance
``Sigma_i = [[sM^2, rho sM sR], [rho sM sR, sR^2]]`` (i.e. a tilted error ellipse), mimicking
X-ray / gravitational-wave (M, R) posteriors.  The hidden central density is *not* given to the PINN.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

from .. import units as U
from ..physics.eos_analytical import EoS
from ..physics.tov_solver import mass_radius_curve, solve_tov, stable_branch


@dataclass
class SyntheticDataset:
    """Container for a synthetic observation set. Units: M [M_sun], R [km]."""

    eps_c: np.ndarray  # hidden truth (dimensionless)
    mass_true: np.ndarray
    radius_true_km: np.ndarray
    mass_obs: np.ndarray
    radius_obs_km: np.ndarray
    sigma_m: np.ndarray
    sigma_r_km: np.ndarray
    corr: np.ndarray
    curve: dict = field(default_factory=dict)  # dense true M-R curve for plotting / metrics
    meta: dict = field(default_factory=dict)

    @property
    def n(self) -> int:
        return len(self.mass_obs)

    def covariances(self) -> np.ndarray:
        cov = np.zeros((self.n, 2, 2))
        cov[:, 0, 0] = self.sigma_m**2
        cov[:, 1, 1] = self.sigma_r_km**2
        cov[:, 0, 1] = cov[:, 1, 0] = self.corr * self.sigma_m * self.sigma_r_km
        return cov

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        arrays = {k: getattr(self, k) for k in (
            "eps_c", "mass_true", "radius_true_km", "mass_obs", "radius_obs_km", "sigma_m", "sigma_r_km", "corr")}
        arrays.update({f"curve_{k}": np.asarray(v) for k, v in self.curve.items()})
        np.savez(path, **arrays)

    @classmethod
    def load(cls, path: str | Path) -> "SyntheticDataset":
        z = np.load(path, allow_pickle=False)
        curve = {k[len("curve_"):]: z[k] for k in z.files if k.startswith("curve_")}
        return cls(
            **{k: z[k] for k in ("eps_c", "mass_true", "radius_true_km", "mass_obs", "radius_obs_km", "sigma_m", "sigma_r_km", "corr")},
            curve=curve,
        )


def _uniform(rng: np.random.Generator, spec, n: int) -> np.ndarray:
    lo, hi = (spec, spec) if np.isscalar(spec) else spec
    return rng.uniform(lo, hi, size=n)


def generate_dataset(
    eos: EoS,
    n_stars: int = 25,
    mass_range: tuple[float, float] = (1.0, 2.0),
    sigma_m=(0.05, 0.12),
    sigma_r_km=(0.3, 0.8),
    corr=(-0.3, 0.5),
    seed: int = 0,
    eps_c_min: float = 0.8,
    eps_c_max: float = 40.0,
    n_curve: int = 120,
) -> SyntheticDataset:
    """Draw ``n_stars`` stars uniformly in mass on the *stable* branch and add correlated noise."""
    rng = np.random.default_rng(seed)
    grid = np.exp(np.linspace(np.log(eps_c_min), np.log(eps_c_max), n_curve))
    curve = mass_radius_curve(eos, grid, rtol=1e-9)
    mask = stable_branch(curve["mass"])
    m_st, e_st = curve["mass"][mask], curve["eps_c"][mask]
    m_hi = min(mass_range[1], 0.985 * m_st.max())
    m_lo = max(mass_range[0], m_st.min() * 1.02)
    masses = np.sort(rng.uniform(m_lo, m_hi, n_stars))
    eps_c = np.exp(np.interp(masses, m_st, np.log(e_st)))  # M(eps_c) is monotone on the stable branch
    m_true = np.empty(n_stars)
    r_true = np.empty(n_stars)
    for i, e in enumerate(eps_c):
        sol = solve_tov(eos, float(e), rtol=1e-10)
        m_true[i], r_true[i] = sol.mass, sol.radius_km
    sm = _uniform(rng, sigma_m, n_stars)
    sr = _uniform(rng, sigma_r_km, n_stars)
    rho = _uniform(rng, corr, n_stars)
    z = rng.standard_normal((n_stars, 2))
    dm = sm * z[:, 0]
    dr = sr * (rho * z[:, 0] + np.sqrt(1 - rho**2) * z[:, 1])
    return SyntheticDataset(
        eps_c=eps_c, mass_true=m_true, radius_true_km=r_true,
        mass_obs=m_true + dm, radius_obs_km=r_true + dr,
        sigma_m=sm, sigma_r_km=sr, corr=rho,
        curve={"eps_c": curve["eps_c"], "mass": curve["mass"], "radius_km": curve["radius_km"]},
        meta={"seed": seed},
    )


class SyntheticMRLikelihood:
    """Marginal likelihood of per-star ``(M, R)`` data given the model M-R curve.

    The (unknown) central density of each star is marginalised with a uniform prior over the curve
    grid (restricted to the stable branch by ``mask``)::

        L_i = (1/J) sum_j N((M_i, R_i); (M(eps_j), R(eps_j)), Sigma_i)
        nll = - mean_i log L_i
    """

    name = "synthetic"

    def __init__(self, ds: SyntheticDataset, dtype: torch.dtype | None = None):
        dt = dtype or torch.get_default_dtype()
        cov = ds.covariances()
        prec = np.linalg.inv(cov)
        t = lambda a: torch.as_tensor(np.asarray(a), dtype=dt)  # noqa: E731
        self.m_obs, self.r_obs = t(ds.mass_obs), t(ds.radius_obs_km)
        self.a, self.b, self.c = t(prec[:, 0, 0]), t(prec[:, 0, 1]), t(prec[:, 1, 1])
        self.n = ds.n

    def chi2(self, mass_curve: torch.Tensor, radius_curve_km: torch.Tensor) -> torch.Tensor:
        dm = self.m_obs[:, None] - mass_curve[None, :]
        dr = self.r_obs[:, None] - radius_curve_km[None, :]
        return self.a[:, None] * dm**2 + 2.0 * self.b[:, None] * dm * dr + self.c[:, None] * dr**2

    def nll(self, mass_curve: torch.Tensor, radius_curve_km: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        logits = (-0.5 * self.chi2(mass_curve, radius_curve_km)).masked_fill(~mask[None, :], float("-inf"))
        log_l = torch.logsumexp(logits, dim=1) - torch.log(mask.sum().to(logits.dtype))
        return -log_l.mean()
