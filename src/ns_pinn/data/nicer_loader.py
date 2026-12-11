"""NICER X-ray pulsar (M, R) posteriors: density models, likelihood adapter and a mock fallback.

Real NICER posterior samples are public (Zenodo releases of Riley+2019/2021, Miller+2019/2021,
Choudhury+2024) but need a manual download.  So that every script runs out-of-the-box, if no sample file
is supplied :func:`load_nicer_likelihood` writes a **mock** posterior file (``data/nicer_mock_posteriors.npz``)
whose marginal summary statistics are reconstructed from the *published credible intervals* (not the real
samples; the M-R correlation and the shape are assumed).  Treat results obtained with the mock as a
demonstration of the pipeline, not as physics results.  To use real data, point ``nicer.samples`` in the
config at a ``.npz`` (one array ``(N, 2)`` of ``[M/M_sun, R/km]`` per pulsar key) or at per-pulsar
``.txt``/``.csv`` files.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch

#: approximate published 68% summaries: (mean, +err, -err) for M [M_sun] and R [km], assumed M-R correlation
NICER_SUMMARY: dict[str, dict[str, tuple[float, float, float] | float]] = {
    "J0030+0451": {"M": (1.34, 0.15, 0.16), "R": (12.71, 1.14, 1.19), "corr": 0.1},  # Riley et al. 2019
    "J0740+6620": {"M": (2.072, 0.067, 0.066), "R": (12.39, 1.30, 0.98), "corr": 0.0},  # Riley et al. 2021
    "J0437-4715": {"M": (1.418, 0.037, 0.037), "R": (11.36, 0.95, 0.63), "corr": 0.0},  # Choudhury et al. 2024
}


def _split_normal(z: np.ndarray, mean: float, up: float, down: float) -> np.ndarray:
    return mean + np.where(z > 0, up, down) * z


def make_mock_samples(name: str, n: int = 4000, seed: int = 0) -> np.ndarray:
    """Correlated two-piece-normal samples ``(n, 2)`` of ``[M, R]`` matching the published summary."""
    s = NICER_SUMMARY[name]
    rng = np.random.default_rng(seed + (abs(hash(name)) % 10_000))
    z1 = rng.standard_normal(n)
    z2 = s["corr"] * z1 + math.sqrt(1 - s["corr"] ** 2) * rng.standard_normal(n)
    m = _split_normal(z1, *s["M"])
    r = _split_normal(z2, *s["R"])
    return np.stack([m, r], axis=1)


def write_mock_posteriors(path: str | Path, n: int = 4000, seed: int = 0) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **{k: make_mock_samples(k, n, seed) for k in NICER_SUMMARY})
    return path


def load_samples_file(path: str | Path, key: str | None = None) -> np.ndarray:
    """Load ``(N, 2)`` ``[M, R]`` samples from ``.npz`` (needs ``key``) or a 2-column text/CSV file."""
    path = Path(path)
    if path.suffix == ".npz":
        z = np.load(path)
        return np.asarray(z[key if key is not None else z.files[0]], dtype=float)[:, :2]
    return np.loadtxt(path, delimiter="," if path.suffix == ".csv" else None, comments="#")[:, :2]


# ----------------------------------------------------------------------------------------------
# Posterior density models (torch, differentiable in the evaluation point)
# ----------------------------------------------------------------------------------------------
def _fit_gmm(x: np.ndarray, k: int, iters: int = 200, seed: int = 0):
    rng = np.random.default_rng(seed)
    n, d = x.shape
    mu = x[rng.choice(n, k, replace=False)]
    cov = np.stack([np.cov(x.T) + 1e-6 * np.eye(d)] * k)
    w = np.full(k, 1.0 / k)
    for _ in range(iters):
        logp = np.stack([
            -0.5 * np.einsum("ni,ij,nj->n", x - mu[j], np.linalg.inv(cov[j]), x - mu[j])
            - 0.5 * np.log(np.linalg.det(2 * np.pi * cov[j])) + np.log(w[j]) for j in range(k)], axis=1)
        logp -= logp.max(axis=1, keepdims=True)
        resp = np.exp(logp)
        resp /= resp.sum(axis=1, keepdims=True)
        nk = resp.sum(0) + 1e-12
        w = nk / n
        mu = (resp.T @ x) / nk[:, None]
        for j in range(k):
            dx = x - mu[j]
            cov[j] = (resp[:, j, None] * dx).T @ dx / nk[j] + 1e-6 * np.eye(d)
    return w, mu, cov


class PosteriorDensity:
    """``log p(M, R)`` of one pulsar. ``kind``: ``'kde'`` (Scott bandwidth), ``'gaussian'`` or ``'gmm'``."""

    def __init__(self, samples: np.ndarray, kind: str = "kde", max_samples: int = 2000, n_components: int = 3,
                 seed: int = 0, dtype: torch.dtype | None = None):
        dt = dtype or torch.get_default_dtype()
        x = np.asarray(samples, dtype=float)
        if len(x) > max_samples:
            x = x[np.random.default_rng(seed).choice(len(x), max_samples, replace=False)]
        self.kind = kind
        self.mean = x.mean(0)
        self.cov = np.cov(x.T)
        t = lambda a: torch.as_tensor(np.asarray(a), dtype=dt)  # noqa: E731
        if kind == "kde":
            h = len(x) ** (-1.0 / 6.0)  # Scott's rule, d = 2
            hmat = h**2 * self.cov
            self.x = t(x)
            self.prec = t(np.linalg.inv(hmat))
            self.log_norm = -math.log(len(x)) - 0.5 * math.log(np.linalg.det(2 * math.pi * hmat))
        elif kind == "gaussian":
            self.mu = t(self.mean)
            self.prec = t(np.linalg.inv(self.cov))
            self.log_norm = -0.5 * math.log(np.linalg.det(2 * math.pi * self.cov))
        elif kind == "gmm":
            w, mu, cov = _fit_gmm(x, n_components, seed=seed)
            self.logw = t(np.log(w))
            self.mu = t(mu)
            self.prec_k = t(np.stack([np.linalg.inv(c) for c in cov]))
            self.log_det = t(np.array([math.log(np.linalg.det(2 * math.pi * c)) for c in cov]))
        else:
            raise ValueError(f"unknown density kind {kind!r}")

    def log_prob(self, pts: torch.Tensor) -> torch.Tensor:
        """``pts``: ``(J, 2)`` columns ``[M, R_km]`` -> ``(J,)``."""
        if self.kind == "kde":
            d = pts[:, None, :] - self.x[None, :, :]
            q = torch.einsum("jni,ik,jnk->jn", d, self.prec, d)
            return torch.logsumexp(-0.5 * q, dim=1) + self.log_norm
        if self.kind == "gaussian":
            d = pts - self.mu
            return -0.5 * torch.einsum("ji,ik,jk->j", d, self.prec, d) + self.log_norm
        d = pts[:, None, :] - self.mu[None, :, :]
        q = torch.einsum("jki,kil,jkl->jk", d, self.prec_k, d)
        return torch.logsumexp(self.logw - 0.5 * (q + self.log_det), dim=1)


class NICERLikelihood:
    """Sum over pulsars of ``-log (1/J) sum_j p_k(M(eps_j), R(eps_j))`` (central density marginalised)."""

    name = "nicer"

    def __init__(self, densities: dict[str, PosteriorDensity]):
        self.densities = densities

    def nll(self, mass_curve: torch.Tensor, radius_curve_km: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        pts = torch.stack([mass_curve, radius_curve_km], dim=-1)
        n_valid = torch.log(mask.sum().to(pts.dtype))
        total = pts.new_zeros(())
        for dens in self.densities.values():
            lp = dens.log_prob(pts).masked_fill(~mask, float("-inf"))
            total = total - (torch.logsumexp(lp, dim=0) - n_valid)
        return total

    @property
    def pulsars(self) -> list[str]:
        return list(self.densities)


def load_nicer_likelihood(
    pulsars: list[str] | None = None,
    samples: str | dict | None = None,
    kind: str = "kde",
    mock_path: str | Path = "data/nicer_mock_posteriors.npz",
    max_samples: int = 2000,
    seed: int = 0,
) -> tuple[NICERLikelihood, dict[str, np.ndarray], bool]:
    """Build the NICER likelihood. Returns ``(likelihood, samples_by_pulsar, used_mock)``.

    ``samples`` may be ``None`` (use/generate mock file), a path to an ``.npz`` keyed by pulsar name, or a
    dict ``{pulsar: path}`` to per-pulsar files.
    """
    pulsars = list(pulsars) if pulsars else list(NICER_SUMMARY)
    used_mock = False
    data: dict[str, np.ndarray] = {}
    if isinstance(samples, dict):
        for k in pulsars:
            data[k] = load_samples_file(samples[k], k)
    else:
        path = Path(samples) if samples else Path(mock_path)
        if not path.exists():
            if samples:
                raise FileNotFoundError(path)
            write_mock_posteriors(path, seed=seed)
        used_mock = samples is None
        for k in pulsars:
            data[k] = load_samples_file(path, k)
    dens = {k: PosteriorDensity(v, kind=kind, max_samples=max_samples, seed=seed) for k, v in data.items()}
    return NICERLikelihood(dens), data, used_mock
