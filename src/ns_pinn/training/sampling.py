"""Collocation sampling over ``(r~, s = ln eps_c)``: Sobol / Latin-hypercube + residual-based refinement (RAR)."""
from __future__ import annotations

import warnings

import numpy as np
import torch
from scipy.stats import qmc


class CollocationSampler:
    """Quasi-random points in ``r~ in [r_min, r_max] x s in [s_min, s_max]``.

    ``r~`` is warped as ``r~ = r_min + (r_max - r_min) (1 - (1-u)^kappa)`` (``kappa > 1``) which clusters points
    towards the free surface where the crust makes the solution steep.  ``r~ = 0`` is never sampled.
    """

    def __init__(self, s_min: float, s_max: float, r_min: float = 1e-3, r_max: float = 0.9999,
                 kappa: float = 1.8, method: str = "sobol", seed: int = 0, dtype: torch.dtype | None = None):
        if method not in ("sobol", "lhs", "random"):
            raise ValueError("method must be 'sobol', 'lhs' or 'random'")
        self.s_min, self.s_max = float(s_min), float(s_max)
        self.r_min, self.r_max, self.kappa = float(r_min), float(r_max), float(kappa)
        self.method, self.seed = method, int(seed)
        self.dtype = dtype or torch.get_default_dtype()

    def _unit(self, n: int, draw: int) -> np.ndarray:
        seed = self.seed * 100_003 + draw
        if self.method == "sobol":
            eng = qmc.Sobol(d=2, scramble=True, seed=seed)
            if n & (n - 1) == 0:
                return eng.random_base2(int(np.log2(n)))
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)  # balance warning for non power-of-2 n
                return eng.random(n)
        if self.method == "lhs":
            return qmc.LatinHypercube(d=2, seed=seed).random(n)
        return np.random.default_rng(seed).random((n, 2))

    def sample(self, n: int, draw: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
        u = self._unit(n, draw)
        r = self.r_min + (self.r_max - self.r_min) * (1.0 - (1.0 - u[:, 0]) ** self.kappa)
        s = self.s_min + (self.s_max - self.s_min) * u[:, 1]
        return torch.as_tensor(r, dtype=self.dtype), torch.as_tensor(s, dtype=self.dtype)


class RARBuffer:
    """Residual-based adaptive refinement: keep the worst-residual candidates as extra collocation points."""

    def __init__(self, max_extra: int = 2048):
        self.max_extra = int(max_extra)
        self.r = torch.empty(0)
        self.s = torch.empty(0)

    def __len__(self) -> int:
        return len(self.r)

    def refine(self, system, sampler: CollocationSampler, n_candidates: int, n_add: int, draw: int) -> float:
        """Score a fresh candidate pool with the current residual and add the ``n_add`` worst points."""
        from ..physics.residuals import tov_residuals  # local import: avoid cycle

        r, s = sampler.sample(n_candidates, draw=10_000 + draw)
        score = []
        for rc, sc in zip(r.split(8192), s.split(8192)):
            out = tov_residuals(system, rc, sc)
            score.append((out["res_m"] ** 2 + out["res_p"] ** 2).detach())
        score = torch.cat(score)
        idx = torch.topk(score, min(n_add, len(score))).indices
        self.r = torch.cat([self.r.to(r.dtype), r[idx]])[-self.max_extra:]
        self.s = torch.cat([self.s.to(s.dtype), s[idx]])[-self.max_extra:]
        return float(score.mean())

    def extend(self, r: torch.Tensor, s: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if len(self) == 0:
            return r, s
        return torch.cat([r, self.r.to(r.dtype)]), torch.cat([s, self.s.to(s.dtype)])
