"""Neural equation of state ``eps -> P(eps)``.

Two parameterisations (selected with ``mode``), both anchored at the crust/core matching point
``(eps_a, P_a)`` so that ``P(eps_a) = P_a`` holds *exactly*:

``'causal'`` (default)
    The network predicts the squared sound speed ``c_s^2(x) = sigmoid(MLP(x))`` with ``x = ln eps``;
    the pressure is the differentiable Gauss-Legendre quadrature
    ``P(eps) = P_a + int_{x_a}^{x} c_s^2(t) e^t dt``.
    Hence ``0 < c_s^2 < 1`` and ``dP/d eps > 0`` *by construction*.

``'direct'`` (ablation baseline)
    The network predicts ``ln P(x) = ln P_a + gamma0 (x - x_a) + MLP(x) - MLP(x_a)`` directly.
    ``c_s^2 = (P/eps) d ln P / d x`` is obtained with ``torch.autograd`` and causality / monotonicity are
    encouraged by a soft penalty (:meth:`EoSNet.causality_penalty`).

Both modes give the *whole EoS* as a table (:meth:`EoSNet.table`) used by the structure residuals to
look up ``eps(P)`` via differentiable interpolation (:class:`EoSTable`).
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn

from ..physics.eos_analytical import CrustAnchor, EPS_SURFACE

class SinActivation(nn.Module):
    """Sinusoidal activation ``sin(omega_0 x)`` (Sitzmann et al. 2020, SIREN)."""

    def __init__(self, omega_0: float = 30.0):
        super().__init__()
        self.omega_0 = float(omega_0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sin(self.omega_0 * x)


_ACTS = {"silu": nn.SiLU, "tanh": nn.Tanh, "gelu": nn.GELU}


def make_mlp(in_dim: int, out_dim: int, width: int, depth: int, activation: str = "silu") -> nn.Sequential:
    """Fully-connected net with ``depth`` hidden layers and smooth activations (or ``'siren'``)."""
    layers: list[nn.Module] = []
    d = in_dim
    if activation == "siren":
        omega_0 = 30.0
        for i in range(depth):
            lin = nn.Linear(d, width)
            with torch.no_grad():
                bound = (1.0 / d) if i == 0 else (math.sqrt(6.0 / d) / omega_0)
                lin.weight.uniform_(-bound, bound)
                lin.bias.zero_()
            layers += [lin, SinActivation(omega_0)]
            d = width
    else:
        act = _ACTS[activation]
        for _ in range(depth):
            lin = nn.Linear(d, width)
            nn.init.xavier_normal_(lin.weight)
            nn.init.zeros_(lin.bias)
            layers += [lin, act()]
            d = width
    last = nn.Linear(d, out_dim)
    if activation == "siren":
        with torch.no_grad():
            b = math.sqrt(6.0 / d) / 30.0 * 0.1
            last.weight.uniform_(-b, b)
            last.bias.zero_()
    else:
        nn.init.xavier_normal_(last.weight, gain=0.1)
        nn.init.zeros_(last.bias)
    layers.append(last)
    return nn.Sequential(*layers)


def interp_linear(xq: torch.Tensor, xp: torch.Tensor, fp: torch.Tensor) -> torch.Tensor:
    """Differentiable piecewise-linear interpolation (linear extrapolation outside ``xp``).

    ``xp`` must be ascending 1-D. Gradients flow into ``xq`` and ``fp``.
    """
    idx = torch.searchsorted(xp.detach().contiguous(), xq.detach().contiguous()).clamp(1, xp.numel() - 1)
    x0, x1 = xp[idx - 1], xp[idx]
    f0, f1 = fp[idx - 1], fp[idx]
    t = (xq - x0) / (x1 - x0)
    return f0 + t * (f1 - f0)


class EoSTable:
    """Snapshot of the full EoS (analytic crust + current neural core) as ``(x = ln eps, ln P)`` arrays."""

    def __init__(self, x: torch.Tensor, ln_p: torch.Tensor):
        self.x = x
        self.ln_p = ln_p

    def ln_p_of_x(self, x: torch.Tensor) -> torch.Tensor:
        return interp_linear(x, self.x, self.ln_p)

    def x_of_ln_p(self, ln_p: torch.Tensor) -> torch.Tensor:
        """Inverse ``ln eps (ln P)``; extrapolates linearly (low-density power law) below the table."""
        return interp_linear(ln_p, self.ln_p, self.x)


class EoSNet(nn.Module):
    """Unknown EoS above the crust anchor; see module docstring."""

    def __init__(
        self,
        anchor: CrustAnchor,
        eps_max: float = 25.0,
        mode: str = "causal",
        width: int = 48,
        depth: int = 3,
        activation: str = "silu",
        n_quad: int = 12,
        cs2_init: float = 0.25,
        gamma_init: float = 2.5,
        n_table: int = 256,
        table_quad: int = 4,
        n_crust: int = 600,
    ):
        super().__init__()
        if mode not in ("causal", "direct"):
            raise ValueError("mode must be 'causal' or 'direct'")
        self.mode = mode
        self.n_table = int(n_table)
        x_a = anchor.ln_eps_a
        x_max = math.log(eps_max)
        self.register_buffer("x_a", torch.tensor(x_a))
        self.register_buffer("x_max", torch.tensor(x_max))
        self.register_buffer("ln_p_a", torch.tensor(anchor.ln_p_a))
        self.p_a = float(anchor.p_a)
        self.eps_a = float(anchor.eps_a)
        self.cs2_a = float(anchor.cs2_a)
        self.eps_max = float(eps_max)
        self.gamma_init = float(gamma_init)
        self.x_mid = 0.5 * (x_a + x_max)
        self.x_half = 0.5 * (x_max - x_a)

        self.net = make_mlp(1, 1, width, depth, activation)
        if mode == "causal":
            c = min(max(cs2_init, 1e-3), 1 - 1e-3)
            nn.init.constant_(self.net[-1].bias, math.log(c / (1 - c)))
        xs, ws = np.polynomial.legendre.leggauss(n_quad)
        self.register_buffer("gl_x", torch.tensor(xs))
        self.register_buffer("gl_w", torch.tensor(ws))
        xs, ws = np.polynomial.legendre.leggauss(table_quad)
        self.register_buffer("tq_x", torch.tensor(xs))
        self.register_buffer("tq_w", torch.tensor(ws))

        # static analytic crust (below the anchor) for the full-EoS table
        cx, cl = anchor.table(EPS_SURFACE, n_crust)
        self.register_buffer("crust_x", torch.tensor(cx))
        self.register_buffer("crust_ln_p", torch.tensor(cl))

    # ------------------------------------------------------------------------------
    # core quantities
    # ------------------------------------------------------------------------------
    def _norm(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.x_mid) / self.x_half

    def _net(self, x: torch.Tensor) -> torch.Tensor:
        shp = x.shape
        return self.net(self._norm(x).reshape(-1, 1)).reshape(shp)

    def cs2_of_x(self, x: torch.Tensor) -> torch.Tensor:
        """Squared sound speed. Analytic (sigmoid) in causal mode; autograd in direct mode."""
        if self.mode == "causal":
            return torch.sigmoid(self._net(x))
        return self.cs2_autograd(torch.exp(x), create_graph=self.training)

    def ln_pressure(self, x: torch.Tensor, n_quad: int | None = None) -> torch.Tensor:
        """``ln P`` at ``x = ln eps`` (``x >= x_a``)."""
        if self.mode == "direct":
            g = self._net(x) - self._net(self.x_a.expand_as(x))
            return self.ln_p_a + self.gamma_init * (x - self.x_a) + g
        half = 0.5 * (x - self.x_a)  # (...,)
        t = self.x_a + half.unsqueeze(-1) * (1.0 + self.gl_x)  # (..., n)
        integrand = torch.sigmoid(self._net(t)) * torch.exp(t)
        p = self.p_a + half * (self.gl_w * integrand).sum(-1)
        return torch.log(p)

    def pressure(self, eps: torch.Tensor) -> torch.Tensor:
        return torch.exp(self.ln_pressure(torch.log(eps)))

    def cs2_autograd(self, eps: torch.Tensor, create_graph: bool = False) -> torch.Tensor:
        """``c_s^2 = dP/d eps`` through ``torch.autograd`` (works for both modes, also under ``no_grad``).

        With ``create_graph=True`` the result stays differentiable w.r.t. the network weights (used by the soft
        causality penalty of the ``direct`` mode).
        """
        with torch.enable_grad():
            e = eps.detach().clone().requires_grad_(True)
            p = self.pressure(e)
            (dp,) = torch.autograd.grad(p.sum(), e, create_graph=create_graph)
        return dp

    # ------------------------------------------------------------------------------
    # tables
    # ------------------------------------------------------------------------------
    def core_table(self, n: int | None = None):
        """``(x, ln P, c_s^2)`` on a uniform ``x`` grid from the anchor to ``eps_max`` (core only)."""
        n = n or self.n_table
        edges = torch.linspace(0.0, 1.0, n + 1, dtype=self.x_a.dtype, device=self.x_a.device)
        x = self.x_a + (self.x_max - self.x_a) * edges
        if self.mode == "direct":
            ln_p = self.ln_pressure(x)
            return x, ln_p, self.cs2_of_x(x)
        a, b = x[:-1], x[1:]
        half = 0.5 * (b - a)
        t = 0.5 * (a + b).unsqueeze(-1) + half.unsqueeze(-1) * self.tq_x  # (n, q)
        integrand = torch.sigmoid(self._net(t)) * torch.exp(t)
        cell = half * (self.tq_w * integrand).sum(-1)
        p = self.p_a + torch.cat([cell.new_zeros(1), torch.cumsum(cell, 0)])
        return x, torch.log(p), torch.sigmoid(self._net(x))

    def table(self, n: int | None = None) -> EoSTable:
        """Full-EoS table: analytic crust followed by the neural core (differentiable)."""
        x, ln_p, _ = self.core_table(n)
        return EoSTable(torch.cat([self.crust_x, x]), torch.cat([self.crust_ln_p, ln_p]))

    # ------------------------------------------------------------------------------
    # constraints
    # ------------------------------------------------------------------------------
    def causality_penalty(self, x_grid: torch.Tensor) -> torch.Tensor:
        """Soft penalty ``mean(relu(-c_s^2)^2 + relu(c_s^2 - 1)^2)``; identically zero for causal mode."""
        if self.mode == "causal":
            return x_grid.new_zeros(())
        cs2 = self.cs2_of_x(x_grid)
        return (torch.relu(-cs2) ** 2 + torch.relu(cs2 - 1.0) ** 2).mean()

    def junction_cs2_mismatch(self) -> torch.Tensor:
        """``c_s^2`` jump between the analytic crust and the neural core at the anchor."""
        xa = self.x_a.reshape(1)
        cs2 = self.cs2_of_x(xa)[0]
        return cs2 - self.cs2_a

    def smoothness_penalty(self, x_grid: torch.Tensor) -> torch.Tensor:
        """Curvature smoothness prior on ``c_s^2(ln eps)`` (second finite difference squared)."""
        dx = (x_grid[-1] - x_grid[0]) / max(len(x_grid) - 1, 1)
        cs2 = self.cs2_of_x(x_grid)
        d2 = (cs2[2:] - 2.0 * cs2[1:-1] + cs2[:-2]) / (dx * dx)
        return (d2 ** 2).mean()

    @torch.no_grad()
    def numpy_table(self, n: int = 600):
        """Detached ``(ln eps, ln P)`` numpy table of the full EoS (for the classical solver)."""
        t = self.table(n)
        return t.x.cpu().numpy().astype(float), t.ln_p.cpu().numpy().astype(float)
