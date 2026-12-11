"""Reparameterised TOV structure network with hard boundary conditions.

Free-boundary mapping ``r_tilde = r / R_star in [0, 1]``.  For a star with central energy density
``eps_c = exp(s)`` the network supplies the dimensionless profiles through the *hard ansatz*

    m(r~)     = (R r~)^3 mu(r~),             mu = (4 pi k / 3) eps_c * exp(-r~^2 softplus(z_m(r~, s)))
    ln P(r~)  = ln P_c + L r~^2 exp( h(r~, s) - h(1, s) ),   L = ln(P_surf / P_c) < 0
    R_star(s) = R_min + (R_max - R_min) sigmoid(z_R(s))

so that, *by construction*,

* ``m(0) = 0`` and the Taylor behaviour ``m ~ (4 pi k/3) eps_c r^3`` near the origin is exact
  (``mu(0) = (4 pi k/3) eps_c``);
* ``P(0) = P_c = P_EoS(eps_c)`` and ``dP/dr(0) = 0`` (because ``ln q = O(r~^2)``);
  (``h`` is the second network output ``z_p``; the ``h(1, s)`` subtraction makes the surface value exact for *any*
  ``h`` without restricting the profile shape -- an earlier ``r^4 + (1-r^4) softplus`` form could not represent
  the shallow core pressure drop and stalled the residual)
* ``P(R_star) = P_surf`` exactly, where ``P_surf = P(eps_surface)`` is the pressure of the physical surface
  (``rho = 1e5 g/cm^3``, ``~1e-14 P_c``).  This is the numerically meaningful version of ``P(R_star) = 0``: it
  keeps ``ln P`` finite and smooth (a literal ``P = 0`` makes ``ln P`` logarithmically singular and hides
  the surface layer from the residual).

Writing ``m = r^3 mu`` removes the ``0/0`` at the centre analytically (see
:mod:`ns_pinn.physics.residuals`).
"""
from __future__ import annotations

import math

import numpy as np
from scipy.ndimage import spline_filter
import torch
import torch.nn as nn
import torch.nn.functional as F

from .. import units as U
from .eos_net import make_mlp

FPK = U.FOUR_PI_K


def _bspline1d_eval(u: torch.Tensor, coeff: torch.Tensor) -> torch.Tensor:
    """Evaluate 1D cubic B-spline with prefiltered coefficients ``coeff`` of length ``N``."""
    n = coeff.shape[0]
    u_c = torch.clamp(u, 0.0, float(n - 1) - 1e-12)
    i = torch.floor(u_c).long()
    f = u_c - i.to(u.dtype)
    omf = 1.0 - f
    w0 = (omf * omf * omf) / 6.0
    w1 = (3.0 * f * f * f - 6.0 * f * f + 4.0) / 6.0
    w2 = (-3.0 * f * f * f + 3.0 * f * f + 3.0 * f + 1.0) / 6.0
    w3 = (f * f * f) / 6.0
    i0 = (i - 1).clamp(0, n - 1)
    i1 = i.clamp(0, n - 1)
    i2 = (i + 1).clamp(0, n - 1)
    i3 = (i + 2).clamp(0, n - 1)
    return w0 * coeff[i0] + w1 * coeff[i1] + w2 * coeff[i2] + w3 * coeff[i3]


def _bspline2d_eval(ur: torch.Tensor, us: torch.Tensor, coeff: torch.Tensor) -> torch.Tensor:
    """Evaluate 2D cubic B-spline with prefiltered coefficients ``coeff`` of shape ``(Nr, Ns)``."""
    nr, ns = coeff.shape
    ur_c = torch.clamp(ur, 0.0, float(nr - 1) - 1e-12)
    us_c = torch.clamp(us, 0.0, float(ns - 1) - 1e-12)
    ir, js = torch.floor(ur_c).long(), torch.floor(us_c).long()
    fr, fs = ur_c - ir.to(ur.dtype), us_c - js.to(us.dtype)

    def _w(f):
        omf = 1.0 - f
        return [
            (omf * omf * omf) / 6.0,
            (3.0 * f * f * f - 6.0 * f * f + 4.0) / 6.0,
            (-3.0 * f * f * f + 3.0 * f * f + 3.0 * f + 1.0) / 6.0,
            (f * f * f) / 6.0,
        ]

    wr = _w(fr)
    ws = _w(fs)
    ir_idx = [(ir + a).clamp(0, nr - 1) for a in (-1, 0, 1, 2)]
    js_idx = [(js + b).clamp(0, ns - 1) for b in (-1, 0, 1, 2)]
    out = torch.zeros_like(ur)
    for a in range(4):
        for b in range(4):
            out = out + wr[a] * ws[b] * coeff[ir_idx[a], js_idx[b]]
    return out


class TOVStructureNet(nn.Module):
    """Conditioned on ``(r~, s = ln eps_c)``; outputs ``m(r~)``, ``P(r~)`` and ``R_star(s)``."""

    def __init__(
        self,
        s_min: float,
        s_max: float,
        width: int = 64,
        depth: int = 4,
        activation: str = "silu",
        fourier_features: int = 0,
        fourier_scale: float = 2.0,
        radius_width: int = 32,
        radius_depth: int = 2,
        r_star_min: float = 4.0,
        r_star_max: float = 16.0,
        ln_p_surf: float = -32.0,
        seed: int | None = None,
        residual_learning: bool = False,
        ref_gamma: float = 2.5,
    ):
        super().__init__()
        self.s_min, self.s_max = float(s_min), float(s_max)
        self.register_buffer("ln_p_surf", torch.tensor(float(ln_p_surf)))
        self.r_star_min, self.r_star_max = float(r_star_min), float(r_star_max)
        self.residual_learning = bool(residual_learning)
        self.n_ff = int(fourier_features)
        in_dim = 2 + 2 * self.n_ff
        if self.n_ff > 0:
            gen = torch.Generator().manual_seed(0 if seed is None else int(seed))
            self.register_buffer("B", torch.randn(self.n_ff, generator=gen, dtype=torch.get_default_dtype()) * fourier_scale)
        self.profile = make_mlp(in_dim, 2, width, depth, activation)
        self.radius_net = make_mlp(1, 1, radius_width, radius_depth, activation)
        if self.residual_learning:
            self._init_reference_spline(float(ref_gamma))
            with torch.no_grad():
                self.profile[-1].bias.zero_()
                self.radius_net[-1].bias.zero_()
        else:
            with torch.no_grad():
                # start near a typical star: m(R)/m_Taylor ~ 0.4, shallow core pressure drop, R ~ 10 R0
                self.profile[-1].bias.copy_(torch.tensor([0.5, 0.0]))
                frac = (10.0 - self.r_star_min) / (self.r_star_max - self.r_star_min)
                self.radius_net[-1].bias.fill_(math.log(frac / (1 - frac)))

    def _init_reference_spline(self, ref_gamma: float) -> None:
        from ..physics.eos_analytical import PiecewisePolytropeEoS
        from ..physics.tov_solver import solve_tov

        eos_ref = PiecewisePolytropeEoS.single_polytrope(ref_gamma)
        nr, ns = 65, 24
        s_lo = max(self.s_min, math.log(1.2))
        s_grid = np.linspace(s_lo, self.s_max, ns)
        rt_grid = np.linspace(0.0, 1.0, nr)
        zm_tab = np.zeros((nr, ns))
        hp_tab = np.zeros((nr, ns))
        zr_tab = np.zeros(ns)
        for j, sv in enumerate(s_grid):
            ec = math.exp(sv)
            sol = solve_tov(eos_ref, ec, method="RK45", rtol=1e-7, n_out=200, max_radius=80.0)
            r_clamped = np.clip(sol.radius, self.r_star_min + 0.05, self.r_star_max - 0.05)
            frac = (r_clamped - self.r_star_min) / (self.r_star_max - self.r_star_min)
            zr_tab[j] = math.log(frac / (1.0 - frac))
            rt_sol = sol.r / sol.radius
            m_i = np.interp(rt_grid[1:], rt_sol, sol.m)
            lnp_i = np.interp(rt_grid[1:], rt_sol, np.log(sol.p))
            mu_i = m_i / np.maximum((sol.radius * rt_grid[1:]) ** 3, 1e-30)
            ratio = np.clip(mu_i / (FPK / 3.0 * ec), 1e-6, 0.99999)
            alpha = np.clip(-np.log(ratio) / (rt_grid[1:] ** 2), 1e-4, 20.0)
            zm_i = np.log(np.expm1(alpha))
            zm_tab[1:, j] = zm_i
            zm_tab[0, j] = zm_i[0]
            big_l = math.log(eos_ref.p_surface()) - math.log(sol.p_c)
            ln_q_i = lnp_i - math.log(sol.p_c)
            shape_i = np.clip(ln_q_i / (big_l * rt_grid[1:] ** 2), 1e-3, 50.0)
            hp_i = np.log(shape_i)
            hp_tab[1:, j] = hp_i
            hp_tab[0, j] = hp_i[0]
            hp_tab[:, j] -= hp_tab[-1, j]
        self.s_ref_lo = float(s_lo)
        self.s_ref_hi = float(self.s_max)
        self.register_buffer("ref_zm_c", torch.tensor(spline_filter(zm_tab, order=3, mode="nearest")))
        self.register_buffer("ref_hp_c", torch.tensor(spline_filter(hp_tab, order=3, mode="nearest")))
        self.register_buffer("ref_zr_c", torch.tensor(spline_filter(zr_tab, order=3, mode="nearest")))

    # ---------------------------------------------------------------------------------
    def s_norm(self, s: torch.Tensor) -> torch.Tensor:
        return 2.0 * (s - self.s_min) / (self.s_max - self.s_min) - 1.0

    def _features(self, r: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
        feats = [2.0 * r - 1.0, self.s_norm(s)]
        if self.n_ff > 0:
            ang = 2.0 * math.pi * r.unsqueeze(-1) * self.B
            feats.extend([torch.sin(ang), torch.cos(ang)])
            return torch.cat([f if f.dim() == 2 else f.unsqueeze(-1) for f in feats], dim=-1)
        return torch.stack(feats, dim=-1)

    def radius(self, s: torch.Tensor) -> torch.Tensor:
        """``R_star(eps_c)`` in units of R0 = G M_sun / c^2."""
        z = self.radius_net(self.s_norm(s).reshape(-1, 1)).reshape(s.shape)
        if self.residual_learning:
            ns = self.ref_zr_c.shape[0]
            us = (s - self.s_ref_lo) / (self.s_ref_hi - self.s_ref_lo) * (ns - 1)
            z = z + _bspline1d_eval(us, self.ref_zr_c)
        return self.r_star_min + (self.r_star_max - self.r_star_min) * torch.sigmoid(z)

    def _ref_profile(self, r: torch.Tensor, s: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        nr, ns = self.ref_zm_c.shape
        ur = r * (nr - 1)
        us = (s - self.s_ref_lo) / (self.s_ref_hi - self.s_ref_lo) * (ns - 1)
        return _bspline2d_eval(ur, us, self.ref_zm_c), _bspline2d_eval(ur, us, self.ref_hp_c)

    def forward(self, r: torch.Tensor, s: torch.Tensor, ln_pc: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        """Evaluate the ansatz at ``r~ in [0, 1]`` for log central density ``s`` (pressure only if ``ln_pc`` given).

        ``r`` and ``s`` are 1-D tensors of equal length.
        """
        z = self.profile(self._features(r, s))
        z_m, z_p = z[..., 0], z[..., 1]
        if self.residual_learning:
            rzm, rhp = self._ref_profile(r, s)
            z_m = z_m + rzm
            z_p = z_p + rhp
        eps_c = torch.exp(s)
        mu = FPK / 3.0 * eps_c * torch.exp(-(r**2) * F.softplus(z_m))
        big_r = self.radius(s)
        out = {"mu": mu, "R": big_r, "m": (big_r * r) ** 3 * mu, "eps_c": eps_c}
        if ln_pc is not None:
            big_l = self.ln_p_surf - ln_pc  # < 0
            h1 = self.profile(self._features(torch.ones_like(r), s))[..., 1]  # h(1, s)
            if self.residual_learning:
                _, rhp1 = self._ref_profile(torch.ones_like(r), s)
                h1 = h1 + rhp1
            shape = torch.exp(torch.clamp(z_p - h1, max=0.0 + 30.0))
            ln_q = big_l * r**2 * shape
            out.update({"shape": shape, "ln_q": ln_q, "ln_p": ln_pc + ln_q})
        return out

    def mass_radius(self, s: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Predicted ``(M [M_sun], R [km])`` for central densities ``exp(s)`` (evaluated at ``r~ = 1``)."""
        out = self.forward(torch.ones_like(s), s)
        return out["m"], out["R"] * U.R0_KM
