"""Differentiable TOV solver in PyTorch integrating in ``u = sqrt(ln(P_c / P))``.

Using ``y = ln(P / P_c) = -u^2`` fixes the stellar surface at ``u_s = sqrt(ln(P_c / P_surf))``
with no free boundary, removes the square-root singularity of ``r(P)`` at the centre, and
allows one vectorised fixed-step RK4 integration across a batch of central densities with
gradients flowing back through ``EoSTable.x_of_ln_p`` into ``EoSNet``.
"""
from __future__ import annotations

import math

import torch

from .. import units as U
from ..models.eos_net import EoSTable

FPK = U.FOUR_PI_K


def _rk4_integrate(
    table: EoSTable,
    eps_c: torch.Tensor,
    n_steps: int = 300,
    u0: float = 0.02,
    profile_stride: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor] | None]:
    eps_c = eps_c.reshape(-1)
    ln_pc = table.ln_p_of_x(torch.log(eps_c))
    pc = torch.exp(ln_pc)
    ln_p_surf = table.ln_p[0]
    us = torch.sqrt(torch.clamp(ln_pc - ln_p_surf, min=1e-8))

    # Central Taylor series: r(u) = c*u + O(u^3), m = (4 pi k / 3) eps_c r^3
    c2 = 3.0 * pc / (2.0 * math.pi * U.K_GEO * torch.clamp((eps_c + pc) * (eps_c + 3.0 * pc), min=1e-30))
    c = torch.sqrt(torch.clamp(c2, min=1e-30))
    r = c * u0
    m = (FPK / 3.0) * eps_c * (r**3)
    du = (us - u0) / float(n_steps)

    # P(u) and eps(P(u)) do not depend on (r, m), so evaluate all RK4 nodes in one vectorised lookup.
    tau = torch.linspace(0.0, 1.0, 2 * n_steps + 1, dtype=eps_c.dtype, device=eps_c.device)[:, None]
    u_nodes = u0 + (us - u0)[None, :] * tau
    ln_p_nodes = ln_pc[None, :] - u_nodes * u_nodes
    p_nodes = torch.exp(ln_p_nodes)
    eps_nodes = torch.exp(table.x_of_ln_p(ln_p_nodes))

    prof_r: list[torch.Tensor] = []
    prof_m: list[torch.Tensor] = []
    prof_lnp: list[torch.Tensor] = []

    for step in range(n_steps):
        k = 2 * step
        if profile_stride > 0 and step % profile_stride == 0 and step > 0:
            prof_r.append(r)
            prof_m.append(m)
            prof_lnp.append(ln_p_nodes[k])

        u1, p1, e1 = u_nodes[k], p_nodes[k], eps_nodes[k]
        rs = torch.clamp(r, min=1e-12)
        k1r = (
            2.0
            * u1
            * p1
            * rs
            * torch.clamp(rs - 2.0 * m, min=1e-6 * rs)
            / torch.clamp((e1 + p1) * (m + FPK * (rs**3) * p1), min=1e-30)
        )
        k1m = FPK * (rs**2) * e1 * k1r

        u2, p2, e2 = u_nodes[k + 1], p_nodes[k + 1], eps_nodes[k + 1]
        r2, m2 = r + 0.5 * du * k1r, m + 0.5 * du * k1m
        rs2 = torch.clamp(r2, min=1e-12)
        k2r = (
            2.0
            * u2
            * p2
            * rs2
            * torch.clamp(rs2 - 2.0 * m2, min=1e-6 * rs2)
            / torch.clamp((e2 + p2) * (m2 + FPK * (rs2**3) * p2), min=1e-30)
        )
        k2m = FPK * (rs2**2) * e2 * k2r

        r3, m3 = r + 0.5 * du * k2r, m + 0.5 * du * k2m
        rs3 = torch.clamp(r3, min=1e-12)
        k3r = (
            2.0
            * u2
            * p2
            * rs3
            * torch.clamp(rs3 - 2.0 * m3, min=1e-6 * rs3)
            / torch.clamp((e2 + p2) * (m3 + FPK * (rs3**3) * p2), min=1e-30)
        )
        k3m = FPK * (rs3**2) * e2 * k3r

        u4, p4, e4 = u_nodes[k + 2], p_nodes[k + 2], eps_nodes[k + 2]
        r4, m4 = r + du * k3r, m + du * k3m
        rs4 = torch.clamp(r4, min=1e-12)
        k4r = (
            2.0
            * u4
            * p4
            * rs4
            * torch.clamp(rs4 - 2.0 * m4, min=1e-6 * rs4)
            / torch.clamp((e4 + p4) * (m4 + FPK * (rs4**3) * p4), min=1e-30)
        )
        k4m = FPK * (rs4**2) * e4 * k4r

        r = r + (du / 6.0) * (k1r + 2.0 * k2r + 2.0 * k3r + k4r)
        m = m + (du / 6.0) * (k1m + 2.0 * k2m + 2.0 * k3m + k4m)

    if profile_stride > 0 and prof_r:
        prof = {
            "r": torch.stack(prof_r, dim=0),
            "m": torch.stack(prof_m, dim=0),
            "ln_p": torch.stack(prof_lnp, dim=0),
            "R": r,
            "M": m,
        }
        return m, r, prof
    return m, r, None


def tov_mr_torch(table: EoSTable, eps_c: torch.Tensor, n_steps: int = 300, u0: float = 0.02) -> tuple[torch.Tensor, torch.Tensor]:
    """Differentiable ``M [M_sun]`` and ``R [R0]`` for a batch of central densities; fixed-step RK4 in ``u``."""
    m, r, _ = _rk4_integrate(table, eps_c, n_steps=n_steps, u0=u0, profile_stride=0)
    return m, r


def tov_solve_torch(
    table: EoSTable, eps_c: torch.Tensor, n_steps: int = 300, u0: float = 0.02, n_prof: int = 12
) -> dict[str, torch.Tensor]:
    """Differentiable TOV solve returning ``M``, ``R`` and ``~n_prof`` sampled interior profile points."""
    stride = max(1, n_steps // max(n_prof + 1, 1))
    m, r, prof = _rk4_integrate(table, eps_c, n_steps=n_steps, u0=u0, profile_stride=stride)
    assert prof is not None
    return prof
