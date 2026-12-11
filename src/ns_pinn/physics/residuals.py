"""Autograd TOV residuals (collocation) and causality / regularity diagnostics.

Reparameterised system
----------------------
With ``r = R r~`` and the hard ansatz ``m = r^3 mu(r~)`` (see :mod:`ns_pinn.models.structure_net`)
the TOV equations become *division-free at the origin*::

    d m/d r~ = R 4 pi k r^2 eps                        ->  3 mu + r~ dmu/dr~ = 4 pi k eps
    d P/d r  = -(eps+P)(mu + 4 pi k P) r / (1 - 2 mu r^2)

(because ``(m + 4 pi k r^3 P)/(r (r - 2m)) = r (mu + 4 pi k P) / (1 - 2 mu r^2)``).  There is therefore no
``0/0`` at ``r = 0`` for any ``r~ >= 0``; nevertheless collocation points exclude ``r~ = 0`` by default
(``r_min``) as the spec requires.

Two *normalised, O(1)* residuals are used:

* mass:      ``res_m = (3 mu + r~ mu' - 4 pi k eps(P)) / (3 mu + 4 pi k eps(P))``  (local scale: an error in the
  outer layers, where eps << eps_c, still changes the surface mass M = m(R) and must not be hidden by a
  central-density normalisation)
* pressure:  ``res_p = (d ln P/d r~ - f) / (1 + |f|)``,
  ``f = -R (eps+P) r (mu + 4 pi k P) / (P (1 - 2 mu r^2))``

The log-form makes the residual scale-free across the ~14 decades of pressure between the core and the
surface, and the ``1 + |f|`` normalisation turns it into an absolute error where ``|f| = O(1)`` (the core) and
a *relative* error in the steep outer crust where ``|f|`` reaches ``1e3-1e4``.  ``ln P`` is finite everywhere
(the surface is anchored at ``P_surf``, see :mod:`ns_pinn.models.structure_net`), so no boundary weighting is
needed and the whole star, including the surface layer, is constrained.  ``eps(P)`` is obtained from the
differentiable EoS table.
"""
from __future__ import annotations

import torch

from .. import units as U

FPK = U.FOUR_PI_K
DENOM_FLOOR = 0.05  # 1 - 2m/r >= ~0.3 for any physical star; floor only guards a diverging network


def tov_residuals(system, r: torch.Tensor, s: torch.Tensor, table=None) -> dict[str, torch.Tensor]:
    """Exact autograd residuals at collocation points ``(r~, s = ln eps_c)`` (1-D tensors).

    Returns a dict with ``res_m``, ``res_p`` and diagnostic fields (``eps``, ``p``, ``m``, ``R``).
    """
    r = r.detach().clone().requires_grad_(True)
    table = table if table is not None else system.eos_table()
    # central pressure from the same differentiable table used for the eps(P) inversion (consistent + cheap)
    ln_pc = table.ln_p_of_x(s)
    out = system.structure(r, s, ln_pc)
    mu, big_r, ln_p = out["mu"], out["R"], out["ln_p"]
    p = torch.exp(ln_p)
    eps = torch.exp(table.x_of_ln_p(ln_p))

    (dmu,) = torch.autograd.grad(mu.sum(), r, create_graph=True)
    (dlnp,) = torch.autograd.grad(ln_p.sum(), r, create_graph=True)

    res_m = (3.0 * mu + r * dmu - FPK * eps) / (3.0 * mu + FPK * eps)
    rr = big_r * r
    denom = torch.clamp(1.0 - 2.0 * mu * rr**2, min=DENOM_FLOOR)
    rhs = -big_r * (eps + p) * rr * (mu + FPK * p) / (p * denom)
    res_p = (dlnp - rhs) / (1.0 + rhs.abs())
    return {"res_m": res_m, "res_p": res_p, "eps": eps, "p": p, "m": out["m"], "R": big_r, "r": r.detach()}


def causality_report(system, n: int = 2000) -> dict[str, float]:
    """Min / max of ``c_s^2`` over the core domain (autograd of ``P(eps)``) and monotonicity of ``P``."""
    eos = system.eos
    x = torch.linspace(float(eos.x_a), float(eos.x_max), n, dtype=eos.x_a.dtype)
    eps = torch.exp(x)
    cs2 = eos.cs2_autograd(eps).detach()
    with torch.no_grad():
        p = eos.pressure(eps)
    return {
        "cs2_min": float(cs2.min()),
        "cs2_max": float(cs2.max()),
        "p_monotone": bool(torch.all(p[1:] >= p[:-1])),
        "frac_acausal": float((cs2 > 1.0).double().mean()),
        "frac_unstable": float((cs2 < 0.0).double().mean()),
    }
