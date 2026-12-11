"""Hard-BC structure ansatz and autograd residuals: origin regularity, shapes, NaN-freeness."""
import math

import numpy as np
import pytest
import torch

from ns_pinn import units as U
from ns_pinn.models.pinn_system import PINNSystem
from ns_pinn.physics.residuals import causality_report, tov_residuals


@pytest.fixture(autouse=True)
def _f64():
    old = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    yield
    torch.set_default_dtype(old)


def _cfg(mode="causal", ff=0):
    return {"model": {"eos": {"mode": mode, "width": 16, "depth": 2},
                      "structure": {"width": 24, "depth": 3, "fourier_features": ff}},
            "sampling": {"eps_c_max": 22.0}}


@pytest.fixture(params=["causal", "direct"])
def system(request):
    return PINNSystem.from_config(_cfg(request.param), seed=0)


def _pts(system, n=64):
    g = torch.Generator().manual_seed(0)
    r = 1e-3 + (0.9999 - 1e-3) * torch.rand(n, generator=g)
    s = system.s_range[0] + (system.s_range[1] - system.s_range[0]) * torch.rand(n, generator=g)
    return r, s


def test_shapes_and_finiteness(system):
    r, s = _pts(system)
    out = tov_residuals(system, r, s)
    for k in ("res_m", "res_p", "eps", "p", "m", "R"):
        assert out[k].shape == r.shape
        assert torch.isfinite(out[k]).all(), k


def test_gradients_are_finite_through_residuals(system):
    r, s = _pts(system)
    out = tov_residuals(system, r, s)
    (out["res_m"].pow(2).mean() + out["res_p"].pow(2).mean()).backward()
    grads = [p.grad for p in system.parameters() if p.grad is not None]
    assert len(grads) > 10
    assert all(torch.isfinite(g).all() for g in grads)


def test_origin_is_regular_no_nan():
    """r~ = 0 and a tiny r~ must give finite residuals and gradients (no 0/0)."""
    sy = PINNSystem.from_config(_cfg(), seed=1)
    r = torch.tensor([0.0, 1e-12, 1e-6, 1e-3])
    s = torch.full((4,), 1.5)
    out = tov_residuals(sy, r, s)
    assert torch.isfinite(out["res_m"]).all() and torch.isfinite(out["res_p"]).all()
    (out["res_m"].pow(2).sum() + out["res_p"].pow(2).sum()).backward()
    assert all(torch.isfinite(p.grad).all() for p in sy.parameters() if p.grad is not None)


def test_hard_boundary_conditions_hold_exactly(system):
    s = torch.linspace(*system.s_range, 7)
    table = system.eos_table()
    ln_pc = table.ln_p_of_x(s)
    centre = system.structure(torch.zeros_like(s), s, ln_pc)
    assert torch.all(centre["m"] == 0.0)  # m(0) = 0
    assert torch.allclose(centre["ln_p"], ln_pc, atol=1e-14)  # P(0) = P_c
    surface = system.structure(torch.ones_like(s), s, ln_pc)
    assert torch.allclose(surface["ln_p"], system.structure.ln_p_surf.expand_as(s), atol=1e-10)  # P(R) = P_surf


def test_taylor_behaviour_at_origin():
    """m(r) -> (4 pi k / 3) eps_c r^3 and dP/dr -> 0 as r -> 0."""
    sy = PINNSystem.from_config(_cfg(), seed=2)
    s = torch.full((1,), math.log(6.0))
    r = torch.tensor([1e-3], requires_grad=True)
    ln_pc = sy.eos_table().ln_p_of_x(s)
    out = sy.structure(r, s, ln_pc)
    ratio = out["m"] / (U.FOUR_PI_K / 3.0 * 6.0 * (out["R"] * r) ** 3)
    assert abs(float(ratio) - 1.0) < 1e-5
    (dlnp,) = torch.autograd.grad(out["ln_p"].sum(), r)
    # d ln P / d r~ = O(r~): at r~ = 1e-3 it is |2 L r~ shape| ~ 0.07, and it vanishes linearly towards the centre
    assert abs(float(dlnp)) < 0.5
    r2 = torch.tensor([1e-6], requires_grad=True)
    (dlnp2,) = torch.autograd.grad(sy.structure(r2, s, ln_pc)["ln_p"].sum(), r2)
    assert abs(float(dlnp2)) < 1e-3 and abs(float(dlnp2)) < 0.05 * abs(float(dlnp))


def test_fourier_feature_embedding_runs():
    sy = PINNSystem.from_config(_cfg(ff=4), seed=3)
    r, s = _pts(sy)
    out = tov_residuals(sy, r, s)
    assert torch.isfinite(out["res_p"]).all()


def test_exact_solution_has_small_residual():
    """Feed an RK45 solution of a known EoS through the residual formulas: they must vanish (validates algebra)."""
    from ns_pinn.physics.eos_analytical import build_truth
    from ns_pinn.physics.tov_solver import solve_tov

    eos = build_truth("polytrope", gamma=2.75)
    sol = solve_tov(eos, 6.0, rtol=1e-11, n_out=2000)
    r, m, p, eps = (torch.as_tensor(a) for a in (sol.r, sol.m, sol.p, sol.eps))
    # finite-difference check of both ODEs in the regularised form
    dm = torch.gradient(m, spacing=(r,))[0]
    rhs_m = U.FOUR_PI_K * r**2 * eps
    sel = slice(50, 1700)  # finite differences on a uniform grid are only accurate away from the steep crust
    assert torch.allclose(dm[sel], rhs_m[sel], rtol=5e-3)
    dp = torch.gradient(p, spacing=(r,))[0]
    rhs_p = -(eps + p) * (m + U.FOUR_PI_K * r**3 * p) / (r * (r - 2 * m))
    assert torch.allclose(dp[sel], rhs_p[sel], rtol=5e-3)


def test_causality_report_keys(system):
    rep = causality_report(system, n=200)
    assert set(rep) >= {"cs2_min", "cs2_max", "p_monotone", "frac_acausal", "frac_unstable"}
    if system.eos.mode == "causal":
        assert rep["frac_acausal"] == 0 and rep["frac_unstable"] == 0 and rep["p_monotone"]


def test_mass_radius_and_profiles_api(system):
    mr = system.mass_radius(np.array([2.0, 5.0, 10.0]))
    assert mr["mass"].shape == (3,) and np.all(np.isfinite(mr["radius_km"]))
    pr = system.profiles(5.0, n=50)
    assert pr["m"].shape == (50,) and np.isfinite(pr["eps"]).all()
    assert pr["r_km"][0] == 0.0
