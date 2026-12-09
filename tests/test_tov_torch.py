"""Tests for differentiable TOV solver in u = sqrt(ln(P_c / P)) (T3)."""
import math

import numpy as np
import pytest
import torch

from ns_pinn.models.eos_net import EoSNet, EoSTable
from ns_pinn.physics.eos_analytical import EPS_SURFACE, build_truth, make_crust
from ns_pinn.physics.tov_solver import solve_tov
from ns_pinn.physics.tov_torch import tov_mr_torch, tov_solve_torch


@pytest.fixture(autouse=True)
def _f64():
    old = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    yield
    torch.set_default_dtype(old)


def _truth_table(truth, eps_max=25.0, n_core=512):
    anchor = make_crust()
    cx, cl = anchor.table(EPS_SURFACE, 600)
    xc = np.linspace(anchor.ln_eps_a, math.log(eps_max), n_core + 1)
    pc = truth.pressure(np.exp(xc))
    return EoSTable(torch.tensor(np.concatenate([cx, xc])), torch.tensor(np.concatenate([cl, np.log(pc)])))


@pytest.mark.parametrize("kind,kw", [("polytrope", {"gamma": 2.75}), ("piecewise", {"name": "SLy"})])
def test_tov_mr_torch_matches_scipy_below_1e3(kind, kw):
    truth = build_truth(kind, **kw)
    tab = _truth_table(truth)
    ecs = np.exp(np.linspace(np.log(1.5), np.log(18.0), 10))
    m_t, r_t = tov_mr_torch(tab, torch.tensor(ecs), n_steps=300)
    refs = [solve_tov(truth, float(e), method="RK45", rtol=1e-10) for e in ecs]
    m_ref = np.array([s.mass for s in refs])
    r_ref = np.array([s.radius for s in refs])
    rel_m = np.max(np.abs(m_t.numpy() - m_ref) / m_ref)
    rel_r = np.max(np.abs(r_t.numpy() - r_ref) / r_ref)
    assert rel_m < 1e-3, f"max rel err M = {rel_m}"
    assert rel_r < 1e-3, f"max rel err R = {rel_r}"


def test_tov_mr_torch_gradients_match_finite_differences():
    net = EoSNet(make_crust(), mode="causal", width=16, depth=2, n_table=256)
    ecs = torch.tensor([3.0, 6.0, 11.0])
    tab = net.table()
    m, r = tov_mr_torch(tab, ecs, n_steps=150)
    obj = m.sum() + 0.1 * r.sum()
    obj.backward()
    param = list(net.net[-1].parameters())[0]  # final linear layer weight
    ag = param.grad.detach().clone().reshape(-1)[0].item()

    eps_fd = 1e-6
    with torch.no_grad():
        orig = param.view(-1)[0].item()
        param.view(-1)[0] = orig + eps_fd
        mp, rp = tov_mr_torch(net.table(), ecs, n_steps=150)
        lp = (mp.sum() + 0.1 * rp.sum()).item()
        param.view(-1)[0] = orig - eps_fd
        mm, rm = tov_mr_torch(net.table(), ecs, n_steps=150)
        lm = (mm.sum() + 0.1 * rm.sum()).item()
        param.view(-1)[0] = orig
    fd = (lp - lm) / (2 * eps_fd)
    assert math.isfinite(ag) and abs(ag) > 1e-6
    assert abs(ag - fd) / abs(fd) < 1e-3


def test_tov_solve_torch_returns_consistent_profiles():
    net = EoSNet(make_crust(), mode="causal", width=16, depth=2)
    ecs = torch.tensor([4.0, 9.0])
    prof = tov_solve_torch(net.table(), ecs, n_steps=120, n_prof=8)
    assert prof["M"].shape == (2,) and prof["R"].shape == (2,)
    assert prof["r"].ndim == 2 and prof["r"].shape[1] == 2
    assert torch.all(prof["r"] > 0) and torch.all(prof["r"] < prof["R"][None, :])
    assert torch.all(prof["m"] > 0) and torch.all(prof["m"] < prof["M"][None, :])
