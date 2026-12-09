"""Tests for the T3 levers: causal binning, residual learning, smoothness prior, SIREN activation."""
import math

import numpy as np
import pytest
import torch

from ns_pinn.data.generator import SyntheticMRLikelihood, generate_dataset
from ns_pinn.models.eos_net import EoSNet, make_mlp
from ns_pinn.models.pinn_system import PINNSystem
from ns_pinn.models.structure_net import TOVStructureNet
from ns_pinn.physics.eos_analytical import PiecewisePolytropeEoS, build_truth, make_crust
from ns_pinn.physics.tov_solver import solve_tov
from ns_pinn.training.losses import CompositeLoss


@pytest.fixture(autouse=True)
def _f64():
    old = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    yield
    torch.set_default_dtype(old)


def _cfg(tmp_path):
    return {
        "seed": 0, "dtype": "float64", "threads": 1,
        "truth": {"kind": "polytrope", "gamma": 2.75},
        "data": {"kind": "synthetic", "path": str(tmp_path / "d.npz"), "n_stars": 6,
                 "mass_range": [1.0, 1.9], "sigma_m": [0.05, 0.1], "sigma_r_km": [0.3, 0.6],
                 "corr": [-0.2, 0.3], "seed": 1},
        "model": {"eos": {"mode": "causal", "width": 16, "depth": 2, "n_table": 64, "n_quad": 8},
                  "structure": {"width": 24, "depth": 3}},
        "sampling": {"method": "sobol", "n_collocation": 96, "eps_c_max": 22.0, "r_min": 1.0e-3,
                     "r_max": 0.9999, "rar": {"enabled": False}},
        "loss": {"n_curve": 40, "balance": {"enabled": False}, "weights": {"tov": 10.0}},
        "train": {"warmup_steps": 0, "warmup_lbfgs": 0, "adam_steps": 0, "lbfgs_iters": 0},
    }


# ---------------------------------------------------------------- causal binning (Wang et al. 2022)
def test_causal_binning_downweights_late_bins(tmp_path):
    cfg = _cfg(tmp_path)
    ds = generate_dataset(build_truth("polytrope", gamma=2.75), n_stars=6, seed=1, n_curve=40)
    sysm = PINNSystem.from_config(cfg, seed=0)
    loss = CompositeLoss(SyntheticMRLikelihood(ds), sysm, cfg)
    r = torch.linspace(loss.r_min, loss.r_max, 64)
    # inner half is already fit (residual 0), the outer half is not: causal training must suppress it
    res_m = torch.cat([torch.zeros(32), torch.ones(32)])
    res = {"res_m": res_m, "res_p": torch.zeros_like(res_m)}

    loss.causal_eps = 0.0
    plain = float(loss._tov_loss(res, r))
    loss.causal_eps = 5.0
    loss.causal_bins = 8
    causal = float(loss._tov_loss(res, r))
    assert abs(plain - 0.5) < 1e-8
    assert causal < 0.5 * plain  # not-yet-fitted outer bins are exponentially suppressed
    assert math.isfinite(causal) and causal > 0.0
    # all-zero residuals stay zero regardless of the weighting
    zeros = {"res_m": torch.zeros(64), "res_p": torch.zeros(64)}
    assert float(loss._tov_loss(zeros, r)) == 0.0


def test_causal_config_reaches_the_loss(tmp_path):
    cfg = _cfg(tmp_path)
    cfg["loss"].update({"causal_eps": 5.0, "causal_bins": 16, "smooth_cs2_weight": 0.05})
    ds = generate_dataset(build_truth("polytrope", gamma=2.75), n_stars=6, seed=1, n_curve=40)
    loss = CompositeLoss(SyntheticMRLikelihood(ds), PINNSystem.from_config(cfg, seed=0), cfg)
    assert loss.causal_eps == 5.0 and loss.causal_bins == 16 and loss.smooth_cs2_weight == 0.05


# ---------------------------------------------------------------- residual learning
def test_residual_learning_preserves_hard_bcs():
    net = TOVStructureNet(math.log(1.0), math.log(22.0), width=16, depth=2,
                          residual_learning=True, ln_p_surf=-32.0)
    s = torch.linspace(math.log(2.0), math.log(15.0), 12)
    out0 = net(torch.zeros_like(s), s)
    assert torch.allclose(out0["m"], torch.zeros_like(s))  # m(0) = 0 exactly
    one = torch.ones_like(s)
    out1 = net(one, s, torch.log(torch.exp(s)))
    assert torch.allclose(out1["ln_p"], torch.full_like(s, -32.0))  # P(R_star) = P_surf exactly
    assert torch.all(out1["R"] > 4.0) and torch.all(out1["R"] < 16.0)


def test_residual_learning_starts_close_to_the_reference_solution():
    net = TOVStructureNet(math.log(1.0), math.log(22.0), width=16, depth=2,
                          residual_learning=True, ref_gamma=2.5, ln_p_surf=-32.0)
    ref = PiecewisePolytropeEoS.single_polytrope(2.5)
    s = torch.tensor([math.log(3.0), math.log(6.0), math.log(10.0)])
    m, _ = net.mass_radius(s)
    m_ref = np.array([solve_tov(ref, float(math.exp(v)), method="RK45", rtol=1e-8).mass for v in s])
    rel = np.abs(m.detach().numpy() - m_ref) / m_ref
    assert np.all(rel < 0.05), rel  # the B-spline reference is a good init, not a random one


# ---------------------------------------------------------------- smoothness prior
def test_smoothness_penalty_penalises_curvature():
    eos = EoSNet(make_crust(), mode="causal", width=24, depth=3)
    x = torch.linspace(float(eos.x_a), float(eos.x_max), 200)
    with torch.no_grad():
        eos.net[-1].bias.fill_(3.0)  # push c_s^2 towards a steep sigmoid -> curvature
    rough = float(eos.smoothness_penalty(x))
    assert rough > 0.0
    target = eos.smoothness_penalty(x)
    opt = torch.optim.Adam(eos.parameters(), lr=1e-2)
    for _ in range(60):
        opt.zero_grad()
        target.backward()
        opt.step()
        target = eos.smoothness_penalty(x)
    assert float(target) < rough


def test_smooth_weight_enters_the_phys_term(tmp_path):
    cfg = _cfg(tmp_path)
    ds = generate_dataset(build_truth("polytrope", gamma=2.75), n_stars=6, seed=1, n_curve=40)
    sysm = PINNSystem.from_config(cfg, seed=0)
    r = torch.linspace(1e-3, 0.99, 48)
    s = torch.linspace(*sysm.s_range, 48)
    plain = CompositeLoss(SyntheticMRLikelihood(ds), sysm, cfg)
    cfg2 = _cfg(tmp_path)
    cfg2["loss"]["smooth_cs2_weight"] = 0.5
    smooth = CompositeLoss(SyntheticMRLikelihood(ds), sysm, cfg2)
    p0 = float(plain.terms(sysm, r, s, need_curve=False)["phys"])
    p1 = float(smooth.terms(sysm, r, s, need_curve=False)["phys"])
    assert p0 == 0.0  # causal mode, no bound -> nothing to penalise
    assert p1 > 0.0 and math.isfinite(p1)


# ---------------------------------------------------------------- SIREN / sinusoidal activation
def test_siren_eos_net_keeps_hard_constraints():
    eos = EoSNet(make_crust(), mode="causal", width=24, depth=3, activation="siren")
    x = torch.linspace(float(eos.x_a), float(eos.x_max), 50)
    cs2 = eos.cs2_of_x(x)
    assert torch.all(cs2 > 0.0) and torch.all(cs2 < 1.0)  # sigmoid parameterisation preserved
    p = eos.pressure(torch.exp(x))
    assert torch.all(torch.isfinite(p)) and torch.all(p > 0)
    # first-layer weights follow the SIREN 1/fan_in init
    w = eos.net[0].weight
    assert float(w.abs().max()) <= 1.0 + 1e-12


def test_siren_mlp_is_trainable_and_structure_siren_works():
    mlp = make_mlp(2, 2, 16, 2, activation="siren")
    y = mlp(torch.zeros(8, 2))
    assert y.shape == (8, 2) and torch.isfinite(y).all()
    net = TOVStructureNet(math.log(1.0), math.log(22.0), width=16, depth=2, activation="siren",
                          ln_p_surf=-32.0)
    s = torch.linspace(math.log(2.0), math.log(12.0), 8)
    m, r = net.mass_radius(s)
    assert torch.all(torch.isfinite(m)) and torch.all(r > 0)
    assert float(net(torch.zeros_like(s), s)["m"].abs().max()) == 0.0
