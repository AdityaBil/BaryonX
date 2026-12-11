"""End-to-end smoke tests: data -> train (warm-up, AdamW, L-BFGS) -> ensemble -> evaluate-style inference.

These use tiny networks and a handful of steps (~1 min total): they verify the plumbing and that learning
makes progress, *not* the scientific accuracy (see README for the full benchmark).
"""
import copy
import json

import numpy as np
import pytest
import torch

from ns_pinn.data.generator import SyntheticDataset, SyntheticMRLikelihood, generate_dataset
from ns_pinn.data.nicer_loader import NICER_SUMMARY, PosteriorDensity, load_nicer_likelihood, make_mock_samples
from ns_pinn.models.pinn_system import PINNSystem
from ns_pinn.physics.eos_analytical import build_truth
from ns_pinn.training.ensemble import band, train_ensemble
from ns_pinn.training.trainer import run_training


@pytest.fixture(autouse=True)
def _f64():
    old = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    yield
    torch.set_default_dtype(old)


def tiny_cfg(tmp_path, kind="synthetic"):
    return {
        "seed": 0, "dtype": "float64", "threads": 1,
        "truth": {"kind": "polytrope", "gamma": 2.75},
        "data": {"kind": kind, "path": str(tmp_path / "data.npz"), "n_stars": 8, "mass_range": [1.0, 1.9],
                 "sigma_m": [0.05, 0.1], "sigma_r_km": [0.3, 0.6], "corr": [-0.2, 0.3], "seed": 1},
        "nicer": {"pulsars": ["J0030+0451"], "mock_path": str(tmp_path / "mock.npz"), "density": "gaussian"},
        "model": {"eos": {"mode": "causal", "width": 16, "depth": 2, "n_table": 64, "n_quad": 8},
                  "structure": {"width": 24, "depth": 3}},
        "sampling": {"method": "sobol", "n_collocation": 256, "eps_c_max": 22.0, "resample_every": 5,
                     "rar": {"enabled": True, "start": 10, "every": 10, "n_candidates": 512, "n_add": 32, "max_extra": 64}},
        "loss": {"n_curve": 40, "balance": {"enabled": True, "every": 10}, "weights": {"tov": 10.0}},
        "train": {"warmup_steps": 40, "warmup_lbfgs": 20, "adam_steps": 40, "lbfgs_iters": 20, "log_every": 10,
                  "ckpt_every": 1000, "lr": 3e-3},
        "ensemble": {"K": 2, "n_jobs": 1},
    }


def test_synthetic_generator_noise_and_roundtrip(tmp_path):
    truth = build_truth("polytrope", gamma=2.75)
    ds = generate_dataset(truth, n_stars=6, seed=3)
    assert ds.n == 6 and np.all(np.diff(ds.mass_true) >= 0)
    assert np.all(ds.radius_true_km > 9) and np.all(ds.radius_true_km < 15)
    assert np.any(ds.mass_obs != ds.mass_true)  # noise was added
    cov = ds.covariances()
    assert np.all(np.linalg.eigvalsh(cov) > 0)  # valid covariance ellipses
    ds.save(tmp_path / "d.npz")
    ds2 = SyntheticDataset.load(tmp_path / "d.npz")
    assert np.allclose(ds2.mass_obs, ds.mass_obs) and "mass" in ds2.curve


def test_likelihood_prefers_the_true_curve(tmp_path):
    truth = build_truth("polytrope", gamma=2.75)
    ds = generate_dataset(truth, n_stars=12, seed=4)
    lik = SyntheticMRLikelihood(ds)
    m, r = torch.as_tensor(ds.curve["mass"]), torch.as_tensor(ds.curve["radius_km"])
    ok = torch.isfinite(m)
    mask = torch.zeros_like(ok)
    mask[: int(torch.argmax(torch.nan_to_num(m)))] = True
    good = lik.nll(torch.nan_to_num(m), torch.nan_to_num(r), mask & ok)
    bad = lik.nll(torch.nan_to_num(m), torch.nan_to_num(r) + 2.5, mask & ok)  # radii shifted by 2.5 km
    assert good < bad


def test_nicer_mock_fallback_runs_without_download(tmp_path):
    lik, samples, used_mock = load_nicer_likelihood(mock_path=tmp_path / "mock.npz", kind="kde", max_samples=300)
    assert used_mock and (tmp_path / "mock.npz").exists()
    assert set(samples) == set(NICER_SUMMARY) and all(v.shape[1] == 2 for v in samples.values())
    # posterior means reproduce the published summaries
    assert abs(samples["J0740+6620"][:, 0].mean() - 2.07) < 0.05
    m = torch.linspace(1.0, 2.2, 60)
    r = 12.5 - 0.0 * m
    nll = lik.nll(m, r, torch.ones(60, dtype=torch.bool))
    assert torch.isfinite(nll)


@pytest.mark.parametrize("kind", ["kde", "gaussian", "gmm"])
def test_posterior_density_is_normalised_and_peaked(kind):
    smp = make_mock_samples("J0030+0451", n=1500, seed=0)
    d = PosteriorDensity(smp, kind=kind, max_samples=800)
    mm, rr = np.meshgrid(np.linspace(0.5, 2.4, 160), np.linspace(8, 17, 160))
    pts = torch.as_tensor(np.stack([mm.ravel(), rr.ravel()], 1))
    dens = torch.exp(d.log_prob(pts)).reshape(160, 160).numpy()
    integral = dens.sum() * (1.9 / 159) * (9 / 159)
    assert 0.9 < integral < 1.1
    assert d.log_prob(torch.tensor([[1.34, 12.7]])) > d.log_prob(torch.tensor([[2.2, 9.0]]))


def test_nicer_likelihood_gradient_flows_to_structure_net(tmp_path):
    cfg = tiny_cfg(tmp_path, "nicer")
    lik, _, _ = load_nicer_likelihood(["J0030+0451"], None, "gaussian", tmp_path / "mock.npz")
    sy = PINNSystem.from_config(cfg, seed=0)
    s = torch.linspace(*sy.s_range, 40)
    m, r = sy.structure.mass_radius(s)
    nll = lik.nll(m, r, torch.ones(40, dtype=torch.bool))
    nll.backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in sy.structure.parameters())


def test_training_runs_and_reduces_physics_residual(tmp_path):
    cfg = tiny_cfg(tmp_path)
    cfg2 = copy.deepcopy(cfg)
    cfg2["train"].update({"warmup_steps": 0, "warmup_lbfgs": 0, "adam_steps": 0, "lbfgs_iters": 0})
    sy0, h0 = run_training(cfg2, seed=0, out_dir=None, log=lambda *_: None)  # untrained reference
    system, hist = run_training(cfg, seed=0, out_dir=tmp_path / "run", log=lambda *_: None)
    assert (tmp_path / "run" / "final.pt").exists() and (tmp_path / "run" / "history.json").exists()
    # every unweighted component is logged separately, per phase
    for key in ("tov_m", "tov_p", "data", "bc", "crust", "phys", "w_tov"):
        assert key in hist and len(hist[key]) >= 3
    assert set(hist["phase"]) >= {"warmup", "adam", "lbfgs"}
    assert all(np.isfinite(hist["total"]))
    # physics residual drops a lot relative to the first logged value (warm-up works)
    tov = np.array(hist["tov"])
    assert tov.min() < 0.5 * tov[0]
    # hard BCs still exact after training and the EoS is still causal
    sy = PINNSystem.load(tmp_path / "run" / "final.pt")
    out = sy.eos.cs2_autograd(torch.exp(torch.linspace(float(sy.eos.x_a), float(sy.eos.x_max), 100)))
    assert out.min() >= -1e-9 and out.max() <= 1 + 1e-9
    mr = sy.mass_radius(np.array([3.0, 8.0]))
    assert np.all(np.isfinite(mr["mass"])) and np.all(mr["radius_km"] > 4)
    json.dumps(hist)  # serialisable


def test_direct_mode_trains(tmp_path):
    cfg = tiny_cfg(tmp_path)
    cfg["model"]["eos"]["mode"] = "direct"
    cfg["train"].update({"warmup_steps": 10, "warmup_lbfgs": 0, "adam_steps": 10, "lbfgs_iters": 0})
    system, hist = run_training(cfg, seed=0, out_dir=None, log=lambda *_: None)
    assert all(np.isfinite(hist["total"])) and "phys" in hist


def test_ensemble_and_bands(tmp_path):
    cfg = tiny_cfg(tmp_path)
    cfg["train"].update({"warmup_steps": 10, "warmup_lbfgs": 0, "adam_steps": 10, "lbfgs_iters": 0})
    run_training(cfg, seed=0, out_dir=None, log=lambda *_: None)  # materialises the dataset file
    paths = train_ensemble(cfg, tmp_path / "ens", n_jobs=1, log=lambda *_: None)
    assert len(paths) == 2 and all(p.exists() for p in paths)
    systems = [PINNSystem.load(p) for p in paths]
    eps = np.exp(np.linspace(np.log(systems[0].anchor.eps_a), np.log(15), 30))
    cs2 = np.stack([s.eos_on_grid(eps)["cs2"] for s in systems])
    b = band(cs2)
    assert np.all(b["lo95"] <= b["lo68"] + 1e-12) and np.all(b["lo68"] <= b["med"] + 1e-12)
    assert np.all(b["med"] <= b["hi68"] + 1e-12) and np.all(b["hi68"] <= b["hi95"] + 1e-12)
