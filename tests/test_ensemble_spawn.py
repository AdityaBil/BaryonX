"""Tests for T5: deep-ensemble training through a *spawned* process pool."""
import numpy as np
import pytest
import torch

from ns_pinn.training.ensemble import _train_member, train_ensemble


@pytest.fixture(autouse=True)
def _f64():
    old = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    yield
    torch.set_default_dtype(old)


def tiny_cfg(tmp_path):
    return {
        "seed": 0, "dtype": "float64", "threads": 1,
        "truth": {"kind": "polytrope", "gamma": 2.75},
        "data": {"kind": "synthetic", "path": str(tmp_path / "data.npz"), "n_stars": 6,
                 "mass_range": [1.0, 1.9], "sigma_m": [0.05, 0.1], "sigma_r_km": [0.3, 0.6],
                 "corr": [-0.2, 0.3], "seed": 1},
        "model": {"eos": {"mode": "causal", "width": 16, "depth": 2, "n_table": 64, "n_quad": 8},
                  "structure": {"width": 24, "depth": 3}},
        "sampling": {"method": "sobol", "n_collocation": 128, "eps_c_max": 22.0, "resample_every": 5,
                     "rar": {"enabled": False}},
        "loss": {"n_curve": 30, "balance": {"enabled": False}, "weights": {"tov": 10.0}},
        "train": {"warmup_steps": 5, "warmup_lbfgs": 0, "adam_steps": 5, "lbfgs_iters": 0,
                  "log_every": 100, "ckpt_every": 1000, "lr": 3e-3},
        "ensemble": {"K": 2, "n_jobs": 2},
    }


def test_spawned_workers_train_in_float64(tmp_path):
    """``n_jobs=2`` must run through a spawn pool and keep the float64 dtype in the child."""
    cfg = tiny_cfg(tmp_path)
    # The parent must not be able to fake it: force float32 here, the worker has to restore float64.
    torch.set_default_dtype(torch.float32)
    paths = train_ensemble(cfg, tmp_path / "ens", n_jobs=2, log=lambda *_: None)
    assert len(paths) == 2 and all(p.exists() for p in paths)
    for p in paths:
        state = torch.load(p, map_location="cpu", weights_only=False)["state"]
        assert state["eos.x_a"].dtype == torch.float64
        assert state["structure.profile.0.weight"].dtype == torch.float64
    torch.set_default_dtype(torch.float64)  # restore for the rest of the session


def test_train_member_worker_sets_precision(tmp_path):
    """The worker entry point itself applies ``set_precision`` even from a float32 parent."""
    cfg = tiny_cfg(tmp_path)
    torch.set_default_dtype(torch.float32)
    seed, final = _train_member((cfg, 0, tmp_path / "member0"))
    assert seed == 0 and np.isfinite(final.get("total", float("nan")))
    blob = torch.load(tmp_path / "member0" / "final.pt", map_location="cpu", weights_only=False)
    assert blob["state"]["eos.x_a"].dtype == torch.float64
    torch.set_default_dtype(torch.float64)
