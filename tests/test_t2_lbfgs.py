"""Tests for T2: closure-consistent L-BFGS curve mask and joint L-BFGS progress with balancer on."""
import pytest
import torch

from ns_pinn.data.generator import SyntheticMRLikelihood, generate_dataset
from ns_pinn.models.pinn_system import PINNSystem
from ns_pinn.physics.eos_analytical import build_truth
from ns_pinn.training.losses import CompositeLoss
from ns_pinn.training.trainer import Trainer


@pytest.fixture(autouse=True)
def _f64():
    old = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    yield
    torch.set_default_dtype(old)


def test_lbfgs_joint_with_balancer_reduces_loss(tmp_path):
    truth = build_truth("polytrope", gamma=2.75)
    ds = generate_dataset(truth, n_stars=6, seed=1, n_curve=40)
    lik = SyntheticMRLikelihood(ds)
    cfg = {
        "seed": 0,
        "dtype": "float64",
        "threads": 1,
        "model": {"eos": {"mode": "causal", "width": 16, "depth": 2, "n_table": 64, "n_quad": 8},
                  "structure": {"width": 24, "depth": 3}},
        "sampling": {"method": "sobol", "n_collocation": 256, "eps_c_max": 22.0},
        "loss": {"n_curve": 40, "balance": {"enabled": True, "every": 10}, "weights": {"tov": 30.0}},
        "train": {"warmup_steps": 30, "warmup_lbfgs": 20, "adam_steps": 30, "lbfgs_iters": 60,
                  "lbfgs_tov_scale": 10.0, "val_every": 0, "log_every": 15},
    }
    sy = PINNSystem.from_config(cfg, seed=0)
    loss = CompositeLoss(lik, sy, cfg)
    tr = Trainer(sy, loss, cfg, seed=0, out_dir=None, log=lambda *_: None)
    hist = tr.fit()
    # Frozen mask must be cleaned up after L-BFGS
    assert loss._frozen_mask is None
    assert loss.tov_scale == 1.0
    lb_idx = [i for i, p in enumerate(hist["phase"]) if p == "lbfgs"]
    assert len(lb_idx) >= 2
    assert hist["tov"][lb_idx[-1]] < hist["tov"][lb_idx[0]]
