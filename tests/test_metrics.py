"""Tests for forward-validated metrics and label-free consistency gap (T1)."""
import math

import numpy as np
import pytest
import torch

from ns_pinn.evaluation.metrics import consistency_gap, forward_validate, forward_validate_eos
from ns_pinn.models.pinn_system import PINNSystem
from ns_pinn.physics.eos_analytical import EPS_SURFACE, build_truth, make_crust


@pytest.fixture(autouse=True)
def _f64():
    old = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    yield
    torch.set_default_dtype(old)


class _TruthBackedSystem:
    """Minimal PINNSystem-compatible wrapper returning the exact truth table for testing forward_validate."""

    def __init__(self, truth, eps_max=25.0):
        self.truth = truth
        self.anchor = make_crust()
        self.s_range = (math.log(self.anchor.eps_a), math.log(22.0))

        class _EoS:
            x_max = torch.tensor(math.log(eps_max))

            def numpy_table(_, n=800):
                cx, cl = self.anchor.table(EPS_SURFACE, 600)
                x_core = np.linspace(self.anchor.ln_eps_a, math.log(eps_max), n + 1)
                p_core = truth.pressure(np.exp(x_core))
                return np.concatenate([cx, x_core]), np.concatenate([cl, np.log(p_core)])

        self.eos = _EoS()


def test_forward_validate_truth_roundtrip_below_1e3():
    truth = build_truth("polytrope", gamma=2.75)
    sy = _TruthBackedSystem(truth)
    eps_c_grid = np.exp(np.linspace(np.log(1.0), np.log(22.0), 40))
    m_grid = np.linspace(0.9, 2.02, 50)
    res = forward_validate(sy, truth, m_grid=m_grid, eps_c_grid=eps_c_grid, data_range=(2.5, 10.0), n_table=800)
    assert res["m_grid_coverage"] == 1.0
    assert res["r_of_m_rel_l2"] < 1e-3
    assert res["p_rel_l2_data_range"] < 1e-3
    assert res["cs2_rel_l2_data_range"] < 1e-3
    assert res["delta_m_max"] < 1e-3
    assert res["delta_r_1.4_km"] < 1e-3


def test_forward_validate_flags_incomplete_coverage():
    truth = build_truth("polytrope", gamma=2.75)
    soft = build_truth("polytrope", gamma=2.1)
    m_grid = np.linspace(0.9, 2.0, 50)
    eps_c_grid = np.exp(np.linspace(np.log(1.0), np.log(22.0), 40))
    res = forward_validate_eos(soft, truth, m_grid=m_grid, eps_c_grid=eps_c_grid, data_range=(2.5, 10.0))
    assert res["m_grid_coverage"] < 1.0
    assert res["m_max"]["inferred"] < res["m_max"]["true"]


def test_consistency_gap_runs_without_truth():
    cfg = {
        "model": {"eos": {"mode": "causal", "width": 16, "depth": 2}, "structure": {"width": 24, "depth": 3}},
        "sampling": {"eps_c_max": 22.0},
    }
    sy = PINNSystem.from_config(cfg, seed=0)
    gap = consistency_gap(sy, eps_c_range=(2.0, 12.0), n=4)
    assert gap["n_total"] == 4 and gap["n_valid"] >= 1
    for k in ("mean_rel_M", "max_rel_M", "mean_rel_R", "max_rel_R", "mean_rel_l2_P", "max_rel_l2_P", "score"):
        assert k in gap and np.isfinite(gap[k])
