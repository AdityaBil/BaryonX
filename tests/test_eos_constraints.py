"""EoSNet: hard causal parameterisation vs soft-penalty baseline (autograd checks)."""
import math

import numpy as np
import pytest
import torch

from ns_pinn.models.eos_net import EoSNet, interp_linear
from ns_pinn.physics.eos_analytical import make_crust


@pytest.fixture(autouse=True)
def _f64():
    old = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    yield
    torch.set_default_dtype(old)


def _randomise(net: EoSNet, scale: float = 3.0):
    """Wild, untrained weights: causality of the causal mode must not depend on the weights."""
    g = torch.Generator().manual_seed(1)
    with torch.no_grad():
        for p in net.net.parameters():
            p.copy_(torch.randn(p.shape, generator=g) * scale)


def _grid(net, n=400):
    return torch.exp(torch.linspace(float(net.x_a), float(net.x_max), n))


def test_causal_mode_is_causal_by_construction_for_random_weights():
    net = EoSNet(make_crust(), mode="causal")
    _randomise(net)
    eps = _grid(net)
    cs2 = net.cs2_autograd(eps)  # exercises the torch.autograd path
    tol = 1e-9  # autograd of the quadrature equals the sigmoid head up to float rounding
    assert torch.all(cs2 >= -tol) and torch.all(cs2 <= 1.0 + tol)
    head = net.cs2_of_x(torch.log(eps))
    assert torch.all(head > 0.0) and torch.all(head <= 1.0)
    p = net.pressure(eps)
    assert torch.all(p[1:] > p[:-1])


def test_causal_autograd_cs2_matches_sigmoid_head():
    net = EoSNet(make_crust(), mode="causal", n_quad=16)
    eps = _grid(net, 50)
    ag = net.cs2_autograd(eps)
    head = net.cs2_of_x(torch.log(eps))
    assert torch.allclose(ag, head, rtol=1e-5, atol=1e-8)


def test_anchor_is_exact():
    anchor = make_crust()
    for mode in ("causal", "direct"):
        net = EoSNet(anchor, mode=mode)
        p = net.pressure(torch.tensor([anchor.eps_a]))
        assert math.isclose(float(p.detach()), anchor.p_a, rel_tol=1e-12)


def test_direct_mode_can_violate_and_penalty_sees_it():
    net = EoSNet(make_crust(), mode="direct")  # default init: gamma_init = 2.5 -> c_s^2 = 2.5 P/eps > 1 at high eps
    x = torch.linspace(float(net.x_a), float(net.x_max), 200)
    cs2 = net.cs2_autograd(torch.exp(x))
    assert cs2.max() > 1.0 or cs2.min() < 0.0
    assert float(net.causality_penalty(x)) > 0.0


def test_direct_mode_penalty_has_gradient():
    net = EoSNet(make_crust(), mode="direct")
    net.train()
    pen = net.causality_penalty(torch.linspace(float(net.x_a), float(net.x_max), 200))
    assert torch.isfinite(pen)
    pen.backward()
    grads = [p.grad for p in net.net.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads) and any(g.abs().sum() > 0 for g in grads)


def test_direct_mode_works_under_no_grad():
    net = EoSNet(make_crust(), mode="direct")
    with torch.no_grad():
        tab = net.table()
        cs2 = net.cs2_autograd(torch.exp(torch.linspace(float(net.x_a), float(net.x_max), 20)))
    assert torch.isfinite(tab.ln_p).all() and torch.isfinite(cs2).all()


def test_causal_mode_penalty_is_zero():
    net = EoSNet(make_crust(), mode="causal")
    assert float(net.causality_penalty(torch.linspace(float(net.x_a), float(net.x_max), 50))) == 0.0


def test_quadrature_is_accurate():
    net = EoSNet(make_crust(), mode="causal", n_quad=24)
    x = torch.linspace(float(net.x_a), float(net.x_max), 7)[1:]
    p_gl = torch.exp(net.ln_pressure(x))
    # brute-force reference integral of cs2 * eps
    t = torch.linspace(float(net.x_a), float(net.x_max), 200_001)
    f = torch.sigmoid(net._net(t)) * torch.exp(t)
    cum = torch.cumsum((f[1:] + f[:-1]) / 2 * (t[1] - t[0]), 0)
    ref = net.p_a + torch.stack([cum[int((xi - t[0]) / (t[1] - t[0])) - 1] for xi in x])
    assert torch.allclose(p_gl, ref, rtol=1e-4)


def test_table_matches_pointwise_pressure_and_is_monotone():
    net = EoSNet(make_crust(), mode="causal", n_table=128, table_quad=6)
    x, ln_p, cs2 = net.core_table()
    ref = net.ln_pressure(x)
    assert torch.allclose(ln_p, ref, atol=1e-5)
    assert torch.all(ln_p[1:] > ln_p[:-1])
    assert torch.all((cs2 >= 0) & (cs2 <= 1))


def test_table_is_differentiable():
    net = EoSNet(make_crust(), mode="causal")
    tab = net.table()
    out = tab.x_of_ln_p(torch.tensor([-3.0, -1.0, 0.5], requires_grad=False))
    out.sum().backward()
    assert any(p.grad is not None for p in net.parameters())


def test_interp_linear_matches_numpy():
    xp = torch.linspace(0, 1, 11)
    fp = torch.sin(3 * xp)
    xq = torch.tensor([0.05, 0.33, 0.99])
    assert np.allclose(interp_linear(xq, xp, fp).numpy(), np.interp(xq.numpy(), xp.numpy(), fp.numpy()), atol=1e-12)
