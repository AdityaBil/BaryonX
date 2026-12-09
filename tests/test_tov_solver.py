"""Forward solver: analytic Schwarzschild interior, surface BC, convergence and literature M-R values."""
import numpy as np
import pytest

from ns_pinn import units as U
from ns_pinn.physics import eos_analytical as E
from ns_pinn.physics import tov_solver as T


class ConstantDensityStar(E.EoS):
    """Incompressible fluid: eps = const, P(central) fixed -> exact Schwarzschild interior solution."""

    def __init__(self, eps0, p_c):
        self.eps0, self.p_c = eps0, p_c

    def pressure(self, eps):
        return self.p_c

    def energy_density(self, p):
        return np.full_like(np.asarray(p, dtype=float), self.eps0)

    def cs2(self, eps):
        return 1.0


def _schwarzschild(eps0, p_c):
    u = (1 + p_c / eps0) / (1 + 3 * p_c / eps0)
    radius = np.sqrt((1 - u**2) * 3 / (8 * np.pi * U.K_GEO * eps0))
    mass = 4 * np.pi / 3 * U.K_GEO * eps0 * radius**3
    return radius, mass


@pytest.mark.parametrize("rtol,tol", [(1e-6, 1e-7), (1e-10, 1e-10)])
def test_incompressible_star_matches_exact_solution(rtol, tol):
    eps0, p_c = 4.0, 0.8
    radius, mass = _schwarzschild(eps0, p_c)
    sol = T.solve_tov(ConstantDensityStar(eps0, p_c), eps0, p_surface=1e-13, rtol=rtol)
    assert abs(sol.radius - radius) / radius < tol
    assert abs(sol.mass - mass) / mass < tol


def test_convergence_improves_with_tolerance():
    eps0, p_c = 4.0, 0.8
    radius, _ = _schwarzschild(eps0, p_c)
    err = [abs(T.solve_tov(ConstantDensityStar(eps0, p_c), eps0, p_surface=1e-13, rtol=r).radius - radius) / radius
           for r in (1e-5, 1e-8, 1e-11)]
    assert err[0] > err[1] > err[2]


def test_surface_boundary_condition():
    eos = E.build_truth("polytrope", gamma=2.75)
    sol = T.solve_tov(eos, 6.0)
    assert sol.p[-1] <= 1.5 * eos.p_surface()  # integration stops at P = P_surface
    assert sol.p[0] > 1e3 * sol.p[-1]
    assert np.all(np.diff(sol.p) <= 1e-12)  # pressure decreases outward
    assert np.all(np.diff(sol.m) >= 0)  # mass increases outward


def test_central_series_regularity():
    m0, p0 = T.central_series(5.0, 1.0, 1e-5)
    assert 0 < m0 < 1e-9 and 0.0 < p0 <= 1.0


def test_solver_methods_agree():
    eos = E.build_truth("polytrope", gamma=2.75)
    a = T.solve_tov(eos, 5.0, method="DOP853", rtol=1e-10)
    b = T.solve_tov(eos, 5.0, method="RK45", rtol=1e-10)
    assert abs(a.mass - b.mass) / a.mass < 1e-6 and abs(a.radius - b.radius) / a.radius < 1e-6


@pytest.mark.parametrize("name", ["SLy", "APR4", "MPA1"])
def test_piecewise_polytropes_reproduce_literature(name):
    res = T.validate_against_literature(name, n=36)
    assert abs(res["m_max"] - res["ref_m_max"]) < 0.06
    assert abs(res["r_1.4"] - res["ref_r_1.4"]) < 0.4


def test_piecewise_polytrope_is_continuous_and_causal():
    eos = E.PiecewisePolytropeEoS.from_name("SLy")
    eps = np.exp(np.linspace(np.log(1e-6), np.log(25), 500))
    p = eos.pressure(eps)
    assert np.all(np.diff(p) > 0)
    # the published SLy piecewise fit becomes (slightly) acausal above ~1500 MeV/fm^3, beyond all stable stars
    # with M <~ 2.0 Msun, so causality is asserted only within the range reached by stable configurations
    assert np.all(eos.cs2(eps[eps < 12]) < 1.0)
    # eps(P) is the inverse of P(eps)
    assert np.allclose(eos.energy_density(p[100:400]), eps[100:400], rtol=2e-3)


def test_mass_radius_curve_has_stable_maximum():
    eos = E.build_truth("polytrope", gamma=2.75)
    c = T.mass_radius_curve(eos, np.exp(np.linspace(np.log(1.0), np.log(40), 25)), rtol=1e-8)
    mm = T.m_max(c["mass"], c["radius_km"], c["eps_c"])
    assert 1.9 < mm["m_max"] < 2.3
    assert T.stable_branch(c["mass"]).sum() >= 5
    assert 11.0 < T.radius_at_mass(c["mass"], c["radius_km"], 1.4) < 14.0
