"""Analytic and tabulated equations of state (numpy, dimensionless units).

All public methods take / return *dimensionless* energy density ``eps`` and pressure ``P``
(unit: 100 MeV/fm^3, see :mod:`ns_pinn.units`).

Provided models
---------------
* :class:`PolytropeEoS`            -- ``P = K eps^Gamma`` over the whole density range.
* :class:`PiecewisePolytropeEoS`   -- Read et al. (2009) piecewise polytropes (SLy, APR4, MPA1)
  built on the 4-piece SLy crust fit.
* :class:`AnchoredPolytrope`       -- SLy crust below an anchor density, ``P = K eps^Gamma`` core above.
* ``PiecewisePolytropeEoS.single_polytrope`` -- SLy crust + relativistic rest-mass polytrope core
  (the causal "hidden truth" used for the polytrope synthetic benchmark).
* :class:`TabulatedEoS`            -- monotone PCHIP interpolation of a ``(ln eps, ln P)`` table;
  used to hand the *inferred* EoS to the classical solver.
* :func:`make_crust` / :class:`CrustAnchor` -- the low-density anchor shared by truth and model.

Notes on Read et al. units: the published ``K_i`` give ``P/c^2 = K_i rho^Gamma_i`` with both sides in
g cm^-3 (rest-mass density ``rho`` in g cm^-3).  The total energy density follows from the first law
``eps/c^2 = (1 + a_i) rho + K_i rho^Gamma_i / (Gamma_i - 1)`` with the constants ``a_i`` fixed by
continuity.  Parameters were transcribed from the paper; :func:`ns_pinn.physics.tov_solver.validate_against_literature` (and the
test-suite) check that the resulting mass-radius relations reproduce the well known values
(SLy: ``M_max ~ 2.05``, ``R_1.4 ~ 11.7 km``; APR4: ``~2.2`` / ``11.1 km``; MPA1: ``~2.45`` / ``12.5 km``).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.interpolate import PchipInterpolator

from .. import units as U

# ----------------------------------------------------------------------------------------
# Read et al. 2009 parameters
# ----------------------------------------------------------------------------------------
# SLy 4-piece crust: lower edges (g/cm^3), K (cgs, P/c^2 = K rho^Gamma), Gamma
_CRUST_RHO = np.array([0.0, 2.44034e7, 3.78358e11, 2.62780e12])
_CRUST_K0 = 6.80110e-9
_CRUST_K3_PUBLISHED = 3.99874e-8
_CRUST_GAMMA = np.array([1.58425, 1.28733, 0.62223, 1.35692])

_RHO1 = 10.0**14.7
_RHO2 = 10.0**15.0

#: (log10 P1 [dyn/cm^2] at rho1, Gamma1, Gamma2, Gamma3)
READ_CORE_PARAMS: dict[str, tuple[float, float, float, float]] = {
    "SLy": (34.384, 3.005, 2.988, 2.851),
    "APR4": (34.269, 2.830, 3.445, 3.348),
    "MPA1": (34.495, 3.446, 3.572, 2.887),
}
#: literature (M_max / M_sun, R_1.4 / km) used only for validation, approximate
LITERATURE_MR: dict[str, tuple[float, float]] = {
    "SLy": (2.05, 11.75),
    "APR4": (2.20, 11.15),
    "MPA1": (2.46, 12.45),
}

#: surface of the star is where the energy density has dropped to rho = 1e5 g/cm^3
RHO_SURFACE_CGS = 1.0e5
EPS_SURFACE = U.gcc_to_eps(RHO_SURFACE_CGS)

#: default anchor between the analytic crust and the inferred core (0.37 rho_sat < 0.5 rho_sat)
DEFAULT_RHO_ANCHOR_CGS = 1.0e14


class EoS:
    """Interface: dimensionless numpy-vectorised ``pressure(eps)``, ``energy_density(P)``, ``cs2(eps)``."""

    eps_surface: float = EPS_SURFACE

    def pressure(self, eps):  # pragma: no cover - interface
        raise NotImplementedError

    def energy_density(self, p):  # pragma: no cover - interface
        raise NotImplementedError

    def cs2(self, eps):  # pragma: no cover - interface
        raise NotImplementedError

    def p_surface(self) -> float:
        """Pressure at which the integration is terminated."""
        return float(self.pressure(self.eps_surface))

    def table(self, eps_min: float, eps_max: float, n: int = 400):
        """Return ``(ln eps, ln P)`` on a log-uniform grid."""
        x = np.linspace(np.log(eps_min), np.log(eps_max), n)
        return x, np.log(self.pressure(np.exp(x)))


# ----------------------------------------------------------------------------------------
# Simple polytrope
# ----------------------------------------------------------------------------------------
class PolytropeEoS(EoS):
    """``P = K eps^Gamma`` (dimensionless). ``c_s^2 = Gamma K eps^(Gamma-1)``."""

    def __init__(self, K: float, gamma: float):
        self.K = float(K)
        self.gamma = float(gamma)

    def pressure(self, eps):
        return self.K * np.asarray(eps, dtype=float) ** self.gamma

    def energy_density(self, p):
        return (np.maximum(np.asarray(p, dtype=float), 1e-300) / self.K) ** (1.0 / self.gamma)

    def cs2(self, eps):
        return self.gamma * self.K * np.asarray(eps, dtype=float) ** (self.gamma - 1.0)


# ----------------------------------------------------------------------------------------
# Piecewise polytropes (Read et al. 2009)
# ----------------------------------------------------------------------------------------
class PiecewisePolytropeEoS(EoS):
    """Generic continuous piecewise polytrope in rest-mass density ``rho``.

    Parameters are in the Read et al. convention (g/cm^3, ``P/c^2 = K rho^Gamma``).
    ``K[0]`` is taken as given and ``K[i>0]`` follow from pressure continuity.
    """

    def __init__(self, rho_edges, k0: float, gamma):
        self.rho_edges = np.asarray(rho_edges, dtype=float)
        self.gamma = np.asarray(gamma, dtype=float)
        n = len(self.rho_edges)
        assert len(self.gamma) == n and abs(self.rho_edges[0]) < 1e-30
        K = np.zeros(n)
        K[0] = k0
        for i in range(1, n):
            r = self.rho_edges[i]
            K[i] = K[i - 1] * r ** (self.gamma[i - 1] - self.gamma[i])
        self.K = K
        a = np.zeros(n)
        for i in range(1, n):
            r = self.rho_edges[i]
            eps_prev = (1 + a[i - 1]) * r + K[i - 1] * r ** self.gamma[i - 1] / (self.gamma[i - 1] - 1)
            a[i] = eps_prev / r - 1 - K[i] * r ** (self.gamma[i] - 1) / (self.gamma[i] - 1)
        self.a = a
        # pressure (g/cm^3 units) at each lower edge; piece 0 starts at P=0
        self.p_edges = K * self.rho_edges**self.gamma
        self.p_edges[0] = 0.0
        self._build_table()

    # ---- constructors ----------------------------------------------------------------
    @classmethod
    def from_name(cls, name: str) -> "PiecewisePolytropeEoS":
        """``'SLy' | 'APR4' | 'MPA1'`` with the SLy crust."""
        if name not in READ_CORE_PARAMS:
            raise KeyError(f"unknown EoS {name!r}; choose from {sorted(READ_CORE_PARAMS)}")
        return cls.from_core(*READ_CORE_PARAMS[name])

    @classmethod
    def from_core(cls, log_p1: float, g1: float, g2: float, g3: float) -> "PiecewisePolytropeEoS":
        """Read et al. 4-parameter core on top of the SLy crust."""
        p1 = 10.0**log_p1 / U.C_CGS**2  # g/cm^3 units
        k1 = p1 / _RHO1**g1
        # crust-core junction: intersection of crust piece 3 with core piece 1
        crust = cls.crust_only()
        k3c = crust.K[3]
        rho_x = (k3c / k1) ** (1.0 / (g1 - _CRUST_GAMMA[3]))
        edges = np.concatenate([_CRUST_RHO, [rho_x, _RHO1, _RHO2]])
        gam = np.concatenate([_CRUST_GAMMA, [g1, g2, g3]])
        return cls(edges, _CRUST_K0, gam)

    @classmethod
    def single_polytrope(cls, gamma: float, rho_anchor: float = 1.0e14) -> "PiecewisePolytropeEoS":
        """SLy crust below ``rho_anchor`` and one relativistic polytrope ``P = K rho^Gamma`` above it.

        Here ``eps = (1 + a) rho + P/(Gamma - 1)`` (rest-mass-density polytrope) which, unlike
        ``P = K eps^Gamma``, stays causal for realistic neutron-star masses.
        """
        edges = np.concatenate([_CRUST_RHO, [rho_anchor]])
        gam = np.concatenate([_CRUST_GAMMA, [gamma]])
        return cls(edges, _CRUST_K0, gam)

    @classmethod
    def crust_only(cls) -> "PiecewisePolytropeEoS":
        """The 4-piece SLy crust; last piece (Gamma=1.35692) extends to arbitrarily high density."""
        return cls(_CRUST_RHO, _CRUST_K0, _CRUST_GAMMA)

    # ---- rho-space helpers (g/cm^3 units) ---------------------------------------------
    def _piece_rho(self, rho):
        return np.clip(np.searchsorted(self.rho_edges, rho, side="right") - 1, 0, len(self.rho_edges) - 1)

    def p_of_rho(self, rho):
        rho = np.asarray(rho, dtype=float)
        i = self._piece_rho(rho)
        return self.K[i] * rho ** self.gamma[i]

    def eps_of_rho(self, rho):
        rho = np.asarray(rho, dtype=float)
        i = self._piece_rho(rho)
        return (1 + self.a[i]) * rho + self.K[i] * rho ** self.gamma[i] / (self.gamma[i] - 1)

    def rho_junction(self) -> float:
        """Crust-core junction density (g/cm^3) for full EoS (index 4 edge)."""
        return float(self.rho_edges[4]) if len(self.rho_edges) > 4 else float("nan")

    # ---- table for P(eps) -------------------------------------------------------------
    def _build_table(self):
        rho = np.logspace(2.0, 16.3, 6000)
        eps = self.eps_of_rho(rho)
        p = self.p_of_rho(rho)
        self._lne = np.log(eps * U.GCC_TO_EPS)
        self._lnp = np.log(p * U.GCC_TO_EPS)
        gam = self.gamma[self._piece_rho(rho)]
        self._cs2 = gam * p / (eps + p)

    # ---- public API (dimensionless) -----------------------------------------------------
    def pressure(self, eps):
        eps = np.asarray(eps, dtype=float)
        lne = np.log(np.maximum(eps, 1e-300))
        out = np.exp(np.interp(lne, self._lne, self._lnp))
        # below the table: extend with lowest-density power law (P ~ eps^Gamma0)
        lo = lne < self._lne[0]
        if np.any(lo):
            out = np.where(lo, np.exp(self._lnp[0] + self.gamma[0] * (lne - self._lne[0])), out)
        return out

    def energy_density(self, p):
        """Exact (piecewise-analytic) inverse: eps(P)."""
        p = np.asarray(p, dtype=float)
        pg = np.maximum(p, 1e-300) / U.GCC_TO_EPS  # to g/cm^3 units
        i = np.clip(np.searchsorted(self.p_edges, pg, side="right") - 1, 0, len(self.p_edges) - 1)
        rho = (pg / self.K[i]) ** (1.0 / self.gamma[i])
        eps = (1 + self.a[i]) * rho + pg / (self.gamma[i] - 1)
        return eps * U.GCC_TO_EPS

    def cs2(self, eps):
        p = self.pressure(eps)
        eps = np.asarray(eps, dtype=float)
        pg = p / U.GCC_TO_EPS
        i = np.clip(np.searchsorted(self.p_edges, pg, side="right") - 1, 0, len(self.p_edges) - 1)
        return self.gamma[i] * p / (eps + p)


# ----------------------------------------------------------------------------------------
# Crust anchor and anchored core models
# ----------------------------------------------------------------------------------------
@dataclass(frozen=True)
class CrustAnchor:
    """Low-density crust and the matching point to the unknown core."""

    crust: PiecewisePolytropeEoS
    rho_anchor: float  # g/cm^3
    eps_a: float  # dimensionless
    p_a: float  # dimensionless
    cs2_a: float  # speed of sound squared of the crust at the anchor

    def pressure(self, eps):
        return self.crust.pressure(eps)

    def energy_density(self, p):
        return self.crust.energy_density(p)

    @property
    def ln_eps_a(self) -> float:
        return float(np.log(self.eps_a))

    @property
    def ln_p_a(self) -> float:
        return float(np.log(self.p_a))

    def table(self, eps_min: float, n: int = 400):
        """Crust ``(ln eps, ln P)`` table from ``eps_min`` up to (and excluding) the anchor."""
        x = np.linspace(np.log(eps_min), self.ln_eps_a, n + 1)[:-1]
        return x, np.log(self.crust.pressure(np.exp(x)))


def make_crust(rho_anchor: float = DEFAULT_RHO_ANCHOR_CGS) -> CrustAnchor:
    """SLy crust anchor at ``rho_anchor`` (g/cm^3, must be below the crust-core junction)."""
    crust = PiecewisePolytropeEoS.crust_only()
    eps_a = float(U.gcc_to_eps(crust.eps_of_rho(rho_anchor)))
    p_a = float(U.gcc_to_eps(crust.p_of_rho(rho_anchor)))
    cs2_a = float(crust.gamma[crust._piece_rho(np.array(rho_anchor))] * p_a / (eps_a + p_a))
    return CrustAnchor(crust=crust, rho_anchor=rho_anchor, eps_a=eps_a, p_a=p_a, cs2_a=cs2_a)


class AnchoredPolytrope(EoS):
    """SLy crust for ``eps < eps_a``; ``P = P_a (eps/eps_a)^Gamma`` above (continuous in P)."""

    def __init__(self, gamma: float, anchor: CrustAnchor | None = None):
        self.anchor = anchor if anchor is not None else make_crust()
        self.gamma = float(gamma)

    @property
    def K(self) -> float:
        """Equivalent ``P = K eps^Gamma`` coefficient of the core."""
        return self.anchor.p_a / self.anchor.eps_a**self.gamma

    def pressure(self, eps):
        eps = np.asarray(eps, dtype=float)
        a = self.anchor
        core = a.p_a * (np.maximum(eps, 1e-300) / a.eps_a) ** self.gamma
        return np.where(eps < a.eps_a, a.crust.pressure(eps), core)

    def energy_density(self, p):
        p = np.asarray(p, dtype=float)
        a = self.anchor
        core = a.eps_a * (np.maximum(p, 1e-300) / a.p_a) ** (1.0 / self.gamma)
        return np.where(p < a.p_a, a.crust.energy_density(p), core)

    def cs2(self, eps):
        eps = np.asarray(eps, dtype=float)
        a = self.anchor
        p = self.pressure(eps)
        return np.where(eps < a.eps_a, a.crust.cs2(eps), self.gamma * p / np.maximum(eps, 1e-300))


# ----------------------------------------------------------------------------------------
# Tabulated EoS
# ----------------------------------------------------------------------------------------
class TabulatedEoS(EoS):
    """Monotone PCHIP model of ``ln P(ln eps)`` from a table, with exact-inverse ``eps(P)``.

    Used to pass the *inferred* (neural) EoS to the classical solver. Below the lowest table entry the
    lowest-density power law is extrapolated.
    """

    def __init__(self, ln_eps, ln_p, low_density_gamma: float = 1.58425):
        x = np.asarray(ln_eps, dtype=float)
        y = np.asarray(ln_p, dtype=float)
        order = np.argsort(x)
        x, y = x[order], y[order]
        # enforce strictly increasing ln P (a monotone EoS) for the inverse
        y = np.maximum.accumulate(y)
        y = y + np.arange(len(y)) * 1e-14
        self._x, self._y = x, y
        self._fwd = PchipInterpolator(x, y, extrapolate=True)
        self._inv = PchipInterpolator(y, x, extrapolate=True)
        self._dfwd = self._fwd.derivative()
        self.low_gamma = float(low_density_gamma)

    def pressure(self, eps):
        lne = np.log(np.maximum(np.asarray(eps, dtype=float), 1e-300))
        val = self._fwd(np.clip(lne, self._x[0], self._x[-1]))
        val = np.where(lne < self._x[0], self._y[0] + self.low_gamma * (lne - self._x[0]), val)
        # linear extrapolation above the table
        slope_hi = float(self._dfwd(self._x[-1]))
        val = np.where(lne > self._x[-1], self._y[-1] + slope_hi * (lne - self._x[-1]), val)
        return np.exp(val)

    def energy_density(self, p):
        lnp = np.log(np.maximum(np.asarray(p, dtype=float), 1e-300))
        val = self._inv(np.clip(lnp, self._y[0], self._y[-1]))
        val = np.where(lnp < self._y[0], self._x[0] + (lnp - self._y[0]) / self.low_gamma, val)
        slope_hi = 1.0 / float(self._dfwd(self._x[-1]))
        val = np.where(lnp > self._y[-1], self._x[-1] + slope_hi * (lnp - self._y[-1]), val)
        return np.exp(val)

    def cs2(self, eps):
        lne = np.log(np.maximum(np.asarray(eps, dtype=float), 1e-300))
        lne = np.clip(lne, self._x[0], self._x[-1])
        # dP/deps = (P/eps) dlnP/dlneps
        return np.exp(self._fwd(lne) - lne) * self._dfwd(lne)

    @property
    def eps_range(self) -> tuple[float, float]:
        return float(np.exp(self._x[0])), float(np.exp(self._x[-1]))


def build_truth(kind: str, **kwargs) -> EoS:
    """Factory for hidden ground-truth EoS used in synthetic benchmarks.

    ``kind='polytrope'``  -> SLy crust + relativistic rest-mass polytrope core (causal, ``gamma=...``)
    ``kind='eps_polytrope'`` -> SLy crust + ``P = K eps^Gamma`` core (:class:`AnchoredPolytrope`)
    ``kind='piecewise'``  -> ``PiecewisePolytropeEoS.from_name(name=...)``
    ``kind='pure_polytrope'`` -> ``PolytropeEoS(K, gamma)``
    """
    if kind == "polytrope":
        return PiecewisePolytropeEoS.single_polytrope(kwargs.get("gamma", 2.8), kwargs.get("rho_anchor", DEFAULT_RHO_ANCHOR_CGS))
    if kind == "eps_polytrope":
        return AnchoredPolytrope(kwargs.get("gamma", 2.2), make_crust(kwargs.get("rho_anchor", DEFAULT_RHO_ANCHOR_CGS)))
    if kind == "piecewise":
        return PiecewisePolytropeEoS.from_name(kwargs.get("name", "SLy"))
    if kind == "pure_polytrope":
        return PolytropeEoS(kwargs["K"], kwargs["gamma"])
    raise KeyError(f"unknown truth kind {kind!r}")
