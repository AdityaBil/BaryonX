"""Dimensionless scaling and unit conversions.

Natural units ``G = c = 1`` are used throughout, scaled to neutron-star scales:

* length unit  ``R0 = G M_sun / c^2 = 1.4766 km``
* mass unit    ``M0 = M_sun``  (in geometric units a mass of ``m`` M_sun *is* a length of ``m`` R0)
* energy-density / pressure unit ``EPS_UNIT = 100 MeV/fm^3``

With these choices the TOV system becomes (``eps``, ``P`` dimensionless, ``k = K_GEO``)::

    dm/dr = 4 pi k r^2 eps
    dP/dr = -(eps + P) (m + 4 pi k r^3 P) / (r (r - 2 m))

where ``k = G/c^4 * EPS_UNIT * R0^2 ~ 2.89e-4`` is the only coupling constant. A star has
``r ~ 8``, ``m ~ 1.4``, ``eps_c ~ 2-10`` and ``P ~ 1e-15 ... 3`` so everything is O(1) apart
from the (analytically handled) crust pressure range.

All functions are plain multiplications and therefore work on floats, numpy arrays and torch
tensors alike.
"""
from __future__ import annotations

import math

# --------------------------------------------------------------------------------------
# Physical constants (CGS). CODATA 2018 / IAU 2015 nominal values.
# --------------------------------------------------------------------------------------
G_CGS = 6.67430e-8  # cm^3 g^-1 s^-2
C_CGS = 2.99792458e10  # cm s^-1
GM_SUN_CGS = 1.32712440018e26  # cm^3 s^-2
M_SUN_G = GM_SUN_CGS / G_CGS  # g
MEV_ERG = 1.602176634e-6  # erg per MeV
FM_CM = 1.0e-13  # cm per fm
MEV_FM3_CGS = MEV_ERG / FM_CM**3  # erg cm^-3 per (MeV fm^-3)  ~ 1.602e33
RHO_SAT_CGS = 2.7e14  # nuclear saturation (mass) density, g cm^-3

# --------------------------------------------------------------------------------------
# Dimensionless scaling
# --------------------------------------------------------------------------------------
R0_CM = GM_SUN_CGS / C_CGS**2  # length unit (cm)
R0_KM = R0_CM * 1.0e-5  # length unit (km) ~ 1.4766
EPS_UNIT_MEVFM3 = 100.0  # energy-density unit in MeV fm^-3
EPS_UNIT_CGS = EPS_UNIT_MEVFM3 * MEV_FM3_CGS  # erg cm^-3

#: Geometric coupling ``k = G eps_unit R0^2 / c^4`` (dimensionless).
K_GEO = G_CGS / C_CGS**4 * EPS_UNIT_CGS * R0_CM**2
#: ``4 pi k`` -- appears in both TOV equations.
FOUR_PI_K = 4.0 * math.pi * K_GEO

#: g cm^-3 (interpreted as energy density rho c^2) -> dimensionless energy density
GCC_TO_EPS = C_CGS**2 / EPS_UNIT_CGS
#: nuclear saturation energy density in dimensionless units (~1.51)
EPS_SAT = RHO_SAT_CGS * GCC_TO_EPS
#: nuclear saturation energy density in MeV fm^-3 (~151)
EPS_SAT_MEVFM3 = EPS_SAT * EPS_UNIT_MEVFM3


# --------------------------------------------------------------------------------------
# Conversions
# --------------------------------------------------------------------------------------
def gcc_to_eps(rho_gcc):
    """Mass density in g/cm^3 (as energy density ``rho c^2``) -> dimensionless."""
    return rho_gcc * GCC_TO_EPS


def eps_to_gcc(eps):
    """Dimensionless energy density -> g/cm^3 equivalent."""
    return eps / GCC_TO_EPS


def mevfm3_to_eps(x):
    """MeV/fm^3 -> dimensionless energy density / pressure."""
    return x / EPS_UNIT_MEVFM3


def eps_to_mevfm3(eps):
    """Dimensionless energy density / pressure -> MeV/fm^3."""
    return eps * EPS_UNIT_MEVFM3


def cgs_to_eps(x_erg_cm3):
    """erg/cm^3 (or dyn/cm^2) -> dimensionless."""
    return x_erg_cm3 / EPS_UNIT_CGS


def eps_to_cgs(eps):
    """Dimensionless -> erg/cm^3 (or dyn/cm^2)."""
    return eps * EPS_UNIT_CGS


def km_to_length(r_km):
    """km -> dimensionless length (units of R0)."""
    return r_km / R0_KM


def length_to_km(r):
    """Dimensionless length (units of R0) -> km."""
    return r * R0_KM


def eps_over_sat(eps):
    """Dimensionless energy density divided by nuclear saturation value."""
    return eps / EPS_SAT


def compactness(mass_msun, radius_km):
    """``G M / (R c^2)`` from mass in M_sun and radius in km."""
    return mass_msun * R0_KM / radius_km
