import math

import numpy as np

from ns_pinn import units as U


def test_length_unit_is_gm_sun_over_c2():
    assert abs(U.R0_KM - 1.4766) < 1e-3


def test_k_geo_value_and_four_pi_k():
    assert 2.8e-4 < U.K_GEO < 3.0e-4
    assert math.isclose(U.FOUR_PI_K, 4 * math.pi * U.K_GEO)


def test_saturation_density_scale():
    # rho_sat = 2.7e14 g/cm^3  ->  ~151 MeV/fm^3 as an energy density
    assert 145.0 < U.EPS_SAT_MEVFM3 < 158.0


def test_roundtrips():
    x = np.array([0.1, 1.0, 12.5])
    assert np.allclose(U.eps_to_mevfm3(U.mevfm3_to_eps(x)), x)
    assert np.allclose(U.eps_to_gcc(U.gcc_to_eps(x)), x)
    assert np.allclose(U.eps_to_cgs(U.cgs_to_eps(x)), x)
    assert np.allclose(U.km_to_length(U.length_to_km(x)), x)


def test_mev_fm3_cgs():
    assert math.isclose(U.MEV_FM3_CGS, 1.602176634e33, rel_tol=1e-9)


def test_compactness():
    # 1.4 Msun at 12 km -> GM/Rc^2 ~ 0.172
    assert math.isclose(U.compactness(1.4, 12.0), 1.4 * U.R0_KM / 12.0)
    assert 0.16 < U.compactness(1.4, 12.0) < 0.18
