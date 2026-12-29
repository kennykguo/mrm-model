"""Checks the material models of mrm.materials against the research tables of the materials notes.

Read this first
---------------
"The materials notes" are docs/research/02_MATERIALS.md and its verification log. "§2.2" and "log #2" in the
docstrings below are sections and log entries of that file. The expected numbers are typed in here from the notes
(and the printed sources they quote), NOT read from mrm/data/materials.json, so an edit of the JSON cannot make
these tests pass by itself. A second group checks that every reference value stored in materials.json is reproduced
by the code (the JSON copy and the code agree). Units: SI unless a name or comment says otherwise (wavelengths in m,
temperatures in K).
"""
import hashlib
import pathlib
import warnings

import numpy as np
import pytest

from mrm import materials
from mrm.material_properties import comparisons
from mrm.material_properties.carriers import physics_carrier_response_for_fit, physics_carrier_slopes_for_fit

REPO = pathlib.Path(__file__).resolve().parents[2]
NM = 1e-9                                            # m per nm
L1310 = 1310 * NM                                    # m, the 1310 nm design wavelength
TEMPS = (273.15, 300.0, 325.0, 350.0, 375.0, 400.0)  # K, the temperatures of the materials-notes tables


def _close(a, b, atol=0.0, rtol=0.0):
    """np.allclose with no default tolerance."""
    return np.allclose(a, b, atol=atol, rtol=rtol)


# --------------------------------------------------------------------------------- silicon index: printed source tables

def test_li1980_reproduces_li_table1_and_table2():
    """Li 1980 Table 1 (printed) at 1.20 um, 250/293/350/400 K, 1.30 um 293 K and 1.31 um 400 K (log #2)."""
    printed = [(1200, 250.0, 3.5084), (1200, 293.0, 3.5167), (1200, 350.0, 3.5284), (1200, 400.0, 3.5393),
               (1300, 293.0, 3.5016), (1310, 400.0, 3.5222)]
    for lam, t, n in printed:
        assert abs(materials.physics_li_silicon_index(lam * NM, t) - n) <= 1.5e-4, (lam, t)
    # Table 2: dn/dT at 1.30 um, 400 K printed 2.183e-4; formula 2.185e-4 (log #2: <= 0.003e-4)
    assert abs(materials.physics_silicon_thermo_optic_slope(1300 * NM, 400.0) - 2.183e-4) <= 0.005e-4


def test_frey2006_reproduces_table2_and_refuses_above_300k():
    assert abs(materials.physics_frey_silicon_index(1300 * NM, 295.0) - 3.50616) < 5e-6
    assert abs(materials.physics_frey_silicon_index(1300 * NM, 250.0) - 3.49818) < 5e-6
    with pytest.raises(ValueError):
        materials.physics_frey_silicon_index(L1310, 310.0)


def test_02_section_2_2_table():
    """Materials notes §2.2: n (Li), n (Frey level), dn/dT, d2n/dT2 and n_g,Si (Li) at 1310 nm, 273-400 K."""
    n_li = [3.49652, 3.50162, 3.50655, 3.51164, 3.51689, 3.52227]
    n_fr = [3.50060, 3.50570, 3.51064, 3.51573, 3.52097, 3.52635]
    dndt = [1.861e-4, 1.938e-4, 2.006e-4, 2.068e-4, 2.126e-4, 2.179e-4]
    d2 = [2.98e-7, 2.78e-7, 2.59e-7, 2.41e-7, 2.22e-7, 2.04e-7]
    ng_li = [3.6666, 3.6736, 3.6802, 3.6871, 3.6941, 3.7012]
    T = np.array(TEMPS)
    assert _close(materials.physics_li_silicon_index(L1310, T), n_li, atol=6e-6)
    assert _close(materials.physics_silicon_index(L1310, T), n_fr, atol=6e-6)
    assert _close(materials.physics_silicon_thermo_optic_slope(L1310, T), dndt, atol=0.0006e-4)
    assert _close(materials.physics_silicon_thermo_optic_curvature(L1310, T), d2, atol=0.006e-7)
    assert _close(comparisons.physics_li_silicon_group_index(L1310, T), ng_li, atol=6e-5)


def test_frey_level_offsets():
    """Materials notes §2.3: +4.6e-3 at 1260 nm, +4.1e-3 (4.085e-3) at 1310 nm, +3.7e-3 at 1360 nm."""
    assert _close(materials.physics_silicon_index_offset(np.array([1260, 1310, 1360]) * NM), [4.62e-3, 4.085e-3, 3.67e-3],
                  atol=1e-5)


def test_recommended_level_crosschecks():
    """Recommended model against Franta 2017 (3.50555 at 300 K) within its +/-5e-4, and against Frey Table 4
    dn/dT (1.94e-4 at 1.3 um, 295 K, printed) within the stated +/-0.07e-4."""
    assert abs(materials.physics_silicon_index(L1310, 300.0) - 3.50555) < 5e-4
    assert abs(materials.physics_silicon_thermo_optic_slope(1300 * NM, 295.0) - 1.94e-4) < 0.07e-4
    # Franta low corner
    assert abs(materials.physics_silicon_thermo_optic_slope(L1310, 300.0) - 1.871e-4) <= materials.physics_silicon_slope_uncertainty(300.0)
    # Lukes 2.04e-4 at 1.327 um / 300 K is the documented high corner (about 1.4 sigma above)
    assert 1.0 < (2.04e-4 - materials.physics_silicon_thermo_optic_slope(1327 * NM, 300.0)) / materials.physics_silicon_slope_uncertainty(300.0) < 2.0


def test_group_index_one_model():
    """Materials notes log #6: n_g,Si from the recommended model is 3.690 (Frey Sellmeier 3.689 at 295 K, Franta 3.690),
    inside 3.674-3.690 +/- 0.02, and consistent with n_si by numerical differentiation of the SAME function."""
    ng = materials.physics_silicon_group_index(L1310, 300.0)
    assert abs(ng - 3.690) < 1e-3
    assert abs(ng - 3.689) < 2e-3 and 3.674 - 0.02 <= ng <= 3.690 + 0.02
    # Frey Sellmeier group index at 295 K (independent function) agrees with the recommended model at 295 K
    h = 1e-3 * 1e-6
    ng_frey = materials.physics_frey_silicon_index(L1310, 295.0) - L1310 * (materials.physics_frey_silicon_index(L1310 + h, 295.0)
                                                              - materials.physics_frey_silicon_index(L1310 - h, 295.0)) / (2 * h)
    assert abs(materials.physics_silicon_group_index(L1310, 295.0) - ng_frey) < 2e-3
    assert abs(ng_frey - 3.689) < 1e-3
    # Frey Table 3 prints dn/dlam = -0.14803 /um at 1.3 um, 295 K (n_g 3.699): inside the +/-0.02 band
    assert abs(materials.physics_silicon_group_index(1300 * NM, 295.0) - (3.50616 + 1.3 * 0.14803)) < 0.02


def test_dn_dt_rise_and_slope():
    """+17 % from 273 to 400 K (Li); beta = d2n/dT2 / dn/dT = 1.43e-3 /K at 300 K (the thermo-optic relation R1 uses
    ~1.4e-3), inside the 1.0e-3 (Franta) to 1.45e-3 (Li) source range."""
    r = materials.physics_silicon_thermo_optic_slope(L1310, 400.0) / materials.physics_silicon_thermo_optic_slope(L1310, 273.15) - 1
    assert abs(r - 0.17) < 0.01
    b = materials.physics_relative_silicon_slope_change(L1310, 300.0)
    assert abs(b - 1.434e-3) < 0.005e-3 and 1.0e-3 <= b <= 1.45e-3


def test_cocorullo_cross_check():
    assert abs(materials.physics_silicon_slope_at_1523_nm(300.0) - 1.855e-4) < 0.001e-4
    assert abs(materials.physics_silicon_slope_at_1523_nm(375.0) - 2.04e-4) < 0.005e-4
    # scaled to 1310 nm by Li's wavelength ratio: 1.95e-4 / 2.13e-4 (materials notes §2.3)
    for t, ref in ((300.0, 1.95e-4), (375.0, 2.13e-4)):
        scaled = (materials.physics_silicon_slope_at_1523_nm(t) * materials.physics_silicon_thermo_optic_slope(L1310, t)
                  / materials.physics_silicon_thermo_optic_slope(1523 * NM, t))
        assert abs(scaled - ref) < 0.01e-4


# -------------------------------------------------------------------------------- derivative convergence (h-refinement)

def _richardson(f, x, h):
    """Central differences at h, h/2, h/4; returns (estimates, Richardson-extrapolated value)."""
    d = [(f(x + s) - f(x - s)) / (2 * s) for s in (h, h / 2, h / 4)]
    return d, (4 * d[2] - d[1]) / 3


@pytest.mark.parametrize("t", [273.15, 300.0, 375.0, 400.0])
def test_analytic_temperature_derivatives_converge(t):
    """The analytic dn/dT and d2n/dT2 agree with refined finite differences of n_si; the FD error falls as h^2."""
    f = lambda T: materials.physics_silicon_index(L1310, T)  # noqa: E731
    d, rich = _richardson(f, t, 2.0)
    exact = materials.physics_silicon_thermo_optic_slope(L1310, t)
    errs = [abs(x - exact) for x in d]
    assert errs[0] > errs[1] > errs[2]
    assert 3.0 < errs[0] / errs[1] < 5.0          # second-order convergence
    assert abs(rich - exact) < 1e-6 * exact
    g = lambda T: materials.physics_silicon_thermo_optic_slope(L1310, T)  # noqa: E731
    _, rich2 = _richardson(g, t, 2.0)
    assert abs(rich2 - materials.physics_silicon_thermo_optic_curvature(L1310, t)) < 1e-6 * abs(rich2)


@pytest.mark.parametrize("level", ["frey", "li"])
def test_analytic_wavelength_derivative_converges(level):
    f = lambda lam: {"li": materials.physics_li_silicon_index, "frey": materials.physics_silicon_index}[level](lam, 300.0)  # noqa: E731
    d, rich = _richardson(f, L1310, 2e-9)
    exact = {"li": comparisons.physics_li_silicon_dispersion, "frey": materials.physics_silicon_dispersion}[level](L1310, 300.0)
    assert abs(rich - exact) < 1e-6 * abs(exact)
    g = lambda lam: materials.physics_oxide_index(lam, 300.0)  # noqa: E731
    _, rich_ox = _richardson(g, L1310, 2e-9)
    assert abs(rich_ox - materials.physics_oxide_dispersion(L1310)) < 1e-6 * abs(rich_ox)


def test_sio2_index_integrates_its_dn_dt_and_strain_integrates_alpha():
    for kind in ("thermal", "pecvd"):
        _, rich = _richardson(lambda T: materials.physics_oxide_index(L1310, T, kind), 350.0, 2.0)
        assert abs(rich - materials.physics_oxide_thermo_optic_slope(350.0, kind)) < 1e-6 * rich
    _, rich = _richardson(lambda T: materials.physics_silicon_thermal_strain(T, 300.0), 340.0, 2.0)
    assert abs(rich - materials.physics_silicon_expansion_coefficient(340.0)) < 1e-6 * rich
    assert materials.physics_silicon_thermal_strain(300.0, 300.0) == 0.0


# ------------------------------------------------------------------------------------------- ring thermal-shift ceiling

def test_ring_thermal_shift_ceiling_table():
    """Materials notes §3 (pure Li, n_eff/n_g = 0.6): 68.3/71.1/75.8/77.8/79.7 pm/K; strict all-Si 72.3/79.2/81.1
    (log #7)."""
    T = np.array([273.15, 300.0, 350.0, 375.0, 400.0])
    tot, to, ex = comparisons.physics_li_shift_ceiling(L1310, T, 0.6)
    assert _close(tot, [68.3, 71.1, 75.8, 77.8, 79.7], atol=0.051)
    assert _close(to, [66.5, 69.1, 73.5, 75.4, 77.1], atol=0.051)
    strict = comparisons.physics_li_shift_ceiling(L1310, np.array([300.0, 375.0, 400.0]), "all_si")[0]
    assert _close(strict, [72.3, 79.2, 81.1], atol=0.051)
    # one-model version (recommended n_g 3.690) is about 0.3 pm/K lower; 86 pm/K stays out of reach at 400 K
    rec = materials.physics_ring_thermal_shift_ceiling(L1310, 300.0)[0]
    assert -0.45 < rec - 71.1 < -0.15
    assert materials.physics_ring_thermal_shift_ceiling(L1310, 400.0, "all_si")[0] < 85.86 / 1.05


# --------------------------------------------------------------------------------------------------- oxides and nitride

def test_sio2_index():
    assert abs(materials.physics_malitson_silica_index(L1310) - 1.44680) < 5e-6
    # Malitson x n_air against the absolute CHARMS index at 295 K (Leviton & Frey Table 4, printed), 1e-5
    assert abs(materials.physics_oxide_index(1200 * NM, 295.0, "fused") - 1.44845) < 2e-5
    assert abs(materials.physics_oxide_index(1500 * NM, 295.0, "fused") - 1.44502) < 2e-5
    assert abs(materials.physics_oxide_index(L1310, 295.0, "thermal") - 1.447) < 1e-3       # notes: use 1.447 for the BOX
    assert abs(materials.physics_oxide_index(L1310, 295.0, "pecvd") - 1.45) < 1e-12           # notes: 1.45 +/- 0.01 for PECVD/BEOL
    assert materials.physics_oxide_index(L1310, 295.0, "beol") == materials.physics_oxide_index(L1310, 295.0, "pecvd")
    ng_malitson = materials.physics_malitson_silica_index(L1310) - L1310 * materials.physics_oxide_dispersion(L1310) / 1.00027
    assert abs(ng_malitson - 1.4616) < 1e-4


def test_sio2_dn_dt():
    assert _close(materials.physics_oxide_thermo_optic_slope(np.array([295.0, 300.0, 375.0])), [8.45e-6, 8.57e-6, 1.04e-5],
                  atol=0.005e-5)
    assert abs(materials.physics_oxide_thermo_optic_slope(295.0, "pecvd") - 0.95e-5) < 1e-12
    # oxide (dn/dT)/n_g is about 9x smaller than silicon's (materials notes §3)
    ratio = ((materials.physics_silicon_thermo_optic_slope(L1310, 300.0) / materials.physics_silicon_group_index(L1310, 300.0))
             / (materials.physics_oxide_thermo_optic_slope(300.0) / materials.physics_oxide_group_index(L1310, 300.0)))
    assert 8.0 < ratio < 10.0


def test_si3n4():
    assert abs(materials.physics_nitride_index(L1310) - 2.0031) < 1e-4
    assert abs(materials.physics_nitride_group_index(L1310) - 2.042) < 1e-3
    assert materials.DN_DT_SI3N4_PER_K == 2.45e-5


# ---------------------------------------------------------------------------------------------------- thermal expansion

def test_alpha_si_okada_and_souza_crosscheck():
    T = np.array([273.15, 300.0, 375.0, 400.0])
    assert _close(materials.physics_silicon_expansion_coefficient(T), [2.327e-6, 2.568e-6, 3.082e-6, 3.212e-6], atol=0.002e-6)
    # Souza 2018 (docs/research/06_TEXTBOOK_AUDIT.md, §2.6, corrected): 2.5e-6 at 300 K within Okada's +/-2e-7;
    # net rise ~+27 %/100 K (ours +25 %)
    assert abs(materials.physics_silicon_expansion_coefficient(300.0) - 2.5e-6) < 2e-7
    assert abs(materials.physics_silicon_expansion_coefficient(400.0) / materials.physics_silicon_expansion_coefficient(300.0) - 1.27) < 0.04
    # expansion term of the ring shift: lam (n_eff/n_g) alpha = 2.0 pm/K (300 K), 2.4 pm/K (375 K) at 0.6 (notes §6)
    assert _close(L1310 * 0.6 * materials.physics_silicon_expansion_coefficient(np.array([300.0, 375.0])) * 1e12, [2.0, 2.4], atol=0.05)


def test_alpha_sio2_reproduces_both_corning_means():
    """Instantaneous linear alpha(T) whose averages equal the printed 0.52 (5-35 C) and 0.57 ppm/K (0-200 C)."""
    for lo, hi, mean in ((278.15, 308.15, 0.52e-6), (273.15, 473.15, 0.57e-6)):
        T = np.linspace(lo, hi, 2001)
        assert abs(np.trapezoid(materials.physics_oxide_expansion_coefficient(T), T) / (hi - lo) - mean) < 1e-10


# ------------------------------------------------------------------------------- thermal conductivity and heat capacity

def test_k_si_bulk():
    T = np.array([273.15, 300.0, 375.0, 400.0])
    assert _close(materials.physics_bulk_silicon_conductivity(T), [167.2, 148.0, 110.7, 101.8], atol=0.06)
    # CRC/TPRC recalled set 168 / 148 / 98.9 within about 3 %
    assert _close(materials.physics_bulk_silicon_conductivity(np.array([273.15, 300.0, 400.0])), [168.0, 148.0, 98.9], rtol=0.035)


def test_k_si_film_corrected_fit():
    """Materials notes §5.2 table (corrected, d0 = 170 nm) plus the 160 and 200 nm films of the two stack
    hypotheses."""
    table = {220.0: (87.2, 83.5, 72.5, 69.1), 200.0: (None, 80.0, 70.1, None), 250.0: (93.0, 88.1, 75.7, 72.0),
             150.0: (71.0, 69.0, 63.0, 60.0)}
    temps = (273.15, 300.0, 375.0, 400.0)
    for d, vals in table.items():
        for t, v in zip(temps, vals):
            if v is not None:
                assert abs(materials.physics_silicon_film_conductivity(t, d) - v) < 0.6, (d, t)
    assert abs(materials.physics_silicon_film_conductivity(300.0, 220.0) - 84.0) < 0.6                     # headline 84 W/mK
    # -13 % from 300 K to 375 K
    assert abs(materials.physics_silicon_film_conductivity(375.0, 220.0) / materials.physics_silicon_film_conductivity(300.0, 220.0) - 0.87) < 0.005
    assert abs(materials.physics_silicon_film_conductivity(300.0, 160.0) - 71.76) < 0.01
    assert abs(materials.physics_silicon_film_conductivity(375.0, 160.0) - 64.23) < 0.01
    assert abs(materials.physics_silicon_film_conductivity(300.0, 200.0) - 80.0) < 0.01
    # anchor: Aubain & Bandaru 2010, 260 nm, 90 +/- 10 W/mK; d0 range 125-221 nm maps to 73-95 W/mK at 220 nm
    assert abs(materials.physics_silicon_film_conductivity(300.0, 260.0) - 90.0) < 1.0
    assert abs(materials.physics_silicon_film_conductivity(300.0, 220.0, d0_nm=125.0) - 95.0) < 1.0
    assert abs(materials.physics_silicon_film_conductivity(300.0, 220.0, d0_nm=221.0) - 73.0) < 1.0
    # film is weaker in T than bulk (-13 % vs -25 %)
    assert abs(materials.physics_bulk_silicon_conductivity(375.0) / materials.physics_bulk_silicon_conductivity(300.0) - 0.75) < 0.005
    with pytest.warns(materials.MaterialRangeWarning):
        materials.physics_silicon_film_conductivity(300.0, 100.0)    # outside the anchored 150-300 nm range


def test_k_oxides_and_metals():
    assert _close(materials.physics_oxide_conductivity(np.array([300.0, 375.0])), [1.38, 1.485], atol=0.001)
    assert abs(materials.physics_oxide_conductivity(300.0, "pecvd") - 0.9 * 1.38) < 1e-12
    assert materials.physics_dielectric_conductivity(300.0, "dense") == 0.7 and materials.physics_dielectric_conductivity(300.0, "porous30") == 0.1
    assert materials.physics_metal_conductivity("cu_beol", 300.0, "low") == 250.0
    assert 250.0 <= materials.physics_metal_conductivity("cu_beol", 300.0) <= 380.0
    # Wiedemann-Franz check of the Cu BEOL range: L0 T / rho for rho 2.0-2.9 uOhm cm spans 250-366 W/mK
    L0 = materials.io_material_data()["k_metals"]["coefficients"]["L0_w_ohm_per_k2"]
    assert 250.0 <= L0 * 300.0 / 2.25e-8 <= 380.0
    assert materials.physics_interface_heat_resistance("si_sio2") == 2e-8
    assert materials.physics_interface_heat_resistance("metal_dielectric") == 2e-7


def test_heat_capacity_and_rho_c():
    T = np.array([273.15, 300.0, 375.0, 400.0])
    assert _close(materials.physics_silicon_specific_heat(T), [677.1, 711.0, 780.7, 797.9], atol=0.06)
    assert _close(materials.physics_oxide_specific_heat(T), [659.7, 709.0, 825.3, 858.0], atol=0.06)
    assert _close(materials.physics_volumetric_heat_capacity("si", T), [1.577e6, 1.656e6, 1.818e6, 1.858e6], atol=0.0006e6)
    assert _close(materials.physics_volumetric_heat_capacity("sio2", T), [1.451e6, 1.560e6, 1.816e6, 1.888e6], atol=0.0006e6)
    # NIST-JANAF: Cp(Si) = 0.7121 and 0.7884 J/(g K) at 298.15 and 400 K; model within 0.5 % and 1.2 %
    assert abs(materials.physics_silicon_specific_heat(298.15) / 712.1 - 1) < 0.005
    assert abs(materials.physics_silicon_specific_heat(400.0) / 788.4 - 1) < 0.0125
    assert materials.physics_volumetric_heat_capacity("cu", 300.0) == 3.45e6 and materials.physics_volumetric_heat_capacity("w_film", 350.0) == 2.55e6
    assert materials.physics_volumetric_heat_capacity("tin", 300.0) == 3.1e6
    with pytest.raises(ValueError):
        materials.physics_volumetric_heat_capacity("si3n4", 300.0)


def test_thermal_properties_registry_and_diffusivity():
    for m in materials.THERMAL_MATERIALS:
        p = materials.physics_thermal_properties(m, np.array([300.0, 375.0]), film_nm=200.0)
        assert np.all(np.asarray(p["k_w_per_m_k"]) > 0) and np.all(np.asarray(p["rho_c_j_per_m3_k"]) > 0)
    assert abs(materials.physics_thermal_properties("si_bulk", 300.0)["diffusivity_m2_per_s"] - 8.9e-5) < 0.06e-5
    assert abs(materials.physics_thermal_properties("sio2_thermal", 300.0)["diffusivity_m2_per_s"] - 8.8e-7) < 0.06e-7
    with pytest.raises(ValueError):
        materials.physics_thermal_properties("si_film", 300.0)


# ------------------------------------------------------------------------------------ free carriers (plasma dispersion)

def test_plasma_dispersion_side_by_side_table():
    """Materials notes §7 side-by-side table at N_e = N_h."""
    N = np.array([1e17, 1e18, 5e18])
    dn, da = materials.physics_carrier_index_and_loss(N, N)
    assert _close(dn, [-2.52e-4, -1.92e-3, -8.10e-3], atol=[0.0051e-4, 0.0051e-3, 0.0051e-3])
    assert _close(np.asarray(da) / 100, [0.60, 8.69, 56.9], atol=[0.0051, 0.0051, 0.051])
    dn_sb, da_sb = physics_carrier_response_for_fit(N, N, "soref1987")
    assert _close(dn_sb, [-3.01e-4, -2.13e-3, -8.56e-3], atol=[0.0051e-4, 0.0051e-3, 0.0051e-3])
    assert _close(np.asarray(da_sb) / 100, [1.0, 10.0, 50.0], rtol=1e-12)
    # headline 5: NSM 10 % smaller |dn| and 13 % smaller dalpha than SB at 1e18
    assert abs(dn[1] / dn_sb[1] - 0.90) < 0.01 and abs(da[1] / da_sb[1] - 0.87) < 0.01


def test_plasma_small_signal_table():
    """Materials notes §7 effective small-signal coefficients (NSM 1.3 um) at 1e16, 1e17, 1e18 cm^-3 (cm^2, cm^3)."""
    ref = {1e16: (2.0e-18, 3.0e-18, -5.5e-22, -2.4e-21), 1e17: (3.3e-18, 3.6e-18, -5.7e-22, -1.6e-21),
           1e18: (5.7e-18, 4.4e-18, -5.9e-22, -1.1e-21)}
    for n, (se, sh, dne, dnh) in ref.items():
        d = materials.physics_carrier_sensitivities(n, n)
        assert _close([d["sigma_e_cm2"], d["sigma_h_cm2"], d["dn_dne_cm3"], d["dn_dnh_cm3"]], [se, sh, dne, dnh],
                      rtol=0.05), n
    sb = physics_carrier_slopes_for_fit(1e18, 1e18, "soref1987")
    assert _close([sb["sigma_e_cm2"], sb["sigma_h_cm2"]], [6e-18, 4e-18], rtol=1e-12)


def test_plasma_depletion_sign_and_guards():
    """Removing carriers (reverse bias) raises the index and lowers the loss; negative densities are refused."""
    dn, da = materials.physics_carrier_index_and_loss_change(1e18, 1e18, 5e17, 5e17)
    assert dn > 0 and da < 0
    with pytest.raises(ValueError):
        materials.physics_carrier_index_and_loss(-1e17, 0.0)
    with pytest.raises(ValueError):
        physics_carrier_response_for_fit(1e18, 1e18, "soref1987", band_um=1.55)
    with pytest.warns(materials.MaterialRangeWarning):
        materials.physics_carrier_index_and_loss(1e15, 1e15)
    assert materials.physics_carrier_index_and_loss(0.0, 0.0) == (0.0, 0.0)
    assert materials.physics_carrier_temperature_factor(300.0) == 1.0
    assert abs(materials.physics_carrier_temperature_factor(400.0, "dalpha", "high") - 1.3) < 1e-12
    assert abs(materials.physics_carrier_temperature_factor(400.0, "dn", "low") - 0.95) < 1e-12


def test_plasma_against_tidy3d_implementation():
    """Independent implementation: Tidy3D's NedeljkovicSorefMashanovich at exactly 1.3 um. Tidy3D samples a 200-point
    log grid in N, so agreement is limited to its interpolation error (~0.3 %)."""
    td = pytest.importorskip("tidy3d")
    from tidy3d.components.parameter_perturbation import NedeljkovicSorefMashanovich
    model = NedeljkovicSorefMashanovich(ref_freq=td.C_0 / 1.3)
    for n in (1e17, 1e18, 5e18):
        ne, nh = np.array([n]), np.array([0.7 * n])   # 0.7e17 is below the fit range: same formula, no warning
        dn_t = float(np.ravel(model.delta_n().charge.sample(electron_density=ne, hole_density=nh))[0])
        dk_t = float(np.ravel(model.delta_k().charge.sample(electron_density=ne, hole_density=nh))[0])
        dn, da = materials.physics_carrier_index_and_loss(n, 0.7 * n, warn=False)
        assert abs(dn_t / dn - 1) < 0.01
        assert abs(4 * np.pi * dk_t / 1.3e-6 / da - 1) < 0.01


def test_indices_against_tidy3d_material_library():
    """Independent transcriptions in Tidy3D's library: Li's room-temperature Sellmeier (Li1993_293K) within Li's
    +/-2e-3 of the Li T-formula; Green 2008 (lossless) on the Li level (2e-5); Palik SiO2 vs Malitson (3e-5); Luke
    Si3N4 identical. Our recommended Si level sits 4.1e-3 above these Li-level tables by construction (Frey/Franta)."""
    td = pytest.importorskip("tidy3d")
    lib = td.material_library

    def n_lib(mat, var, lam_um):
        return float(np.real(lib[mat][var].nk_model(td.C_0 / lam_um)[0]))

    for lam in (1.26, 1.31, 1.36):
        assert abs(n_lib("cSi", "Li1993_293K", lam) - materials.physics_li_silicon_index(lam * 1e-6, 293.0)) < 2e-3
    assert abs(n_lib("cSi", "Green2008_Lossless", 1.31) - materials.physics_li_silicon_index(L1310, 300.0)) < 1e-4
    assert abs(materials.physics_silicon_index(L1310, 300.0) - n_lib("cSi", "Green2008_Lossless", 1.31) - 4.1e-3) < 2e-4
    assert abs(n_lib("SiO2", "Palik_NoLoss", 1.31) - materials.physics_malitson_silica_index(L1310)) < 1e-4
    assert abs(n_lib("Si3N4", "Luke2015Sellmeier", 1.31) - materials.physics_nitride_index(L1310)) < 1e-6


def test_nonlinear_constants():
    assert materials.physics_two_photon_absorption() == 0.9e-11
    assert (materials.physics_two_photon_absorption("low"), materials.physics_two_photon_absorption("high")) == (0.5e-11, 2.0e-11)
    assert materials.physics_kerr_index() == 4e-18
    assert (materials.physics_kerr_index("low"), materials.physics_kerr_index("high")) == (3e-18, 6e-18)


# ----------------------------------------------------------------------------------------------------- junction physics

def test_bandgap_ni_vbi():
    T = np.array([273.15, 300.0, 375.0, 400.0])
    assert _close(materials.physics_silicon_band_gap(T), [1.1312, 1.1245, 1.1042, 1.0969], atol=6e-5)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", materials.MaterialRangeWarning)
        ni = materials.physics_intrinsic_carrier_density(np.array([273.15, 300.0, 325.0, 350.0, 375.0, 400.0]))
    assert _close(ni, [8.43e8, 9.70e9, 6.67e10, 3.53e11, 1.51e12, 5.47e12], rtol=0.005)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", materials.MaterialRangeWarning)
        assert _close(materials.physics_junction_builtin_voltage(1e18, 1e18, np.array([273.15, 300.0, 375.0, 400.0])),
                      [0.9836, 0.954, 0.8661, 0.8353], atol=6e-5)
        assert abs(materials.physics_junction_builtin_voltage(5e17, 5e17, 300.0) - 0.9182) < 6e-5
        assert abs(materials.physics_builtin_voltage_slope(1e18, 1e18, 300.0) + 1.122e-3) < 0.002e-3
        assert abs(materials.physics_builtin_voltage_slope(1e18, 1e18, 375.0) + 1.219e-3) < 0.002e-3
        _, rich = _richardson(lambda t: materials.physics_junction_builtin_voltage(1e18, 1e18, t), 330.0, 2.0)
        assert abs(rich - materials.physics_builtin_voltage_slope(1e18, 1e18, 330.0)) < 1e-6 * abs(rich)


# ------------------------------------------------------------------------------------------- heater resistivity and TCR

def test_doped_si_resistivity_and_tcr_table():
    """Materials notes §9 derived table (Arora / Masetti, full ionization) and the printed 23 C reference table."""
    rows = [  # N, type, rho_arora, rho_masetti (ohm cm), TCR300, TCR375, rho375/rho300
        (1e18, "n", 2.38e-2, 2.25e-2, 1.26e-3, 1.52e-3, 1.11), (1e18, "p", 4.36e-2, 3.89e-2, 1.62e-3, 1.82e-3, 1.14),
        (1e19, "n", 5.47e-3, 5.44e-3, 1.25e-3, 1.06e-3, 1.09), (1e19, "p", 9.08e-3, 8.53e-3, 1.31e-3, 1.12e-3, 1.09),
        (1e20, "n", 6.82e-4, 8.52e-4, 1.75e-3, 1.39e-3, 1.12), (1e20, "p", 1.11e-3, 1.25e-3, 1.76e-3, 1.40e-3, 1.12)]
    for N, c, ra, rm, t300, t375, ratio in rows:
        assert abs(materials.physics_doped_silicon_resistivity(N, 300.0, c) * 100 / ra - 1) < 0.003, (N, c)
        assert abs(comparisons.physics_masetti_resistivity(N, c) * 100 / rm - 1) < 0.003, (N, c)
        assert abs(materials.physics_doped_silicon_resistance_slope(N, 300.0, c) - t300) < 0.006e-3, (N, c)
        assert abs(materials.physics_doped_silicon_resistance_slope(N, 375.0, c) - t375) < 0.006e-3, (N, c)
        r = materials.physics_doped_silicon_resistivity(N, 375.0, c) / materials.physics_doped_silicon_resistivity(N, 300.0, c)
        assert abs(r - ratio) < 0.006
    # printed reference table at 23 C: Masetti within 9 % everywhere; Arora 13 % low at 1e20 n
    table = {(1e18, "n"): 2.3e-2, (1e19, "n"): 5.5e-3, (1e20, "n"): 7.8e-4,
             (1e18, "p"): 4.5e-2, (1e19, "p"): 8.5e-3, (1e20, "p"): 1.2e-3}
    for (N, c), rho in table.items():
        assert abs(comparisons.physics_masetti_resistivity(N, c) * 100 / rho - 1) < 0.14
    assert abs(materials.physics_doped_silicon_resistivity(1e20, 300.0, "n") * 100 / 7.8e-4 - 1 + 0.13) < 0.01


def test_heater_tcr_families():
    """Heater TCR families: doped Si 1.0-1.8e-3, TiN about 0.5e-3, silicides and W 2-4.5e-3 /K."""
    lo, hi = materials.physics_heater_temperature_coefficient("doped_si", "low"), materials.physics_heater_temperature_coefficient("doped_si", "high")
    assert (lo, hi) == (1.0e-3, 1.8e-3) and lo <= materials.physics_heater_temperature_coefficient("doped_si") <= hi
    assert abs(materials.physics_heater_temperature_coefficient("tin") - 0.5e-3) < 0.05e-3
    for fam in ("silicide", "w"):
        assert 2.0e-3 <= materials.physics_heater_temperature_coefficient(fam) <= 4.6e-3 and materials.physics_heater_temperature_coefficient(fam, "low") >= 2.0e-3
    assert materials.physics_heater_temperature_coefficient("inring_noundercut") == materials.physics_heater_temperature_coefficient("doped_si")
    assert materials.physics_heater_temperature_coefficient("silicide_undercut") == materials.physics_heater_temperature_coefficient("silicide")
    # the Arora-derived TCR of heater-doped Si (1e19-1e20, n and p, 300-375 K) lies inside the doped_si family range
    for N in (1e19, 1e20):
        for c in ("n", "p"):
            for t in (300.0, 375.0):
                assert lo <= materials.physics_doped_silicon_resistance_slope(N, t, c) <= hi
    # the textbook's LIGHTMATTER_2025 fit (1e-3 /K) sits at the low end of doped Si
    assert materials.io_material_data()["heater_tcr_family"]["textbook_g25_fit"]["value"] == lo
    assert abs(materials.physics_heater_resistance_ratio(375.0, 300.0, 1.4e-3) - 1.105) < 1e-12
    with pytest.raises(ValueError):
        materials.physics_heater_temperature_coefficient("nichrome")


# ------------------------------------------------------------------------------------------------- germanium photodiode

def test_ge_photodiode():
    assert abs(materials.physics_detector_quantum_limit(L1310) - 1.0566) < 1e-4
    assert materials.physics_detector_quantum_limit(L1310) > 1.04          # LIGHTMATTER_2025 top end is 98 % of the limit
    assert abs(materials.physics_germanium_dark_current(1.0, 358.15) - 11.2) < 0.05     # 85 C vs 25 C
    assert abs(materials.physics_germanium_dark_current(1.0, 378.15) - 21.0) < 0.1      # 105 C vs 25 C
    # Colace 2008: x1.6 per 10 C near room temperature with Ea 0.37 eV
    assert abs(materials.physics_germanium_dark_current(1.0, 308.15) - 1.6) < 0.01
    # Koester 2006: x10 from RT to 85 C sits inside the Ea range 0.35-0.38 eV
    lo = materials.physics_germanium_dark_current(1.0, 358.15, ea_ev=materials.physics_dark_current_activation_energy("low"))
    hi = materials.physics_germanium_dark_current(1.0, 358.15, ea_ev=materials.physics_dark_current_activation_energy("high"))
    assert lo < 10.0 < hi
    assert materials.physics_dark_current_activation_energy("stress") == 0.5
    assert materials.GE_PD_DARK_I0_A_RANGE == (1e-9, 30e-9)
    assert materials.physics_germanium_responsivity(0.9, 378.15) == 0.9


# --------------------------------------------------------------------------------- JSON copy, vectorization, docs table

def test_materials_json_meta_and_research_hash():
    d = materials.io_material_data()
    assert d["_meta"]["schema"] == materials.MODEL_ID
    for key, entry in d.items():
        if key.startswith("_"):
            continue
        for field in ("quantity", "unit", "model", "coefficients", "source", "provenance"):
            assert field in entry, (key, field)
    # the cleaned copy records which research file it came from; fail if the research JSON changed since
    src = REPO / "docs/research/02_materials.json"
    if src.exists():
        assert hashlib.sha256(src.read_bytes()).hexdigest() == d["_meta"]["derived_from"][
            "docs/research/02_materials.json"], "02_materials.json changed: re-sync mrm/data/materials.json"
    assert len(materials.io_material_digest()) == 64
    assert materials.packing_material_sources()["sha256"] == materials.io_material_digest()


# materials.json entry -> the code that computes its reference values from their stored arguments
_REFERENCE_FUNCTIONS = {
    "si_index_li1980": lambda a: materials.physics_li_silicon_index(a["lam_nm"] * NM, a["t_k"]),
    "si_index_recommended": lambda a: materials.physics_silicon_index(a["lam_nm"] * NM, a["t_k"]),
    "si_dn_dt": lambda a: materials.physics_silicon_thermo_optic_slope(a["lam_nm"] * NM, a["t_k"]),
    "si_d2n_dt2": lambda a: materials.physics_silicon_thermo_optic_curvature(a["lam_nm"] * NM, a["t_k"]),
    "si_dn_dt_slope": lambda a: materials.physics_relative_silicon_slope_change(a["lam_nm"] * NM, a["t_k"]),
    "si_dn_dt_cocorullo1523": lambda a: materials.physics_silicon_slope_at_1523_nm(a["t_k"]),
    "si_group_index": lambda a: {"li": comparisons.physics_li_silicon_group_index, "frey": materials.physics_silicon_group_index}[a["level"]](a["lam_nm"] * NM, a["t_k"]),
    "si_absorption_band": lambda a: materials.physics_silicon_band_absorption(a["lam_nm"] * NM) / 100,
    "ring_thermal_shift_ceiling": lambda a: {"li": comparisons.physics_li_shift_ceiling, "frey": materials.physics_ring_thermal_shift_ceiling}[a["level"]](a["lam_nm"] * NM, a["t_k"], a["neff_over_ng"])[0],
    "sio2_index_malitson": lambda a: materials.physics_malitson_silica_index(a["lam_nm"] * NM),
    "sio2_index_films": lambda a: materials.physics_oxide_index(a["lam_nm"] * NM, a["t_k"], a["kind"]),
    "sio2_dn_dt": lambda a: materials.physics_oxide_thermo_optic_slope(a["t_k"], a["kind"]),
    "si3n4_index_luke": lambda a: materials.physics_nitride_index(a["lam_nm"] * NM),
    "si3n4_dn_dt": lambda a: materials.DN_DT_SI3N4_PER_K,
    "si_alpha_l": lambda a: materials.physics_silicon_expansion_coefficient(a["t_k"]),
    "sio2_alpha_l": lambda a: materials.physics_oxide_expansion_coefficient(a["t_k"]),
    "thermo_mechanical": lambda a: L1310 * 0.6 * materials.physics_silicon_expansion_coefficient(a["t_k"]) * 1e12,
    "k_si_bulk": lambda a: materials.physics_bulk_silicon_conductivity(a["t_k"]),
    "k_si_film": lambda a: materials.physics_silicon_film_conductivity(a["t_k"], a["film_nm"]),
    "k_sio2": lambda a: materials.physics_oxide_conductivity(a["t_k"], a["kind"]),
    "k_low_k": lambda a: materials.physics_dielectric_conductivity(300.0, a["kind"]),
    "k_metals": lambda a: materials.physics_metal_conductivity(a["metal"], 300.0),
    "thermal_boundary_resistance": lambda a: materials.physics_interface_heat_resistance(a["interface"]),
    "cp_si": lambda a: materials.physics_silicon_specific_heat(a["t_k"]),
    "cp_sio2": lambda a: materials.physics_oxide_specific_heat(a["t_k"]),
    "rho_c": lambda a: materials.physics_volumetric_heat_capacity(a["material"], a["t_k"]),
    "thermal_diffusivity": lambda a: materials.physics_thermal_properties(a["material"], a["t_k"])["diffusivity_m2_per_s"],
    "tpa_beta": lambda a: materials.physics_two_photon_absorption(),
    "kerr_n2": lambda a: materials.physics_kerr_index(),
    "doped_si_resistivity": lambda a: ({"arora": materials.physics_doped_silicon_resistivity, "masetti": comparisons.physics_masetti_resistivity}[a["model"]](a["n_per_cm3"], carrier=a["carrier"])) * 100,
    "doped_si_tcr": lambda a: materials.physics_doped_silicon_resistance_slope(a["n_per_cm3"], a["t_k"], a["carrier"]),
    "heater_tcr_family": lambda a: materials.physics_heater_temperature_coefficient(a["family"]),
    "ge_pd_responsivity": lambda a: materials.physics_detector_quantum_limit(a["lam_nm"] * NM, a["eta"]),
    "ge_pd_dark_current": lambda a: materials.physics_germanium_dark_current(1.0, a["t_k"]),
    "si_bandgap": lambda a: materials.physics_silicon_band_gap(a["t_k"]),
    "si_intrinsic_density": lambda a: materials.physics_intrinsic_carrier_density(a["t_k"]),
    "pn_builtin_voltage": lambda a: materials.physics_junction_builtin_voltage(a["na_per_cm3"], a["nd_per_cm3"], a["t_k"]),
}


def _digits_tol(v):
    """Half a unit in the last printed significant digit (values were printed to 3-6 significant digits)."""
    s = f"{abs(v):.6g}"
    mant = s.split("e")[0]
    exp = int(s.split("e")[1]) if "e" in s else 0
    dec = len(mant.split(".")[1]) if "." in mant else 0
    return 0.5 * 10 ** (exp - dec) * 1.0001 + 1e-15


@pytest.mark.filterwarnings("ignore::mrm.materials.MaterialRangeWarning")
def test_every_json_reference_value_is_reproduced():
    """Every scalar reference value stored in materials.json is reproduced by the code to its printed precision
    (the 160 nm film and the derived SiO2 alpha were added with 4 digits)."""
    d = materials.io_material_data()
    n_checked = 0
    for key, fn in _REFERENCE_FUNCTIONS.items():
        for ref in d[key]["reference_values"]:
            v = float(fn(ref["args"]))
            # the notes computed the TCR with a 1 K central difference and rounded to 3 digits (1.115e-3 -> 1.12e-3);
            # the analytic-limit value differs by up to 0.5 %
            rel = {"doped_si_tcr": 6e-3, "ge_pd_dark_current": 2e-3, "doped_si_resistivity": 2e-3,
                   "thermal_diffusivity": 6e-3}.get(key, 0.0)
            tol = max(_digits_tol(ref["value"]), rel * abs(ref["value"]))
            assert abs(v - ref["value"]) <= tol, (key, ref, v)
            n_checked += 1
    for key in ("plasma_nsm2011", "plasma_soref1987"):
        model = key.split("_")[1]
        for ref in d[key]["reference_values"]:
            dn, da = physics_carrier_response_for_fit(ref["args"]["ne_per_cm3"], ref["args"]["nh_per_cm3"], model)
            assert abs(dn - ref["value"]["dn"]) <= _digits_tol(ref["value"]["dn"])
            assert abs(da / 100 - ref["value"]["dalpha_per_cm"]) <= _digits_tol(ref["value"]["dalpha_per_cm"])
            n_checked += 1
    for ref in d["plasma_small_signal"]["reference_values"]:
        n = ref["args"]["n_per_cm3"]
        got = materials.physics_carrier_sensitivities(n, n)
        for k, v in ref["value"].items():
            assert abs(got[k] / v - 1) < 0.01, (k, n)
        n_checked += 1
    assert n_checked > 120


def test_vectorized_broadcasting():
    lam = np.linspace(1260, 1360, 5)[:, None] * NM
    T = np.array([280.0, 300.0, 350.0, 400.0])[None, :]
    n = materials.physics_silicon_index(lam, T)
    assert n.shape == (5, 4)
    for i in range(5):
        for j in range(4):
            assert n[i, j] == materials.physics_silicon_index(float(lam[i, 0]), float(T[0, j]))
    assert materials.physics_silicon_thermo_optic_slope(lam, T).shape == (5, 4) and materials.physics_silicon_group_index(lam, T).shape == (5, 4)
    assert isinstance(materials.physics_silicon_index(L1310, 300.0), float)
    assert materials.physics_silicon_film_conductivity(T, np.array([[160.0], [200.0]])).shape == (2, 4)
    with pytest.raises(ValueError):
        materials.physics_silicon_index(1310.0, 300.0)       # nm passed instead of m


def test_range_warnings():
    with pytest.warns(materials.MaterialRangeWarning):
        materials.physics_silicon_index(L1310, 800.0)
    with pytest.warns(materials.MaterialRangeWarning):
        materials.physics_intrinsic_carrier_density(420.0)      # Misiakos fit 78-340 K; the notes' tables extrapolate it to 400 K
    with warnings.catch_warnings():
        warnings.simplefilter("error", materials.MaterialRangeWarning)
        materials.physics_silicon_index(np.array([1260, 1310, 1360]) * NM, np.array([273.15, 300.0, 400.0]))
        materials.physics_silicon_film_conductivity(np.array([273.0, 400.0]), 160.0)


def test_material_table_for_docs():
    rows = materials.packing_material_rows()
    assert len(rows) > 40
    for r in rows:
        assert set(r) >= {"property", "symbol", "unit", "values", "function", "uncertainty", "valid_range", "source",
                          "provenance"}
        assert len(r["values"]) == 2 and all(np.isfinite(r["values"])), r["property"]
        assert r["source"] and r["provenance"], r["property"]
    md = materials.packing_material_reference()
    assert md.count("\n|") > 40 and "n_g,Si" in md


def test_material_uncertainties_summary():
    u = materials.packing_material_uncertainties()
    assert u["k_si_film"]["sigma"] == 0.15 and u["si_n_g"]["sigma"] == 0.02
    assert abs(u["si_index_level"]["delta_at_1310nm"] + 4.085e-3) < 1e-5
    assert u["ge_dark_ea_ev"]["stress"] == 0.5 and u["plasma_model"]["nominal"] == "nsm2011"
    for name, spec in u.items():
        if spec["kind"] == "range":
            assert spec["lo"] <= spec.get("nominal", spec["lo"]) <= spec["hi"], name
        if spec["kind"] in ("abs", "rel"):
            assert all(v > 0 for k, v in spec.items() if k.startswith("sigma")), name


def test_small_thermal_strain_retains_the_measured_local_slope():
    """The integral over one floating-point temperature step should reproduce local expansion, even under cooling."""
    for reference in (273.15, 300.0, 375.0):
        for direction in (0.0, np.inf):
            temperature = np.nextafter(reference, direction)
            strain = materials.physics_silicon_thermal_strain(temperature, reference)
            np.testing.assert_allclose(strain / (temperature - reference),
                                       materials.physics_silicon_expansion_coefficient(reference), rtol=2e-14)


@pytest.mark.parametrize("carrier", ["n", "p"])
def test_resistance_slope_matches_the_temperature_dependent_resistivity(carrier):
    """Changing only temperature in the resistivity law gives the analytic resistance coefficient for each doping."""
    density = np.array([1e17, 1e18, 1e19, 1e20])
    temperature = 335.0
    h = 0.01
    rho = materials.physics_doped_silicon_resistivity
    numerical = (rho(density, temperature+h, carrier) - rho(density, temperature-h, carrier)) / (2*h*rho(density, temperature, carrier))
    np.testing.assert_allclose(materials.physics_doped_silicon_resistance_slope(density, temperature, carrier),
                               numerical, rtol=1e-7)


def test_material_extrapolation_uses_the_measurement_interval():
    """A result can be finite outside the source study. The range warning tells a reader when that happens."""
    for fn, values in ((materials.physics_intrinsic_carrier_density, (350.0,)),
                       (materials.physics_germanium_dark_current, (1e-9, 375.0)),
                       (materials.physics_silicon_index, (1.55e-6, 300.0))):
        with pytest.warns(materials.MaterialRangeWarning, match="extrapolation"):
            assert np.isfinite(fn(*values))
    with pytest.raises(ValueError, match="finite"):
        materials.physics_silicon_index(np.nan, 300.0)
    with pytest.raises(ValueError, match="20-300 K"):
        materials.physics_frey_silicon_index(1.3e-6, 300.2)
    with pytest.raises(ValueError, match="positive"):
        materials.physics_germanium_dark_current(1e-9, 0.0)
    assert materials.physics_silicon_index([], 300.0).shape == (0,)
