# Carrier density, doping, mobility and the resistance of a silicon heater.
from __future__ import annotations

import numpy as np

from mrm.material_properties.source import (
    K_B_EV,
    _as_array,
    _check_range,
    _coeffs,
    _corner_value,
    _float_or_array,
    data,
)
from mrm.units import Q_E


# junction physics
# Si band gap, eV — Varshni form 1.170 - 4.73e-4 T^2/(T + 636) (Thurmond 1975, printed), 0-1000 K, +/-2 meV.
# 1.1312 / 1.1245 / 1.1042 / 1.0969 eV at 273 / 300 / 375 / 400 K.
def eg_si_ev(t_k):
    coefficients = _coeffs("si_bandgap")
    T = _as_array(t_k)
    return _float_or_array(coefficients["eg0"] - coefficients["a"] * T**2 / (T + coefficients["b"]))


# Si intrinsic density, cm^-3 — 5.29e19 (T/300)^2.54 exp(-6726/T) (Misiakos & Tsamakis 1993, printed), 78-340 K, 9.70e9 +/- 1 % at 300 K.
# 1.51e12 at 375 K and 5.47e12 at 400 K are extrapolations.
def ni_si_per_cm3(t_k):
    coefficients = _coeffs("si_intrinsic_density")
    T = _as_array(t_k)
    _check_range("ni_si_per_cm3", T, 78.0, 400.0, "K")   # 340-400 K - extrapolation used by the materials notes
    return _float_or_array(coefficients["A"] * (T / 300.0) ** coefficients["m"] * np.exp(-coefficients["B"] / T))


# built-in voltage of an abrupt PN junction, V — (kT/q) ln(Na Nd / n_i(T)^2) (derived. full ionization, no band-gap narrowing, which lowers it by a few tens of mV at ~1e18).
# 1e18/1e18 — 0.984 / 0.954 / 0.866 / 0.835 V at 273 / 300 / 375 / 400 K.
# 5e17/5e17 — 0.918 V at 300 K.
def vbi_v(na_per_cm3, nd_per_cm3, t_k):
    T = _as_array(t_k)
    return _float_or_array(K_B_EV * T * np.log(_as_array(na_per_cm3) * _as_array(nd_per_cm3)
                                               / _as_array(ni_si_per_cm3(T)) ** 2))


# dV_bi/dT, V/K (analytic) — V_bi/T - 2 k (m + B/T) with the Misiakos n_i law.
# -1.12e-3 V/K at 300 K and -1.22e-3 V/K at 375 K for 1e18/1e18 (derived).
def dvbi_dt_v_per_k(na_per_cm3, nd_per_cm3, t_k):
    coefficients = _coeffs("si_intrinsic_density")
    T = _as_array(t_k)
    return _float_or_array(_as_array(vbi_v(na_per_cm3, nd_per_cm3,
        T)) / T - 2.0 * K_B_EV * (coefficients["m"] + coefficients["B"] / T))


# heaters
# carrier mobility in doped Si, cm^2/(V s) — Arora, Hauser, Roulston, IEEE TED 29, 292 (1982) (coefficients via TCAD documentation, printed there), 250-500 K, 1e13-1e20 cm^-3 (weak above 1e19).
def mobility_arora_cm2_per_v_s(n_per_cm3, t_k, carrier: str = "n"):
    if carrier not in ("n", "p"):
        raise ValueError("carrier must be 'n' or 'p'")
    coefficients = _coeffs("doped_si_mobility")["arora_" + carrier]
    N, T = _as_array(n_per_cm3), _as_array(t_k)
    _check_range("mobility_arora", T, 250.0, 500.0, "K")
    Tn = T / 300.0
    a = coefficients["alpha0"] * Tn ** coefficients["alpha_exp"]
    return _float_or_array(coefficients["mu_min"] * Tn ** coefficients["mu_min_exp"] + coefficients["mu0_prefactor"] * T ** coefficients["mu0_T_exp"]
                / (1.0 + (N / (coefficients["Nref"] * Tn ** coefficients["Nref_exp"])) ** a))


# carrier mobility at 300 K, cm^2/(V s) — Masetti, Severi, Solmi, IEEE TED 30, 764 (1983).
# n = phosphorus, p = boron (printed coefficients via TCAD documentation).
def mobility_masetti_cm2_per_v_s(n_per_cm3, carrier: str = "n"):
    if carrier not in ("n", "p"):
        raise ValueError("carrier must be 'n' or 'p'")
    coefficients = _coeffs("doped_si_mobility")["masetti_" + carrier]
    N = _as_array(n_per_cm3)
    return _float_or_array(coefficients["mu_min1"] * np.exp(-coefficients["Pc"] / N)
                           + (coefficients["mu_max"] - coefficients["mu_min2"]) / (1.0 + (N / coefficients["Cr"]) ** coefficients["alpha"])
                           - coefficients["mu1"] / (1.0 + (coefficients["Cs"] / N) ** coefficients["beta"]))


# resistivity of doped single-crystal Si, ohm m — 1/(q N mu), full ionization (derived).
# model = arora (T dependent) or masetti (300 K only).
# n 1e19 — 5.47e-5 ohm m (Arora).
# Reference table at 23 C — n 2.3e-4 / 5.5e-5 / 7.8e-6, p 4.5e-4 / 8.5e-5 / 1.2e-5 ohm m at 1e18 / 1e19 / 1e20 (printed).
def resistivity_doped_si_ohm_m(n_per_cm3, t_k=300.0, carrier: str = "n", model: str = "arora"):
    N = _as_array(n_per_cm3)
    if model == "arora":
        mu = _as_array(mobility_arora_cm2_per_v_s(N, t_k, carrier))
    elif model == "masetti":
        mu = _as_array(mobility_masetti_cm2_per_v_s(N, carrier))
    else:
        raise ValueError("model must be 'arora' or 'masetti'")
    return _float_or_array(1.0 / (Q_E * N * mu) * 1e-2)


# TCR of doped Si, 1/K — (1/rho) drho/dT with Arora mobility, full ionization (derived. central difference).
# 300 K — n 1e18 1.26e-3, n 1e19 1.25e-3, n 1e20 1.75e-3. 375 K — 1.52e-3 / 1.06e-3 / 1.39e-3.
# +/-50 % — incomplete ionization at 1e17-1e18 lowers it.
# Arora is weak above 1e19.
def tcr_doped_si_per_k(n_per_cm3, t_k=300.0, carrier: str = "n", h_k: float = 0.05):
    T = _as_array(t_k)
    rho_plus = _as_array(resistivity_doped_si_ohm_m(n_per_cm3, T + h_k, carrier))
    rho_minus = _as_array(resistivity_doped_si_ohm_m(n_per_cm3, T - h_k, carrier))
    rho_reference = _as_array(resistivity_doped_si_ohm_m(n_per_cm3, T, carrier))
    return _float_or_array((rho_plus - rho_minus) / (2 * h_k) / rho_reference)


HEATER_FAMILIES = tuple(k for k in _coeffs("heater_tcr_family") if isinstance(_coeffs("heater_tcr_family")[k], dict))
# Heater materials with a TCR entry - doped_si, tin, silicide, w, cu.
HEATER_ROM_FAMILY_MAP = dict(data()["heater_tcr_family"]["rom_family_map"])


# heater TCR, 1/K, tied to the heater family (materials notes, section 9, 'Heater materials').
# doped_si 1.4e-3 (1.0-1.8e-3, derived from Arora).
# tin 0.5e-3 (0.487-0.55e-3, printed. low-stress films can be nonlinear and change sign).
# silicide 3.0e-3 (2-4e-3, assumed, no source).
# w 4.5e-3 (2.0-4.6e-3. bulk 4.5e-3, thin-film value set by deposition).
# cu 3.9e-3 (assumed).
# `family` may also be a thermal-ROM family name (`HEATER_ROM_FAMILY_MAP`).
# the textbook's G25 fit is 1e-3 /K, the low end of doped Si.
def heater_tcr_per_k(family: str, corner: str = "nominal") -> float:
    fam = HEATER_ROM_FAMILY_MAP.get(family, family)
    coefficients = _coeffs("heater_tcr_family")
    if fam not in HEATER_FAMILIES:
        raise ValueError(f"family must be one of {HEATER_FAMILIES} or {tuple(HEATER_ROM_FAMILY_MAP)}")
    return _corner_value(coefficients[fam], corner)


# r(T)/R(T0) = 1 + TCR (T - T0) — the linear law the TCR values above are defined for.
def heater_resistance_ratio(t_k, t0_k, tcr_per_k):
    return _float_or_array(1.0 + _as_array(tcr_per_k) * (_as_array(t_k) - _as_array(t0_k)))
