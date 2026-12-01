# Optical indices and group velocities of oxide, cladding and silicon nitride.
from __future__ import annotations

import numpy as np

from mrm.material_properties.source import (
    LAM_REF_M,
    _as_array,
    _check_range,
    _coeffs,
    _float_or_array,
    _wavelength_um,
    data,
)


# oxide and nitride
# fused silica index, Malitson, JOSA 55, 1205 (1965) (printed), air-referenced, 20 C, 0.21-3.71 um.
# 1.44680 at 1310 nm.
# material n_g 1.4616.
def n_sio2_malitson(lam_m):
    lam = _wavelength_um(lam_m, "n_sio2_malitson", 0.21, 3.71)
    coefficients = _coeffs("sio2_index_malitson")
    l2 = lam**2
    u = 1.0 + sum(b * l2 / (l2 - cc**2) for b, cc in zip(coefficients["B"], coefficients["C"]))
    return _float_or_array(np.sqrt(u))


# dn/dlam of the Malitson 1965 fused-silica Sellmeier, per um (`lam` in um).
def _malitson_dn_dlam_um(lam):
    coefficients = _coeffs("sio2_index_malitson")
    l2 = lam**2
    u = 1.0 + sum(b * l2 / (l2 - cc**2) for b, cc in zip(coefficients["B"], coefficients["C"]))
    du = sum(b * (-2.0 * lam * cc**2) / (l2 - cc**2) ** 2 for b, cc in zip(coefficients["B"], coefficients["C"]))
    return du / (2 * np.sqrt(u))


_SIO2_KINDS = {"thermal": "thermal", "box": "thermal", "fused": "fused", "pecvd": "pecvd", "beol": "pecvd"}


# the SiO2 model behind a kind name — 'thermal' (also box), 'fused' or 'pecvd' (also beol).
def _sio2_kind(kind):
    try:
        return _SIO2_KINDS[kind]
    except KeyError:
        raise ValueError(f"SiO2 kind must be one of {sorted(_SIO2_KINDS)} (got {kind!r})") from None


# thermo-optic coefficient of SiO2, 1/K — base + 2.4e-8 (T - 295 K).
# thermal/fused/box — base 8.45e-6 (Leviton & Frey, Corning 7980, 1.2-1.5 um, printed).
# pecvd/beol — 0.95e-5 (Arbabi & Goddard 2013, Elshaari 2016, printed).
# Slope from the 275-300 K rows (inferred).
# measured 30-310 K, the linear extension above 300 K is assumed.
# +/-15 %.
# worth < 1 pm/K on the ring.
def dn_dt_sio2_per_k(t_k, kind: str = "thermal"):
    k = _sio2_kind(kind)
    coefficients = _coeffs("sio2_dn_dt")
    T = _as_array(t_k)
    _check_range("dn_dt_sio2_per_k", T, 30.0, 400.0, "K")
    base = coefficients["base_295K_pecvd"] if k == "pecvd" else coefficients["base_295K_thermal"]
    return _float_or_array(base + coefficients["slope_per_k2"] * (T - coefficients["t0_k"]))


# SiO2 index on the absolute (vacuum) level, matching `n_si`.
# n(lam, T) = n_Malitson(lam) * n_air + [film offset] + integral_{295 K}^{T} dn/dT dT, with n_air = 1.00027
# (Malitson x n_air reproduces the absolute CHARMS index to 1e-5 at 295 K, derived).
# kinds — `fused`.
# `thermal` (= `box`) at the fused-silica level, 1.4472 at 1310 nm (the materials notes recommend 1.447, +/-3e-3).
# `pecvd` (= `beol`) shifted to 1.450 at 1310 nm, 295 K (+/-0.01, assumed spread).
# Film dispersion is taken as fused silica's.
def n_sio2(lam_m, t_k, kind: str = "thermal"):
    oxide_kind = _sio2_kind(kind)
    lam = _wavelength_um(lam_m, "n_sio2", 0.21, 3.71)
    T = _as_array(t_k)
    _check_range("n_sio2", T, 30.0, 400.0, "K")
    index_coefficients = _coeffs("sio2_index_malitson")
    thermal_coefficients = _coeffs("sio2_dn_dt")
    n = _as_array(n_sio2_malitson(lam * 1e-6)) * index_coefficients["n_air"]
    if oxide_kind == "pecvd":
        ref = float(n_sio2_malitson(LAM_REF_M)) * index_coefficients["n_air"]
        n = n + (_coeffs("sio2_index_films")["pecvd_level_1310nm"] - ref)
    base = thermal_coefficients["base_295K_pecvd"] if oxide_kind == "pecvd" else thermal_coefficients["base_295K_thermal"]
    temperature_rise = T - thermal_coefficients["t0_k"]
    return _float_or_array(n + base * temperature_rise + 0.5 * thermal_coefficients["slope_per_k2"] * temperature_rise**2)


# material dispersion of SiO2, 1/m (analytic derivative of Malitson x n_air. all kinds share it).
def dn_dlam_sio2_per_m(lam_m):
    lam = _wavelength_um(lam_m, "dn_dlam_sio2_per_m", 0.21, 3.71)
    return _float_or_array(_malitson_dn_dlam_um(lam) * _coeffs("sio2_index_malitson")["n_air"] * 1e6)


# material group index of SiO2 (derived) — 1.4621 for thermal oxide at 1310 nm, 300 K (Malitson alone — 1.4616).
def n_g_sio2(lam_m, t_k, kind: str = "thermal"):
    return _float_or_array(_as_array(n_sio2(lam_m, t_k, kind))
                           - _as_array(lam_m) * _as_array(dn_dlam_sio2_per_m(lam_m)))


# LPCVD Si3N4 index, Luke et al., Opt.
# Lett. 40, 4823 (2015) (printed), 0.31-5.5 um, room temperature, +/-3e-3.
# 2.0031 at 1310 nm.
# only needed if a nitride layer sits in the mode.
def n_si3n4_luke(lam_m):
    lam = _wavelength_um(lam_m, "n_si3n4_luke", 0.31, 5.5)
    coefficients = _coeffs("si3n4_index_luke")
    l2 = lam**2
    return _float_or_array(np.sqrt(1.0 + sum(b * l2 / (l2 - cc**2) for b, cc in zip(coefficients["B"],
        coefficients["C"]))))


# material dispersion of LPCVD Si3N4 (Luke 2015), 1/m (analytic).
def dn_dlam_si3n4_per_m(lam_m):
    lam = _wavelength_um(lam_m, "dn_dlam_si3n4_per_m", 0.31, 5.5)
    coefficients = _coeffs("si3n4_index_luke")
    l2 = lam**2
    u = 1.0 + sum(b * l2 / (l2 - cc**2) for b, cc in zip(coefficients["B"], coefficients["C"]))
    du = sum(b * (-2.0 * lam * cc**2) / (l2 - cc**2) ** 2 for b, cc in zip(coefficients["B"], coefficients["C"]))
    return _float_or_array(du / (2 * np.sqrt(u)) * 1e6)


# material group index of LPCVD Si3N4 (derived) — 2.042 at 1310 nm.
def n_g_si3n4(lam_m):
    return _float_or_array(_as_array(n_si3n4_luke(lam_m)) - _as_array(lam_m) * _as_array(dn_dlam_si3n4_per_m(lam_m)))


DN_DT_SI3N4_PER_K = float(data()["si3n4_dn_dt"]["coefficients"]["value"])
