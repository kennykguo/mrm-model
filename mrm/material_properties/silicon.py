# Optical index, dispersion and band-edge absorption of silicon.
from __future__ import annotations

import math

import numpy as np

from mrm.material_properties.source import (
    _as_array,
    _check_range,
    _coeffs,
    _float_or_array,
    _wavelength_um,
)


# silicon index
# Li 1980 eq.
# (22) and its analytic T and lambda derivatives.
# u = n^2 = eps(T) + L(T) A(T) / lam^2, L = exp(-3 dLL(T)).
# returns n, dn/dT, d2n/dT2, dn/dlam (per um).
def _li1980_parts(lam_um, t_k):
    coefficients = _coeffs("si_index_li1980")
    e0, e1, e2, e3 = coefficients["e"]
    a0, a1, a2 = coefficients["A"]
    d0, d1, d2, d3 = coefficients["dLL"]
    T = t_k
    eps = e0 + e1 * T + e2 * T**2 + e3 * T**3
    eps_t = e1 + 2 * e2 * T + 3 * e3 * T**2
    eps_tt = 2 * e2 + 6 * e3 * T
    A = a0 + a1 * T + a2 * T**2
    A_t = a1 + 2 * a2 * T
    A_tt = 2 * a2
    D = d0 + d1 * T + d2 * T**2 + d3 * T**3
    D_t = d1 + 2 * d2 * T + 3 * d3 * T**2
    D_tt = 2 * d2 + 6 * d3 * T
    L = np.exp(-3.0 * D)
    L_t = -3.0 * D_t * L
    L_tt = (9.0 * D_t**2 - 3.0 * D_tt) * L
    il2 = 1.0 / lam_um**2
    u = eps + L * A * il2
    u_t = eps_t + (L_t * A + L * A_t) * il2
    u_tt = eps_tt + (L_tt * A + 2 * L_t * A_t + L * A_tt) * il2
    n = np.sqrt(u)
    n_t = u_t / (2 * n)
    n_tt = (u_tt - 2 * n_t**2) / (2 * n)
    n_l = -L * A / (lam_um**3 * n)
    return n, n_t, n_tt, n_l


# Frey 2006 Table 5 Sellmeier, n and dn/dlam (per um).
def _frey2006_parts(lam_um, t_k):
    coefficients = _coeffs("si_index_frey2006")
    l2 = lam_um**2
    u = 1.0
    du = 0.0
    for sk, lk in (("S1", "lam1"), ("S2", "lam2"), ("S3", "lam3")):
        S = sum(ci * t_k**j for j, ci in enumerate(coefficients[sk]))
        l0 = sum(ci * t_k**j for j, ci in enumerate(coefficients[lk]))
        den = l2 - l0**2
        u = u + S * l2 / den
        du = du + S * (-2.0 * lam_um * l0**2) / den**2
    n = np.sqrt(u)
    return n, du / (2 * n)


# Si index, H.
# H.
# Li, J.
# Phys.
# Chem.
# Ref.
# Data 9, 561 (1980), eq.
# (22) (printed formula).
# Valid 1.2-14 um, 100-750 K.
# +/-2e-3 absolute, dn/dT +/-0.15e-4 /K.
# the printed dL/L293 constant '-0.071' is read as -0.071 % = -7.1e-4 (verification log, row 2).
# the 293-1600 K branch is used throughout.
# it reproduces Li Table 1 at 250 K to 1e-4.
# Li's level appears air-referenced.
# prefer `n_si` (Frey level).
def n_si_li1980(lam_m, t_k):
    lam = _wavelength_um(lam_m, "n_si_li1980", 1.2, 14.0)
    T = _as_array(t_k)
    _check_range("n_si_li1980", T, 100.0, 750.0, "K")
    return _float_or_array(_li1980_parts(lam, T)[0])


# Si index, Frey, Leviton, Madison, Proc.
# SPIE 6273, 62732J (2006), Table 5 (printed).
# Absolute (vacuum).
# Valid 1.1-5.6 um and 20-300 K ONLY — the T polynomials diverge near 320 K, so this raises above 300.5 K.
# +/-1e-4 absolute.
# Reproduces Table 2 — 3.50616 at 1.3 um, 295 K.
def n_si_frey2006(lam_m, t_k):
    lam = _wavelength_um(lam_m, "n_si_frey2006", 1.1, 5.6)
    T = _as_array(t_k)
    if np.any(T > 300.5) or np.any(T < 20.0):
        raise ValueError("Frey 2006 Sellmeier is valid only for 20-300 K (it diverges near 320 K)")
    return _float_or_array(_frey2006_parts(lam, T)[0])


# absolute-level offset n_Frey(lam, 295 K) - n_Li(lam, 295 K) (derived) — +4.62e-3 at 1260 nm, +4.085e-3 at 1310 nm, +3.67e-3 at 1360 nm.
# About 0.9e-3 of it is the air/vacuum convention (verification log, row 5).
def si_index_offset_frey(lam_m):
    lam = _wavelength_um(lam_m, "si_index_offset_frey", 1.1, 5.6)
    t = _coeffs("si_index_recommended")["t_level_k"]
    return _float_or_array(_frey2006_parts(lam, t)[0] - _li1980_parts(lam, t)[0])


# compute the silicon refractive index from the selected material model.
# input - lam_m = lambda (m) - vacuum wavelength
# input - t_k = T (K) - material temperature
# input - level (1) - material-model selector, frey or li
# output - return = n_Si(lambda,T) (1) - refractive index
# use Li 1980 temperature dependence with the Frey 2006 absolute-level correction.
# the correction is n_Frey(lambda,295 K)-n_Li(lambda,295 K).
# level='li' omits the correction.
# the recommended design range is 1.26-1.36 um and 250-400 K.
# at 1310 nm and 300 K, the corrected index is 3.50570 with about +/-5e-4 uncertainty.
# Franta 2017 gives 3.50555, and the Li level is about 4.1e-3 lower.
def n_si(lam_m, t_k, level: str = "frey"):
    if level not in ("frey", "li"):
        raise ValueError("level must be 'frey' (recommended) or 'li'")
    lam = _wavelength_um(lam_m, "n_si", 1.2, 5.6)
    T = _as_array(t_k)
    _check_range("n_si", T, 100.0, 750.0, "K")
    n = _li1980_parts(lam, T)[0]
    if level == "frey":
        t = _coeffs("si_index_recommended")["t_level_k"]
        n = n + _frey2006_parts(lam, t)[0] - _li1980_parts(lam, t)[0]
    return _float_or_array(n)


# compute the analytic temperature derivative of the silicon index.
# input - lam_m = lambda (m) - vacuum wavelength
# input - t_k = T (K) - material temperature
# output - return = dn_Si/dT (1/K) - silicon thermo-optic coefficient
# both index levels share Li 1980 temperature dependence.
# at 1310 nm, the coefficient rises from 1.861e-4 at 273.15 K to 2.179e-4 at 400 K.
# at 300 K it is 1.938e-4, consistent with the Frey 2006 printed value of 1.94e-4.
# recommended uncertainty is +/-0.07e-4 at 300 K and +/-0.10e-4 at 375 K.
# the checked model range is 1.2-14 um and 100-750 K.
def dn_dt_si_per_k(lam_m, t_k):
    lam = _wavelength_um(lam_m, "dn_dt_si_per_k", 1.2, 14.0)
    T = _as_array(t_k)
    _check_range("dn_dt_si_per_k", T, 100.0, 750.0, "K")
    return _float_or_array(_li1980_parts(lam, T)[1])


# second T-derivative of the Si index, 1/K^2 (analytic, Li 1980. derived). 2.78e-7 at 300 K and 2.22e-7 at 375 K (1310 nm).
# Sources span 1.7-2.8e-7 (Franta 1.88e-7, Cocorullo 2.58e-7 at 300 K).
def d2n_dt2_si_per_k2(lam_m, t_k):
    lam = _wavelength_um(lam_m, "d2n_dt2_si_per_k2", 1.2, 14.0)
    T = _as_array(t_k)
    _check_range("d2n_dt2_si_per_k2", T, 100.0, 750.0, "K")
    return _float_or_array(_li1980_parts(lam, T)[2])


# a 1-sigma-like uncertainty of Si dn/dT at 1310 nm, 1/K — 0.07e-4 at 300 K, rising linearly to 0.10e-4 at 375 K.
# it is held at 0.07e-4 below 300 K.
# derived from the spread of the sources (materials notes, section 2.3, 'dn/dT at 1310 nm — every source side by side').
def dn_dt_si_sigma_per_k(t_k):
    coefficients = _coeffs("si_dn_dt")
    T = _as_array(t_k)
    s = coefficients["sigma_300K"] + (coefficients["sigma_375K"] - coefficients["sigma_300K"]) / 75.0 * np.maximum(T - 300.0, 0.0)
    return _float_or_array(s)


# normalized slope of Si dn/dT, beta = (d2n/dT2)/(dn/dT), 1/K (derived, Li 1980) — 1.434e-3 at 1310 nm, 300 K.
# this is the material part of the gain-schedule shape dlambda/dT(T) = s0 [1 + beta (T - T0)] (relation R1, mrm.params.relations).
# Range across sources 1.0e-3 (Franta 2017) to 1.45e-3 (Li).
# Souza 2018 gives 1.33e-3 (`data()['si_dn_dt_slope']`).
def si_dn_dt_slope_per_k(lam_m, t_k):
    return _float_or_array(_as_array(d2n_dt2_si_per_k2(lam_m, t_k)) / _as_array(dn_dt_si_per_k(lam_m, t_k)))


# material dispersion dn/dlam of Si, 1/m (analytic derivative of the same index model as `n_si`).
# Recommended level — -0.1407 /um at 1310 nm, 300 K (Franta about -0.141 /um. Li -0.131 /um).
# at 1.3 um, 295 K it gives -0.1439 /um (n_g 3.693).
# Frey's Table 3 prints -0.148 /um there (n_g 3.699), inside the +/-0.02 n_g band.
def dn_dlam_si_per_m(lam_m, t_k, level: str = "frey"):
    if level not in ("frey", "li"):
        raise ValueError("level must be 'frey' or 'li'")
    lam = _wavelength_um(lam_m, "dn_dlam_si_per_m", 1.2, 5.6)
    T = _as_array(t_k)
    _check_range("dn_dlam_si_per_m", T, 100.0, 750.0, "K")
    d = _li1980_parts(lam, T)[3]
    if level == "frey":
        t = _coeffs("si_index_recommended")["t_level_k"]
        d = d + _frey2006_parts(lam, t)[1] - _li1980_parts(lam, t)[3]
    return _float_or_array(d * 1e6)


# compute the material group index from the same model as n_si.
# input - lam_m = lambda (m) - vacuum wavelength
# input - t_k = T (K) - material temperature
# input - level (1) - material-model selector, frey or li
# output - return = n_g,Si (1), with n_g = n-lambda*dn/dlambda
# at 1310 nm and 300 K, the corrected value is 3.690 with about +/-0.02 uncertainty.
# the Li level gives 3.674.
def n_g_si(lam_m, t_k, level: str = "frey"):
    lam = _as_array(lam_m)
    return _float_or_array(_as_array(n_si(lam_m, t_k, level)) - lam * _as_array(dn_dlam_si_per_m(lam_m, t_k, level)))


# Si dn/dT at 1523 nm, Cocorullo, Della Corte, Rendina, APL 74, 3338 (1999) (printed formula) — 1.855e-4 at 300 K.
# Valid 300-550 K, 1523 nm only.
# Cross-check.
# the textbook's 1.86e-4 is this value.
def dn_dt_si_cocorullo1523_per_k(t_k):
    a = _coeffs("si_dn_dt_cocorullo1523")["a"]
    T = _as_array(t_k)
    _check_range("dn_dt_si_cocorullo1523_per_k", T, 300.0, 550.0, "K")
    return _float_or_array(a[0] + a[1] * T + a[2] * T**2)


# band-to-band absorption of Si at 300 K, 1/m (Green 2008 k, printed. alpha = 4 pi k / lam, inferred).
# Log-linear interpolation between the two printed points — 2.7e-3 /m (2.7e-5 /cm) at 1310 nm and 3.6e-2 /m at 1260 nm.
# Negligible against the ring loss.
# the ring's absorption comes from free carriers and defects.
def alpha_band_si_per_m(lam_m):
    coefficients = _coeffs("si_absorption_band")
    lam = _wavelength_um(lam_m, "alpha_band_si_per_m", 1.26, 1.31)
    a1 = 4 * math.pi * coefficients["k_1260nm"] / 1.26e-6
    a2 = 4 * math.pi * coefficients["k_1310nm"] / 1.31e-6
    f = (lam - 1.26) / 0.05
    return _float_or_array(np.exp(np.log(a1) + f * (np.log(a2) - np.log(a1))))
