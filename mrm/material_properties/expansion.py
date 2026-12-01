# Thermal expansion and the silicon wavelength-shift limit.
from __future__ import annotations

import numpy as np

from mrm.material_properties.silicon import (
    dn_dt_si_per_k,
    n_g_si,
    n_si,
)
from mrm.material_properties.source import (
    _as_array,
    _check_range,
    _coeffs,
    _float_or_array,
)
from mrm.material_properties.thermal import (
    _valid_range,
)


# expansion
# linear CTE of Si, 1/K — Okada & Tokumaru, J.
# Appl.
# Phys. 56, 314 (1984) (printed), 120-1500 K, +/-2e-7 /K.
# alpha = [3.725 (1 - exp(-5.88e-3 (T - 124))) + 5.548e-4 T] 1e-6 — 2.327e-6 (273 K), 2.568e-6 (300 K), 3.082e-6
# (375 K), 3.212e-6 (400 K).
# the thick Si substrate clamps the in-plane strain of the whole stack, so the ring length follows this alpha.
# Cross-check — Souza 2018 2.5e-6 at 300 K, net +27 %/100 K.
def alpha_l_si_per_k(t_k):
    coefficients = _coeffs("si_alpha_l")
    T = _as_array(t_k)
    _check_range("alpha_l_si_per_k", T, 120.0, 1500.0, "K")
    return _float_or_array((coefficients["a"] * (1.0 - np.exp(-coefficients["b"] * (T - coefficients["t0_k"]))) + coefficients["c"] * T) * 1e-6)


# thermal strain of the substrate-clamped ring, integral_{t_ref}^{T} alpha_Si dT (analytic, Okada & Tokumaru).
# the ring length is L(T) = L(T_ref) * exp(strain) (about 1 + strain).
def expansion_strain_si(t_k, t_ref_k):
    coefficients = _coeffs("si_alpha_l")
    T, T0 = _as_array(t_k), _as_array(t_ref_k)
    _check_range("expansion_strain_si", np.concatenate([np.ravel(T), np.ravel(T0)]), 120.0, 1500.0, "K")

    def prim(x):
        return (coefficients["a"] * (x + np.exp(-coefficients["b"] * (x - coefficients["t0_k"])) / coefficients["b"]) + 0.5 * coefficients["c"] * x**2) * 1e-6

    return _float_or_array(prim(T) - prim(T0))


# linear CTE of SiO2 (fused silica. thermal oxide assumed similar), 1/K.
# alpha = 0.52e-6 + 6.25e-10 (T - 293.15 K) — the instantaneous CTE that reproduces both printed Corning 7980 means, 0.52 ppm/K over 5-35 C and 0.57 ppm/K over 0-200 C (inferred).
# Valid 273-473 K, +/-0.05e-6.
# PECVD oxide is process dependent.
def alpha_l_sio2_per_k(t_k):
    coefficients = _coeffs("sio2_alpha_l")
    T = _as_array(t_k)
    _check_range("alpha_l_sio2_per_k", T, *_valid_range("sio2_alpha_l", "t_k"), unit="K")
    return _float_or_array(coefficients["a293"] + coefficients["slope_per_k2"] * (T - coefficients["t0_k"]))


# upper bound on dlambda/dT of any Si-core, SiO2-clad ring, pm/K (derived. materials notes, section 3, 'What the material data imply for the ring's thermal shift').
# ceiling = lam (dn_Si/dT) / n_g,Si + lam (n_eff/n_g) alpha_Si — all electric energy in Si (exact first-order perturbation bound with material dispersion) plus the substrate-clamped expansion.
# returns (total, thermo_optic, expansion).
# n_g,Si comes from the same index model (`level`).
# with level="li" and n_eff/n_g = 0.6 it reproduces the table of materials notes, section 3 (71.1 pm/K at 300 K, 79.7 at 400 K).
# `neff_over_ng="all_si"` uses n_Si/n_g,Si (the strict all-silicon limit — 72.3 / 79.2 / 81.1 pm/K at 300 / 375 / 400 K with level="li").
def dlambda_dt_ceiling_pm_per_k(lam_m, t_k, neff_over_ng=0.6, level: str = "frey"):
    lam = _as_array(lam_m)
    ng = _as_array(n_g_si(lam_m, t_k, level))
    if isinstance(neff_over_ng, str):
        if neff_over_ng != "all_si":
            raise ValueError("neff_over_ng must be a number or 'all_si'")
        neff_over_ng = _as_array(n_si(lam_m, t_k, level)) / ng
    thermo_optic = lam * _as_array(dn_dt_si_per_k(lam_m, t_k)) / ng * 1e12
    expansion = lam * _as_array(neff_over_ng) * _as_array(alpha_l_si_per_k(t_k)) * 1e12
    return _float_or_array(thermo_optic + expansion), _float_or_array(thermo_optic), _float_or_array(expansion)
