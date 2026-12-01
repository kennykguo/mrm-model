# Free-carrier and nonlinear optical response of silicon.
from __future__ import annotations

import numpy as np

from mrm.material_properties.source import (
    _as_array,
    _check_range,
    _coeffs,
    _corner_value,
    _float_or_array,
)

# free carriers
PLASMA_MODELS = {"nsm2011": "plasma_nsm2011", "soref1987": "plasma_soref1987"}


# the eight power-law coefficients (p, q, r, s, a, b, c, d) of a plasma-dispersion model at one band.
def _plasma_coeffs(model, band_um):
    if model not in PLASMA_MODELS:
        raise ValueError(f"model must be one of {sorted(PLASMA_MODELS)}")
    c = _coeffs(PLASMA_MODELS[model])
    key = f"{band_um:g}"
    if key not in c:
        raise ValueError(f"{model}: band_um must be one of {sorted(c)} (got {band_um})")
    k = c[key]
    if model == "nsm2011":
        return k["p"], k["q"], k["r"], k["s"], k["a"], k["b"], k["c"], k["d"]
    return k["pe"], k["qe"], k["ph"], k["sh"], k["ae"], k["be"], k["ah"], k["bh"]


# free-carrier index change and absorption, returns `(delta_n, delta_alpha_per_m)`.
# delta_n = -(p Ne^q + r Nh^s), delta_alpha = a Ne^b + c Nh^d (alpha is the intensity absorption coefficient), with Ne, Nh the free electron and hole densities in cm^-3 relative to intrinsic silicon (>= 0).
# `nsm2011` (default) — Nedeljkovic, Soref, Mashanovich, IEEE Photon.
# J. 3, 1171 (2011), 1.3 um row (printed. transcribed from Tidy3D 2.12.0 - the primary PDF was not opened).
# `band_um=1.55` selects the 1.55 um row.
# `soref1987` — Soref & Bennett, IEEE JQE 23, 123 (1987), 1.3 um — delta_n = -(6.2e-22 Ne + 6.0e-18 Nh^0.8), delta_alpha = 6.0e-18 Ne + 4.0e-18 Nh /cm (printed).
# Valid ~1e17-1e20 cm^-3 at 300 K (the 1.3 um row is used for the whole O band, 1.26-1.36 um).
# below 1e17 the power laws are extrapolations (a warning is issued for 0 < N < 1e17 when `warn`).
# at 1e18 each NSM gives a 10 % smaller |delta_n| and a 13 % smaller delta_alpha than SB.
# for a depletion junction use `plasma_dispersion_change` on absolute densities, not a signed power of the change.
def plasma_dispersion(ne_per_cm3, nh_per_cm3, model: str = "nsm2011", band_um: float = 1.3, warn: bool = True):
    Ne, Nh = _as_array(ne_per_cm3), _as_array(nh_per_cm3)
    if np.any(Ne < 0) or np.any(Nh < 0):
        raise ValueError("carrier densities must be >= 0 (use plasma_dispersion_change for a depletion change)")
    if warn:
        nz = np.concatenate([np.ravel(Ne[Ne > 0]), np.ravel(Nh[Nh > 0])])
        _check_range(f"plasma_dispersion[{model}]", nz, 1e17, 1e20, "cm^-3")
    p, q, r, s, a, b, c, d = _plasma_coeffs(model, band_um)
    dn = -(p * Ne**q + r * Nh**s)
    da_per_cm = a * Ne**b + c * Nh**d
    return _float_or_array(dn), _float_or_array(da_per_cm * 100.0)


# change of (delta_n, delta_alpha_per_m) when the free-carrier densities go from state 0 to state 1.
# f(N1) - f(N0) on absolute densities — the physically consistent use of the power-law fits for a depletion modulator.
# Removing carriers (reverse bias) gives a positive index change (red shift) and a negative loss change.
def plasma_dispersion_change(ne0_per_cm3, nh0_per_cm3, ne1_per_cm3, nh1_per_cm3, model: str = "nsm2011",
                             band_um: float = 1.3):
    n1, a1 = plasma_dispersion(ne1_per_cm3, nh1_per_cm3, model, band_um, warn=False)
    n0, a0 = plasma_dispersion(ne0_per_cm3, nh0_per_cm3, model, band_um, warn=False)
    return _float_or_array(_as_array(n1) - _as_array(n0)), _float_or_array(_as_array(a1) - _as_array(a0))


# small-signal coefficients at (Ne, Nh) (derived, analytic) — `dn_dne_cm3`, `dn_dnh_cm3` (cm^3) and the absorption cross sections `sigma_e_cm2`, `sigma_h_cm2` (cm^2).
# NSM 1.3 um at 1e18 — sigma_e 5.66e-18, sigma_h 4.44e-18 cm^2, dn/dNe -5.88e-22, dn/dNh -1.12e-21 cm^3.
# Densities must be > 0.
def plasma_dispersion_derivatives(ne_per_cm3, nh_per_cm3, model: str = "nsm2011", band_um: float = 1.3) -> dict:
    Ne, Nh = _as_array(ne_per_cm3), _as_array(nh_per_cm3)
    if np.any(Ne <= 0) or np.any(Nh <= 0):
        raise ValueError("densities must be > 0 for the derivatives")
    p, q, r, s, a, b, c, d = _plasma_coeffs(model, band_um)
    return {"dn_dne_cm3": _float_or_array(-p * q * Ne ** (q - 1)),
            "dn_dnh_cm3": _float_or_array(-r * s * Nh ** (s - 1)),
            "sigma_e_cm2": _float_or_array(a * b * Ne ** (b - 1)),
            "sigma_h_cm2": _float_or_array(c * d * Nh ** (d - 1))}


# multiplicative temperature factor 1 + c (T - 300 K) for the per-carrier plasma effect (ASSUMED, materials notes, section 7, 'Free-carrier plasma dispersion at 1.3 um').
# no measurement exists at 1.3 um above 300 K.
# Drude trend (Riffe 2002, trend only) — |delta_n| per carrier -0.02 to -0.05 %/K (nominal -0.035 %/K), delta_alpha +0.1 to +0.3 %/K (nominal +0.2 %/K).
# corner = nominal | low |
# high (low/high = the ends of the coefficient range).
# the larger junction temperature effect is V_bi(T).
def plasma_temperature_factor(t_k, quantity: str = "dn", corner: str = "nominal"):
    coefficients = _coeffs("plasma_temperature")
    if quantity not in ("dn", "dalpha"):
        raise ValueError("quantity must be 'dn' or 'dalpha'")
    T = _as_array(t_k)
    return _float_or_array(1.0 + _corner_value(coefficients[quantity], corner) * (T - coefficients["t_ref_k"]))


# two-photon absorption coefficient of Si near 1310 nm, m/W — nominal 0.9 cm/GW = 9e-12 m/W (inferred central), range 0.5-2.0 cm/GW (Lin 2007 — 0.57 +/- 0.17 at 1315 nm. Bristow 2007 — 2.1 +/- 0.4 at 1220 nm. factor-3 group disagreement, not resolved).
# the plant has no TPA — this value documents the bound that shows TPA is negligible (tests/verification/test_engine_physics.py, test_nonlinear_bounds, checks that bound with its own values).
def tpa_beta_m_per_w(corner: str = "nominal") -> float:
    return _corner_value(_coeffs("tpa_beta"), corner)


# kerr index of Si near 1310 nm, m^2/W — nominal 4e-14 cm^2/W = 4e-18 m^2/W, range 3-6e-14 cm^2/W (Bristow 2007, Dinu 2003, inferred).
# the plant has no Kerr effect — this value documents the bound that shows the Kerr effect is negligible (tests/verification/test_engine_physics.py, test_nonlinear_bounds, checks that bound with its own values).
def kerr_n2_m2_per_w(corner: str = "nominal") -> float:
    return _corner_value(_coeffs("kerr_n2"), corner)
